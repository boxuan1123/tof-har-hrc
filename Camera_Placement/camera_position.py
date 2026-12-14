import os
import numpy as np
from scipy.optimize import minimize
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from scipy.ndimage import binary_dilation, binary_erosion
from mpl_toolkits.mplot3d import Axes3D



##########################################################
### Parameters Setting
##########################################################

human_h = 180 # the hight of human in cm

TOF_range = 400 # the maximum valid range of ToF senser in cm
TOF_angle_p = 74 # the primary angle of ToF senser's field of wiew in degree
TOF_angle_s = 57 # the secondary angle of ToF senser's field of wiew in degree

table_l = 76 # the length of table in cm
table_w = 120 # the width of table in cm
table_h = 102.5 # the hight of table in cm
table_ml = 46 # the length of monitoring area on the table in cm

robot_range = 83.5 + 13.6 # the maximum hight range for robot (including gripper) stretching out in cm

gap = 20 # the gap between robot and ToF senser for safety



##########################################################
### General Coordinate Systems & Geometrical Calculations
##########################################################

def compute_transformation_matrix(tx, ty, tz, theta_x, theta_y, theta_z):
    """ Compute the transformation matrix between 2 coordinate systems, the sequence of transformations 
        to define the transformation parameters is: translation -> rotation around z-axis -> rotation 
        around y-axis -> rotation around x-axis.
    Args:
        tx: translation along x-axis in cm
        ty: translation along y-axis in cm
        tz: translation along z-axis in cm
        theta_x: rotation angle around x-axis in degree
        theta_y: rotation angle around y-axis in degree
        theta_z: rotation angle around z-axis in degree
    Returns:
        transformation_matrix: the transformation matrix
    """
    # Convert the rotation angles into radians versions:
    theta_x = np.radians(theta_x)
    theta_y = np.radians(theta_y)
    theta_z = np.radians(theta_z)

    # Calculate the homogeneous rotation matrix around x-axis:
    rotation_matrix_x = np.array([[1, 0, 0, 0],
                                  [0, np.cos(theta_x), -np.sin(theta_x), 0],
                                  [0, np.sin(theta_x), np.cos(theta_x), 0],
                                  [0, 0, 0, 1]])

    # Calculate the homogeneous rotation matrix around y-axis:
    rotation_matrix_y = np.array([[np.cos(theta_y), 0, np.sin(theta_y), 0],
                                  [0, 1, 0, 0],
                                  [-np.sin(theta_y), 0, np.cos(theta_y), 0],
                                  [0, 0, 0, 1]])
    
    # Calculate the homogeneous rotation matrix around z-axis:
    rotation_matrix_z = np.array([[np.cos(theta_z), -np.sin(theta_z), 0, 0],
                                  [np.sin(theta_z), np.cos(theta_z), 0, 0],
                                  [0, 0, 1, 0],
                                  [0, 0, 0, 1]])
    
    # Calculate the homogeneous translation matrix:
    translation_matrix = np.array([[1, 0, 0, tx],
                                   [0, 1, 0, ty],
                                   [0, 0, 1, tz],
                                   [0, 0, 0, 1]])
 
    # Calculate the homogeneous transform matrix:
    transformation_matrix = translation_matrix @ rotation_matrix_z @ rotation_matrix_y @ rotation_matrix_x

    return transformation_matrix



def invert_homogeneous_matrix(T):
    """ Invert a 4x4 homogeneous transformation matrix.
    Args:
        T: a 4x4 numpy array representing the homogeneous transformation matrix.
    Returns:
        T_inv: the inverse of the homogeneous transformation matrix.
    """
    # Extract rotation and translation components:
    R = T[:3, :3]
    t = T[:3, 3]
    
    # Compute the inverse rotation and translation:
    R_inv = R.T
    t_inv = -R_inv @ t
    
    # Construct the inverse homogeneous transformation matrix:
    T_inv = np.eye(4)
    T_inv[:3, :3] = R_inv
    T_inv[:3, 3] = t_inv
    
    return T_inv



def apply_transformation(point, transformation_matrix):
    """ Convert a point in coordinate system B to the corresponding point in coordinate system A.
    Args:
        transformation_matrix: the transformation matrix from coordinate system A to coordinate system B.
        point: an array to indicate the point coordinates in coordinate system B.
    Returns:
        transformed_point: an array to indicate the point coordinates in coordinate system A.
    """
    # Convert the input point into the homogeneous version:
    point_h = np.append(point, 1)
    
    # Transform the point:
    transformed_point = np.dot(transformation_matrix, point_h)
    
    return transformed_point[:3]



def cartesian_to_spherical(x, y, z):
    """ Convert a point in cartesian coordinate system to the corresponding point in spherical coordinate system.
    Args:
        x: the x coordinate of the point in cartesian coordinate system in cm.
        y: the y coordinate of the point in cartesian coordinate system in cm.
        z: the z coordinate of the point in cartesian coordinate system in cm.
    Returns:
        r: the distance from the point to the origin in cm.
        theta: the angle between the projection of point-origin line on the xy plane and the positive direction of the x axis in degree.
        phi: the angle between the projection of point-origin line on the xz plane and the positive direction of the x axis in degree.
    """
    # Calculate the r, theta, and phi coordinates:
    r = np.sqrt(x**2 + y**2 + z**2)
    theta = np.arctan2(y, x)
    phi = np.arctan2(z, x)
    
    # Convert the angles into degrees versions:
    theta = np.degrees(theta)
    phi = np.degrees(phi)
    
    return r, theta, phi



def spherical_to_cartesian(r, theta, phi):
    """ Convert a point in spherical coordinate system to the corresponding point in cartesian coordinate system.
    Args:
        r: the distance from the point to the origin in cm.
        theta: the angle between the projection of point-origin line on the xy plane and the positive direction of the x axis in degree.
        phi: the angle between the projection of point-origin line on the xz plane and the positive direction of the x axis in degree.
    Returns:
        x: the x coordinate of the point in cartesian coordinate system in cm.
        y: the y coordinate of the point in cartesian coordinate system in cm.
        z: the z coordinate of the point in cartesian coordinate system in cm.
    """
    # Convert the angles into radians versions:
    theta = np.radians(theta)
    phi = np.radians(phi)
    
    # Calculate the x, y, and z coordinates:
    x = r / np.sqrt(1 + np.tan(theta)**2 + np.tan(phi)**2) # due to the definition of ToF field of view and correspoding coordinate system, x > 0
    y = x * np.tan(theta)
    z = x * np.tan(phi)
    
    return x, y, z



def find_other_coordinates(A, B, known_coord, coord_type):
    """ A geometrical calculation, based on the known coordinates of 2 points in 3D world, 
        and a single coordinate of a new point on the line segment or extension line of 
        the 2 known points, to get the coordinates of the new point.
    Args:
        A, B: coordinates of the 2 known points, in the form (x,y,z).
        known_coord: the single coordinate of the new point.
        coord_type: the coordinate type of the new point, 'x' or 'y' or 'z'.
    Returns:
        x, y, z: the coordinates of the new point.
    """
    x1, y1, z1 = A
    x2, y2, z2 = B
    known_value = known_coord
    
    if coord_type == 'x' and x2 != x1:
        t = (known_value - x1) / (x2 - x1)
    elif coord_type == 'y' and y2 != y1:
        t = (known_value - y1) / (y2 - y1)
    elif coord_type == 'z' and z2 != z1:
        t = (known_value - z1) / (z2 - z1)
    else:
        raise ValueError("Invalid coordinate type or division by zero")
    
    if coord_type != 'x':
        x = x1 + t * (x2 - x1)
    else:
        x = known_value
        
    if coord_type != 'y':
        y = y1 + t * (y2 - y1)
    else:
        y = known_value
        
    if coord_type != 'z':
        z = z1 + t * (z2 - z1)
    else:
        z = known_value
        
    return x, y, z





##########################################################
### Calculations for the Optimization Problem
##########################################################

def world_to_spherical(point, x_c, z_c, theta_c):
    """ Convert a point in world coordinate system to the corresponding point in camera spherical coordinate system.
    Args:
        point: an array to indicate the point coordinates in world coordinate system.
        x_c: the ToF x coordinate in world coordinate system in cm.
        z_c: the ToF z coordinate in world coordinate system in cm.
        theta_c: the ToF rotation angle around y-axis in world coordinate in degree.
    Returns:
        r: the distance from the point to the origin in cm.
        theta: the angle between the projection of point-origin line on the xy plane and the positive direction of the x axis in degree.
        phi: the angle between the projection of point-origin line on the xz plane and the positive direction of the x axis in degree.
    """
    # Compute the transformation matrix from world coordinate system to camera coordinate system:
    transformation_matrix = compute_transformation_matrix(x_c, 0, z_c, 0, theta_c, 0)
    
    # Compute the transformation matrix from camera coordinate system to world coordinate system:
    transformation_matrix_invert = invert_homogeneous_matrix(transformation_matrix)

    # Get the point coordinate in camera coordinate system:
    point_transformed = apply_transformation(point, transformation_matrix_invert)
    
    # Get the point coordinate in camera spherical coordinate system:
    r, theta, phi = cartesian_to_spherical(point_transformed[0], point_transformed[1], point_transformed[2])

    return r, theta, phi



def spherical_to_world(r, theta, phi, x_c, z_c, theta_c):
    """ Convert a point in camera spherical coordinate system to the corresponding point in world coordinate system.
    Args:
        r: the distance from the point to the origin in cm.
        theta: the angle between the projection of point-origin line on the xy plane and the positive direction of the x axis in degree.
        phi: the angle between the projection of point-origin line on the xz plane and the positive direction of the x axis in degree.
        x_c: the ToF x coordinate in world coordinate system in cm.
        z_c: the ToF z coordinate in world coordinate system in cm.
        theta_c: the ToF rotation angle around y-axis in world coordinate in degree.
    Returns:
        point_transformed: an array to indicate the point coordinates in world coordinate system.
    """
    # Get the point coordinate in camera coordinate system:
    x, y, z = spherical_to_cartesian(r, theta, phi)
    
    # Compute the transformation matrix from world coordinate system to camera coordinate system:
    transformation_matrix = compute_transformation_matrix(x_c, 0, z_c, 0, theta_c, 0)
    
    # Get the point coordinate in camera coordinate system:
    point_transformed = apply_transformation(np.array([x, y, z]), transformation_matrix)

    return point_transformed



def check_point(point, x_c, z_c, theta_c):
    """ Chech if a point in world coordinate system is in the ToF field of view.
    Args:
        point: an array to indicate the point coordinates in world coordinate system.
        x_c: the ToF x coordinate in world coordinate system in cm.
        z_c: the ToF z coordinate in world coordinate system in cm.
        theta_c: the ToF rotation angle around y-axis in world coordinate in degree.
    Returns:
        result: a Boolean value to indicate the point is in the ToF field of view or not.
    """
    # Convert the point in world coordinate system to the corresponding point in camera spherical coordinate system:
    r, theta, phi = world_to_spherical(point, x_c, z_c, theta_c)
    
    # Chech if the point is in the ToF field of view:
    if r <= TOF_range and np.abs(theta) <= TOF_angle_s/2 and np.abs(phi) <= TOF_angle_p/2:
        result = True
    else:
        result = False
    
    return result



def calculate_x_0(x_c, z_c, theta_c):
    """ Calculate the x0 value.
    Args:
        x_c: the ToF x coordinate in world coordinate system in cm.
        z_c: the ToF z coordinate in world coordinate system in cm.
        theta_c: the ToF rotation angle around y-axis in world coordinate in degree.
    Returns:
        x_0: x_0 value in cm.
    """
    # Calculate the theoretical x0 maximum value, no matter what the theta_c is:
    x_0_max = (TOF_range**2 - z_c**2)**0.5 + x_c
    
    # Calculate the critical angle based on the value of x0_temp:
    angle_crit = np.degrees(np.arctan2(x_0_max-x_c, z_c))
    
    # Calculate the upper and lower angle boundary based on the theta_c value and ToF field of view TOF_angle_p:
    angle_upper = 90 + TOF_angle_p/2 - theta_c
    angle_lower = 90 - TOF_angle_p/2 - theta_c

    # Calculate the final x_0 value: 
    if angle_crit < angle_lower:
        x_0 = 0
    elif angle_crit > angle_upper:
        x_0 = np.tan(np.radians(angle_upper)) * z_c
    else:
        x_0 = x_0_max

    return x_0



##########################################################
### Optimization Problem
##########################################################

def objective_function(x):
    """ The objective function of the optimization problem, the goal of the optimization is 
        to get the largest value of x0. Use function calculate_x_0 to get the x_0 value.
    Args:
        x: an array presenting the position of camera (x_c, z_c, theta_c).
           x_c: the ToF x coordinate in world coordinate system.
           z_c: the ToF z coordinate in world coordinate system.
           theta_c: the ToF rotation angle around y-axis in world coordinate.
    Returns:
        -x0: the negative of x0.
    """
    x_0 = calculate_x_0(x[0], x[1], x[2])

    return -x_0



# The constraint that the human's head p_3 should be in the ToF's field of view when he is at x_0:
def constraint1(x):

    # Calculate the point of human's head p_3:
    x_0 = calculate_x_0(x[0], x[1], x[2])
    p_3 = np.array([x_0, 0, human_h])

    # Convert the coordinate into the spherical version:
    r, theta, phi = world_to_spherical(p_3, x[0], x[1], x[2])

    return TOF_range - r

def constraint2(x):

    # Calculate the point of human's head p_3:
    x_0 = calculate_x_0(x[0], x[1], x[2])
    p_3 = np.array([x_0, 0, human_h])

    # Convert the coordinate into the spherical version:
    r, theta, phi = world_to_spherical(p_3, x[0], x[1], x[2])

    return TOF_angle_p/2 - np.abs(phi)

# The constraint that the monitoring edge p_2 should be in the ToF's field of view:
def constraint3(x):

    # Get the point of monitoring edge p_2:
    p_2 = np.array([table_l-table_ml, 0, table_h])
    
    # Convert the coordinate into the spherical version:
    r, theta, phi = world_to_spherical(p_2, x[0], x[1], x[2])

    return TOF_range - r

def constraint4(x):

    # Get the point of monitoring edge p_2:
    p_2 = np.array([table_l-table_ml, 0, table_h])
    
    # Convert the coordinate into the spherical version:
    r, theta, phi = world_to_spherical(p_2, x[0], x[1], x[2])

    return TOF_angle_p/2 - np.abs(phi)

# The constraint that the ToF should higher than the safety hight:
def constraint5(x):
    
    return x[1] - (table_h + robot_range + gap)

# The constraint that the ToF should not further than the edge of table:
def constraint6(x):

    return table_l - x[0]

# The constraint that the ToF placement angle theta_c should be in the range 0-90 degrees:
def constraint7(x):

    return x[2]

def constraint8(x):

    return 90 - x[2]



##########################################################
### Running and Results
##########################################################

# Solve the optimization problem:
constraints = (
    {'type': 'ineq', 'fun': constraint1},
    {'type': 'ineq', 'fun': constraint2},
    {'type': 'ineq', 'fun': constraint3},
    {'type': 'ineq', 'fun': constraint4},
    {'type': 'ineq', 'fun': constraint5},
    {'type': 'ineq', 'fun': constraint6},
    {'type': 'ineq', 'fun': constraint7},
    {'type': 'ineq', 'fun': constraint8}
)
initial_guess = [0, table_h + robot_range + gap, 0]
result = minimize(objective_function, initial_guess, constraints=constraints)



# Print the result:
print('Optimal solution:', result.x)
print('x0:', -result.fun)
x_temp, y_temp, z_temp = find_other_coordinates(np.array([result.x[0], 0, result.x[1]]), np.array([table_l, 0, table_h]), 0, 'z')
print('x1:',x_temp)
print('Success:', result.success)
print('Message:', result.message)



##########################################################
### Visualization of the Results
##########################################################

x_c, z_c, theta_c = result.x[0], result.x[1], result.x[2] # pose of the ToF placement
area_l = 400 # the showing floor length range in cm
area_w = 300 # the showing floor width range in cm

# Check the points on the floor is whole body visible or not:
CACHE_FILE_wb = 'matrix_wb_57_cache.npy'
CACHE_FILE_h = 'matrix_h_57_cache.npy'



def compute_whole_body_area_matrix():
    """ Compute an array with Boolean values, presenting the point on the floor is whole body visible or not.
    Returns:
        locations: an array with Boolean values, presenting the point on the floor is whole body visible or not.
    """
    locations = np.ones((area_l+1, area_w*2+1)) # initialize the array

    for i,j in np.ndindex(locations.shape):
        x = i # the floor point x coordinate in cm
        y = j - area_w # the floor point y coordinate in cm
    
        # If at this location, the human's feet are invisible:
        if check_point(np.array([x,y,0]), x_c, z_c, theta_c) == False:
            locations[i, j] = 0 
    
        # If at this location, the human's head is invisible:
        if check_point(np.array([x,y,human_h]), x_c, z_c, theta_c) == False:
            locations[i, j] = 0 
    
        # Calculate the intersection point of the xy plane at table hight and the line segment between floor point and ToF point:
        x_temp, y_temp, z_temp = find_other_coordinates(np.array([x,y,0]), np.array([x_c,0,z_c]), table_h, 'z')   
    
        # If at this location, the human's feet are invisible because of the occlusion of table:
        if np.abs(x_temp) <= table_l and np.abs(y_temp) <= table_w/2:
            locations[i, j] = 0    
  
    return locations



def get_whole_body_area_matrix(use_cache=True):
    """ Get the array with Boolean values, presenting the point on the floor is whole body visible or not.
    Args:
        use_cache: a Boolean value indicating to read from cache or not.
    Returns:
        locations: an array with Boolean values, presenting the point on the floor is whole body visible or not.
    """
    if use_cache and os.path.exists(CACHE_FILE_wb):
        locations = np.load(CACHE_FILE_wb)
    else:
        locations = compute_whole_body_area_matrix()
        np.save(CACHE_FILE_wb, locations)
    return locations



def compute_hands_area_matrix():
    """ Compute an array with Boolean values, presenting the point on the table is hands visible or not.
    Returns:
        locations: an array with Boolean values, presenting the point on the table is hands visible or not.
    """
    locations = np.ones((table_l+1,table_w+1)) # initialize the array

    for i,j in np.ndindex(locations.shape):
        x = i # the floor point x coordinate in cm
        y = j - table_w/2 # the floor point y coordinate in cm
    
        # If at this location, the human's hands are invisible:
        if check_point(np.array([x,y,table_h]), x_c, z_c, theta_c) == False:
            locations[i, j] = 0 
    
    return locations



def get_hands_area_matrix(use_cache=True):
    """ Get the array with Boolean values, presenting the point on the table is hands visible or not.
    Args:
        use_cache: a Boolean value indicating to read from cache or not.
    Returns:
        locations: an array with Boolean values, presenting the point on the table is hands visible or not.
    """
    if use_cache and os.path.exists(CACHE_FILE_h):
        locations = np.load(CACHE_FILE_h)
    else:
        locations = compute_hands_area_matrix()
        np.save(CACHE_FILE_h, locations)
    return locations



# # Visualization:
# plt.figure(figsize=(12, 8))

# # Plot the whole body visible area:
# locations = get_whole_body_area_matrix(use_cache=True)
# binary_array = locations == 1
# plt.contour(binary_array, colors='red', linewidths=1)
# plt.contourf(binary_array, levels=[0.5, 1], colors=['#f1c232'])

# # Plot the hands visible area:
# locations_h = get_hands_area_matrix(use_cache=True)
# locations_h_modified = np.zeros((area_l+1,area_w*2+1))
# locations_h_modified[0:int(table_l+1), int(area_w-table_w/2):int(area_w+table_w/2+1)] = locations_h
# binary_array_h = locations_h_modified == 1
# plt.contour(binary_array_h, colors='red', linewidths=1)
# plt.contourf(binary_array_h, levels=[0.5, 1], colors=['#5b5b5b'])

# # Plot the table:
# current_axis = plt.gca()
# rect = patches.Rectangle((area_w-table_w/2,0), table_w, table_l, linewidth=1, edgecolor='gray', facecolor='gray', alpha=0.5)
# current_axis.add_patch(rect)

# # Add legend:
# legend_elements = [
#     patches.Patch(facecolor='#f1c232', edgecolor='red', linewidth=1, label='Whole-body monitoring area'),
#     patches.Patch(facecolor='#5b5b5b', edgecolor='red', linewidth=1, label='On-table hands monitoring area'),
#     patches.Patch(facecolor='gray', edgecolor='gray', alpha=0.5, label='Unmonitored table area')
# ]
# plt.legend(handles=legend_elements, loc='upper right')

# # Adjust the axis:
# current_axis.set_aspect('equal', adjustable='box')
# new_x_labels = np.arange(-area_w, area_w+50, 50)*-1
# plt.xticks(ticks=np.arange(0,area_w*2+50, 50), labels=new_x_labels)
# plt.arrow(area_w, -area_l*0.1, 0, area_l+area_l*0.1, color='blue', head_width=10, head_length=20, length_includes_head=True)
# plt.text(area_w+10, area_l-10, 'x (cm)', color='blue', fontsize=12, ha='left', va='center')
# plt.arrow(area_w*2, 0, -area_w*2, 0, color='blue', head_width=10, head_length=20, length_includes_head=True)
# plt.text(10, 15, 'y (cm)', color='blue', fontsize=12, ha='left', va='center')

# # Add key points:
# plt.scatter(area_w, x_c, color='green', s=20)
# plt.text(area_w+5, x_c, 'ToF ('+"{:.2f}".format(x_c)+', 0, '+"{:.2f}".format(z_c)+')', color='green', fontsize=12, ha='left', va='center')

# plt.scatter(area_w, -result.fun, color='red', s=20)
# plt.text(area_w+5, -result.fun+10, '('+"{:.2f}".format(-result.fun)+', 0, 0)', color='red', fontsize=12, ha='left', va='center')

# plt.scatter(area_w, x_temp, color='red', s=20)
# plt.text(area_w+5, x_temp-10, '('+"{:.2f}".format(x_temp)+', 0, 0)', color='red', fontsize=12, ha='left', va='center')

# plt.scatter(area_w-table_w/2, table_l, color='red', s=20)
# plt.text(area_w-table_w/2-150, table_l, '('+"{:.2f}".format(table_l)+', '+"{:.2f}".format(table_w/2)+', '+"{:.2f}".format(table_h)+')', color='red', fontsize=12, ha='left', va='center')
 
# # # Add key points only for 74:
# # # array_temp = np.arange(0,1,0.01) + 62 # (132.95, 62-63, 0)
# # # array_check = np.ones(100)
# # # for i in range(0, 100):
# # #     if check_point(np.array([132.95, array_temp[i],0]), x_c, z_c, theta_c) == False:
# # #         array_check[i] = 0 
# # #     if check_point(np.array([132.95, array_temp[i],human_h]), x_c, z_c, theta_c) == False:
# # #         array_check[i] = 0 
# # #     x_temp, y_temp, z_temp = find_other_coordinates(np.array([132.95, array_temp[i],0]), np.array([x_c,0,z_c]), table_h, 'z')   
# # #     if np.abs(x_temp) <= table_l and np.abs(y_temp) <= table_w/2:
# # #         array_check[i] = 0 
# # p_a = np.array([132.95, 62.72]) # (132.95, 62.72, 0)
# # plt.scatter(area_w-p_a[1], p_a[0], color='red', s=20)
# # plt.text(area_w-p_a[1]-125, p_a[0], '('+"{:.2f}".format(p_a[0])+', '+"{:.2f}".format(p_a[1])+', 0)', color='red', fontsize=12, ha='left', va='center')

# # # array_temp = np.arange(0,1,0.01) + 51 # (30, 51-52, 102.5)
# # # array_check = np.ones(100)
# # # for i in range(0, 100):
# # #     if check_point(np.array([30.001, array_temp[i],table_h]), x_c, z_c, theta_c) == False:
# # #         array_check[i] = 0 
# # p_b = np.array([30, 51.45]) # (30, 51.45, 102.5)
# # plt.scatter(area_w-p_b[1], p_b[0], color='red', s=20)
# # plt.text(area_w-p_b[1]-150, p_b[0], '('+"{:.2f}".format(p_b[0])+', '+"{:.2f}".format(p_b[1])+', '+"{:.2f}".format(table_h)+')', color='red', fontsize=12, ha='left', va='center')

# # # array_temp = np.arange(0,1,0.01) + 51 # (51-52, 60, 102.5)
# # # array_check = np.ones(100)
# # # for i in range(0, 100):
# # #     if check_point(np.array([array_temp[i], 60, table_h]), x_c, z_c, theta_c) == False:
# # #         array_check[i] = 0 
# # p_c = np.array([51.18, 60]) # (51.18, 60, 102.5)
# # plt.scatter(area_w-p_c[1], p_c[0], color='red', s=20)
# # plt.text(area_w-p_c[1]-150, p_c[0], '('+"{:.2f}".format(p_c[0])+', '+"{:.2f}".format(p_c[1])+', '+"{:.2f}".format(table_h)+')', color='red', fontsize=12, ha='left', va='center')

# # # array_temp1 = np.arange(0,2,0.01) + 315 # (315-317, 134-135, 0)
# # # array_temp2 = np.arange(0,1,0.01) + 134
# # # array_check = np.ones((200,100))
# # # for i in range(0, 200):
# # #     for j in range(0, 100):
# # #         if check_point(np.array([array_temp1[i], array_temp2[j],0]), x_c, z_c, theta_c) == False:
# # #             array_check[i,j] = 0 
# # #         if check_point(np.array([array_temp1[i], array_temp2[j],human_h]), x_c, z_c, theta_c) == False:
# # #             array_check[i,j] = 0 
# # #         x_temp, y_temp, z_temp = find_other_coordinates(np.array([array_temp1[i], array_temp2[j],0]), np.array([x_c,0,z_c]), table_h, 'z')   
# # #         if np.abs(x_temp) <= table_l and np.abs(y_temp) <= table_w/2:
# # #             array_check[i,j] = 0 
# # # np.save('point_checking1.npy', array_check)
# # p_d = np.array([316.88, 134.84]) # (316.88, 134.84, 0)
# # plt.scatter(area_w-p_d[1], p_d[0], color='red', s=20)
# # plt.text(area_w-p_d[1]-125, p_d[0], '('+"{:.2f}".format(p_d[0])+', '+"{:.2f}".format(p_d[1])+', 0)', color='red', fontsize=12, ha='left', va='center')

# # Add key points only for 57:
# plt.scatter(area_w-table_w/2, table_l-table_ml, color='red', s=20)
# plt.text(area_w-table_w/2-150, table_l-table_ml, '('+"{:.2f}".format(table_l-table_ml)+', '+"{:.2f}".format(table_w/2)+', '+"{:.2f}".format(table_h)+')', color='red', fontsize=12, ha='left', va='center')

# xp, yp, zp = find_other_coordinates(np.array([x_c, 0, z_c]), np.array([table_l, table_w/2, table_h]), 0, 'z')
# plt.scatter(area_w-yp, xp, color='red', s=20)
# plt.text(area_w-yp-15, xp+10, '('+"{:.2f}".format(xp)+', '+"{:.2f}".format(yp)+', 0)', color='red', fontsize=12, ha='left', va='center')

# # array_temp = np.arange(0,1,0.01) + 127 # (127-128, 112.52, 0)
# # array_check = np.ones(100)
# # for i in range(0, 100):
# #     if check_point(np.array([array_temp[i],112.52,0]), x_c, z_c, theta_c) == False:
# #         array_check[i] = 0 
# #     if check_point(np.array([array_temp[i],112.52,human_h]), x_c, z_c, theta_c) == False:
# #         array_check[i] = 0 
# #     x_temp, y_temp, z_temp = find_other_coordinates(np.array([array_temp[i],112.52,0]), np.array([x_c,0,z_c]), table_h, 'z')   
# #     if np.abs(x_temp) <= table_l and np.abs(y_temp) <= table_w/2:
# #         array_check[i] = 0 
# p_a = np.array([127.15, 112.52]) # (127.15, 112.52, 0)
# plt.scatter(area_w-p_a[1], p_a[0], color='red', s=20)
# plt.text(area_w-p_a[1]-130, p_a[0], '('+"{:.2f}".format(p_a[0])+', '+"{:.2f}".format(p_a[1])+', 0)', color='red', fontsize=12, ha='left', va='center')

# # array_temp1 = np.arange(0,1,0.01) + 249 # (249-250, 187-188, 0)
# # array_temp2 = np.arange(0,1,0.01) + 187
# # array_check = np.ones((100,100))
# # for i in range(0, 100):
# #     for j in range(0, 100):
# #         if check_point(np.array([array_temp1[i], array_temp2[j],0]), x_c, z_c, theta_c) == False:
# #             array_check[i,j] = 0 
# #         if check_point(np.array([array_temp1[i], array_temp2[j],human_h]), x_c, z_c, theta_c) == False:
# #             array_check[i,j] = 0 
# #         x_temp, y_temp, z_temp = find_other_coordinates(np.array([array_temp1[i], array_temp2[j],0]), np.array([x_c,0,z_c]), table_h, 'z')   
# #         if np.abs(x_temp) <= table_l and np.abs(y_temp) <= table_w/2:
# #             array_check[i,j] = 0 
# # np.save('point_checking2.npy', array_check)
# p_b = np.array([249.04, 187.53]) # (249.04, 187.53, 0)
# plt.scatter(area_w-p_b[1], p_b[0], color='red', s=20)
# plt.text(area_w-p_b[1]-110, p_b[0]+15, '('+"{:.2f}".format(p_b[0])+', '+"{:.2f}".format(p_b[1])+', 0)', color='red', fontsize=12, ha='left', va='center')

# # Add title and show:
# plt.title("Top view of workspace (primary angle: "+str(TOF_angle_p)+" degrees)")
# plt.show()




