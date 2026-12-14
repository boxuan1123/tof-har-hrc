import pandas as pd
import numpy as np
from scipy.signal import butter, filtfilt
import matplotlib.pyplot as plt
from pykalman import KalmanFilter
from scipy import interpolate
from collections import deque



########################################################################################################################################################################
### Kalman Filtering
########################################################################################################################################################################

class KalmanFilter3D:
    
    def __init__(self):
        self.reset()
        self.started = False


    def reset(self):
        
        # State Vector:
        self.x = np.zeros(6)

        # State Transition Matrix:
        self.F = np.array([[1, 0, 0, 1, 0, 0],  
                           [0, 1, 0, 0, 1, 0],
                           [0, 0, 1, 0, 0, 1],
                           [0, 0, 0, 1, 0, 0],
                           [0, 0, 0, 0, 1, 0],
                           [0, 0, 0, 0, 0, 1]], dtype=float)        
        
        # Observation Matrix:
        self.H = np.array([[1, 0, 0, 0, 0, 0],   
                           [0, 1, 0, 0, 0, 0],
                           [0, 0, 1, 0, 0, 0]])
        
        # Prediction Covariance Matrix:
        self.P = np.eye(6, dtype=float)

        # Process Noise Covariance Matrix
        self.Q = np.eye(6, dtype=float) * 0.01 * 1
        
        # Measurement Noise Covariance Matrix
        self.R = np.eye(3, dtype=float) * 0.1 * 1


    def predict(self, dt):
        
        self.F[0, 3] = dt
        self.F[1, 4] = dt
        self.F[2, 5] = dt
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q


    def update(self, z):
        
        y = z - self.H @ self.x                  # Observation z, Innovation y
        S = self.H @ self.P @ self.H.T + self.R  # Innovation Covariance
        K = self.P @ self.H.T @ np.linalg.inv(S) # Kalman Gain

        self.x = self.x + K @ y
        self.P = (np.eye(6) - K @ self.H) @ self.P



def apply_kalman(data_deque, time_deque, kalman_filter):
    
    # Find the index of valid element in data_deque:
    valid_positions = [i for i, v in enumerate(data_deque) if not np.any(np.isnan(v))]
    
    # If the kalman filter is not started:
    if kalman_filter.started == False:
           
        # If 2 valid points in the deque:
        if len(valid_positions) == 2:

            # Calculate velocity:
            pos1 = data_deque[valid_positions[0]]  # second last valid position
            pos2 = data_deque[valid_positions[1]]  # last valid position
            dt = time_deque[valid_positions[1]] - time_deque[valid_positions[0]]
            velocity = (pos2 - pos1) / dt          # estimated velocity

            # Update kalman filter initail state:
            kalman_filter.x[:3] = pos1
            kalman_filter.x[3:] = velocity
            
            # Update kalman filter state:
            kalman_filter.started = True
            kalman_filter.predict(dt)

            # Update estimation:
            estimated = kalman_filter.x
            return estimated
        
        # If 0 or 1 valid points in the deque:
        else:
            # Update estimation:
            estimated = np.array([data_deque[-1][0],data_deque[-1][1],data_deque[-1][2],np.nan,np.nan,np.nan])
            return estimated   
    
    # If the kalman filter is started:
    else:
        
        # Prediction step:
        dt = time_deque[-1] - time_deque[-2]
        kalman_filter.predict(dt)

        # If there is still valid point in the deque:
        if len(valid_positions) > 0:
            
            # If z is observed:
            z = data_deque[-1] # new observed position
            if not np.any(np.isnan(z)):  

                # Update step:
                kalman_filter.update(z)
                
                # Update estimation:
                estimated = kalman_filter.x
                return estimated   
    
            else:

                # Only Prediction Step，no update step:
                # Update estimation:
                estimated = kalman_filter.x 
                return estimated
        
        # If there is no valid point in the deque:
        else: 

            # Update estimation:
            estimated = kalman_filter.x 

            # Reset kalman filter:
            kalman_filter.reset()
            kalman_filter.started = False
            
            return estimated





########################################################################################################################################################################
### Ground Truth Data Generation
########################################################################################################################################################################

# Define the Earth's semimajor and semiminor axes:
a = 6378137.0       # the Earth's semimajor axe
b = 6356752.314245  # the Earth's semiminor axe


def geodetic_to_ecef(lat, lon, h):
    """Convert latitude, longitude and altitude to geocentric rectangular coordinate system (ECEF)
    """
    lat_rad = np.radians(lat)
    lon_rad = np.radians(lon)
    
    N = a**2 / np.sqrt(a**2 * np.cos(lat_rad)**2 + b**2 * np.sin(lat_rad)**2)
    
    X = (N + h) * np.cos(lat_rad) * np.cos(lon_rad)
    Y = (N + h) * np.cos(lat_rad) * np.sin(lon_rad)
    Z = ((b**2 / a**2) * N + h) * np.sin(lat_rad)
    
    return np.array([X, Y, Z])


def rigid_transform_3D(A, B):
    """ Use SVD to solve the rigid body transformation matrix: the rotation and translation matrix from A to B.
        A and B are the coordinates of corresponding points, size Nx3.
        Return the rotation matrix R and the translation vector T.
    """
    assert len(A) == len(B)
    
    # Calculate the centroid:
    centroid_A = np.mean(A, axis=0)
    centroid_B = np.mean(B, axis=0)
    
    # Decentration:
    AA = A - centroid_A
    BB = B - centroid_B
    
    # Calculate the covariance matrix:
    H = AA.T @ BB
    
    # SVD decomposition:
    U, S, Vt = np.linalg.svd(H)
    
    # Calculate the rotation matrix:
    R = Vt.T @ U.T
    
    # Prevent reflection (ensure orthogonality):
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    
    # Calculate the translation vector:
    T = centroid_B.T - R @ centroid_A.T
    
    return R, T


def get_groud_truth(data_name, gt_frame_number, p1, p2, p3, p4, est_data_name, begin, end):

    # Loading latitude, longitude and altitude data:
    gt_data = pd.read_csv(data_name+'/_all_locations.csv')
    times_gt = gt_data ['time'].values[3:gt_frame_number].astype(float) # ground truth timestamp sequence 
    lats = gt_data ['latitude'].values[3:gt_frame_number]               # ground truth latitude sequence 
    lons= gt_data ['longitude'].values[3:gt_frame_number]               # ground truth longitude sequence 
    hs = gt_data ['altitude'].values[3:gt_frame_number]                 # ground truth altitude sequence 

    # The geographical coordinates (latitude, longitude and altitude) of 4 known points:
    geodetic_points = [[lats[p1-1], lons[p1-1], hs[p1-1]],  # geographical coordinates of point 1
                       [lats[p2-1], lons[p2-1], hs[p2-1]],  # geographical coordinates of point 2
                       [lats[p3-1], lons[p3-1], hs[p3-1]],  # geographical coordinates of point 3
                       [lats[p4-1], lons[p4-1], hs[p4-1]]]  # geographical coordinates of point 4

    # The corresponding coordinates in the world coordinate system of 4 known points:
    world_points = [[0.64, 0.6, 0.11],    # world coordinates of point 1
                    [-0.12, 0.6, 0.11],   # world coordinates of point 2
                    [-0.12, -0.6, 0.11],  # world coordinates of point 3
                    [0.64, -0.6, 0.11]]   # world coordinates of point 4

    # Convert geographic coordinates to ECEF coordinates:
    ecef_points = np.array([geodetic_to_ecef(lat, lon, h) for lat, lon, h in geodetic_points])

    # Solving the rotation and translation matrices using rigid body transformations:
    R, T = rigid_transform_3D(ecef_points, world_points)

    # Convert points in a sequence to ECEF:
    ecef_seq = np.array([geodetic_to_ecef(lat, lon, h) for lat, lon, h in zip(lats, lons, hs)])

    # Apply the rigid body transformation matrix to get the world coordinates:
    world_seq = ((R @ ecef_seq.T).T + T)*1000
    print(np.shape(world_seq))
    # Filter the data with Kalman Filtering:
    GT = [] 
    data_deque = deque(maxlen=100) 
    time_deque = deque(maxlen=100) 
    kalman_filter = KalmanFilter3D()
    for i in range(0, np.shape(world_seq)[0]):
        time_deque.append(times_gt[i])     
        data_deque.append(world_seq[i])
        vnp = apply_kalman(data_deque, time_deque, kalman_filter)
        GT.append(vnp)
    GT = np.array(GT)
    x_gt = GT[:,0]             # ground truth world x coordinate sequence
    y_gt = GT[:,1]             # ground truth world y coordinate sequence
    z_gt = GT[:,2]             # ground truth world z coordinate sequence
    vx_gt = GT[:,3]            # ground truth world vx coordinate sequence
    vy_gt = GT[:,4]            # ground truth world vy coordinate sequence
    vz_gt = GT[:,5]            # ground truth world vz coordinate sequence

    # Align the timestamp of measurement and ground truth, get the asked ground truth:
    est_data = pd.read_csv(data_name+'/'+est_data_name)
    times = np.asarray(est_data.iloc[begin:end, 0])
    x = np.asarray(est_data.iloc[begin:end, 1])
    y = np.asarray(est_data.iloc[begin:end, 2])    
    z = np.asarray(est_data.iloc[begin:end, 3])
    vx = np.asarray(est_data.iloc[begin:end, 4])
    vy = np.asarray(est_data.iloc[begin:end, 5])    
    vz = np.asarray(est_data.iloc[begin:end, 6])

    aligned_x = np.interp(times, times_gt, x_gt)
    aligned_y = np.interp(times, times_gt, y_gt)
    aligned_z = np.interp(times, times_gt, z_gt)
    aligned_vx = np.interp(times, times_gt, vx_gt)
    aligned_vy = np.interp(times, times_gt, vy_gt)
    aligned_vz = np.interp(times, times_gt, vz_gt)

    return x, y, z, vx, vy, vz, aligned_x, aligned_y, aligned_z, aligned_vx, aligned_vy, aligned_vz





########################################################################################################################################################################
### Test and Plot
########################################################################################################################################################################

x, y, z, vx, vy, vz, aligned_x, aligned_y, aligned_z, aligned_vx, aligned_vy, aligned_vz = get_groud_truth(data_name='Data_Evaluation/test_imu_01', 
                                                                                                           gt_frame_number=2520, 
                                                                                                           p1=56, 
                                                                                                           p2=142, 
                                                                                                           p3=402, 
                                                                                                           p4=478, 
                                                                                                           est_data_name='EstiHumanCOM.csv',
                                                                                                           begin=500, 
                                                                                                           end=1262)


valid_indices = ~np.isnan(x) & ~np.isnan(y) & ~np.isnan(aligned_y) & ~np.isnan(aligned_y)
distances = np.sqrt((x[valid_indices] - aligned_x[valid_indices])**2 + (y[valid_indices] - aligned_y[valid_indices])**2)
mean_distance = np.mean(distances)
print(mean_distance)


def show_smooth_2D(x, y, aligned_x, aligned_y):
    
    plt.figure(figsize=(21, 9))
    # for i in range(len(x)):
    #     plt.plot([x[i], aligned_x[i]], [y[i], aligned_y[i]], color='gray', linestyle='-', linewidth=0.5)
    plt.plot(aligned_x[45:715], aligned_y[45:715], color = 'red', label='GT')
    plt.plot(x[45:715], y[45:715], color = 'blue', label='Ests')
    #plt.legend()
    plt.xlabel('X Position (mm)')
    plt.ylabel('Y Position (mm)')
    plt.grid()
    plt.axis('equal')
    plt.xlim(0, 4000)
    plt.ylim(-500, 1000) 
    plt.xticks(np.arange(0, 4001, 500)) 
    plt.yticks(np.arange(-500, 1001, 500))
    plt.show()

# show_smooth_2D(x, y, aligned_x, aligned_y)


x, y, z, vx, vy, vz, aligned_x, aligned_y, aligned_z, aligned_vx, aligned_vy, aligned_vz = get_groud_truth(data_name='Data_Evaluation/test_hand_imu', 
                                                                                                           gt_frame_number=2000, 
                                                                                                           p1=35, 
                                                                                                           p2=121, 
                                                                                                           p3=351, 
                                                                                                           p4=405, 
                                                                                                           est_data_name='EstiHandPCD.csv',
                                                                                                           begin=475, 
                                                                                                           end=1262)
