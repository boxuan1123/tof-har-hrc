import matplotlib.pyplot as plt
from openni import openni2
import platform
import numpy as np
import cv2
import open3d as o3d
import torch
from ultralytics import YOLO
import os
import time
from collections import deque
import copy
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment





########################################################################################################################################################################
### Visualization
########################################################################################################################################################################

def draw_depth_image(input_array, save_path="", SAVE=False, SHOW=False):
    """ Convert the depth array data to a depth image, show and store the result.
    Args:
        input_array: An array of the depth image, (height, width).
        save_path: The path to store the result.
        SHOW: A Boolean value indicating show the result or not.
        SAVE: A Boolean value indicating save the result or not.
    Returns:
        depth_img: An array of the drawing result, (height*10, width*10, 3).
    """
    # Normalize the depth image array:
    out_of_range = input_array > max_dist
    input_array[out_of_range] = max_dist
    too_close_range = input_array < min_dist
    input_array[too_close_range] = min_dist
    depth_array_norm = (input_array - min_dist) * 255.0 / (max_dist - min_dist)

    # Denoise the depth image array based on a spatial filter:
    if depth_filter_type == "gaussian":
        depth_array_filtered = cv2.GaussianBlur(depth_array_norm.astype(np.uint8), (depth_kernel_size, depth_kernel_size), 0)
    elif depth_filter_type == "median":
        depth_array_filtered = cv2.medianBlur(depth_array_norm.astype(np.uint8), depth_kernel_size)
    elif depth_filter_type == "non":
        depth_array_filtered = depth_array_norm

    # Upscale the size of depth image array to 10 times of the original one:
    depth_array_up = cv2.resize(depth_array_filtered, (width*10, height*10), interpolation=depth_interpolation)

    # Draw the depth image:
    if depth_img_type == "pseudocolor":
        depth_img = cv2.applyColorMap(depth_array_up.astype(np.uint8), color_mode)
        depth_img[depth_array_up == 0] = [0, 0, 0]
    elif depth_img_type == "grayscale":
        depth_img = depth_array_up.astype(np.uint8)
        depth_img = cv2.cvtColor(depth_img, cv2.COLOR_GRAY2BGR)
    else:
        print("Wrong input of depth_img_type!")

    # Display image:
    if SHOW:
        cv2.namedWindow("Depth View", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Depth View", np.shape(depth_img)[1], np.shape(depth_img)[0])
        cv2.imshow("Depth View", depth_img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    # Save the result:
    if SAVE:
        cv2.imwrite(save_path, depth_img)

    return depth_img



def draw_IR_image(input_array, save_path="", SAVE=False, SHOW=False):
    """ Convert the IR data to a IR intensity image, show and store the result.
    Args:
        input_array: An array of the IR image, (height, width).
        save_path: The path to store the result.
        SHOW: A Boolean value indicating show the result or not.
        SAVE: A Boolean value indicating save the result or not.
    Returns:
        IR_img: An array of the drawing result, (height*10, width*10, 3).
    """
    # Normalize the IR intensity image array:
    if max_intensity == 0:  # If max_intensity == 0, the normalizing of IR array is based on single frame:
        min_IR = np.min(input_array)
        max_IR = np.max(input_array)
        IR_array_norm = (input_array - min_IR) * 255.0 / (max_IR - min_IR)
    if max_intensity > 0: # If max_intensity > 0, the normalizing of IR array is based on thresholding:
        min_IR = 0
        max_IR = max_intensity
        out_of_range = input_array > max_IR
        input_array[out_of_range] = max_IR
        IR_array_norm = (input_array - min_IR) * 255.0 / (max_IR - min_IR)
    if max_intensity == -1: # If max_intensity == -1, the normalizing of IR array is based on CLAHE:
        min_IR = np.min(input_array)
        max_IR = np.max(input_array)
        IR_array_norm = (input_array - min_IR) * 255.0 / (max_IR - min_IR)
        img = IR_array_norm.astype(np.uint8)                                    # convert IR intensity array to a gray-scale image.
        clahe = cv2.createCLAHE(clipLimit=clipLimit, tileGridSize=tileGridSize) # define a CLAHE.
        IR_array_norm = clahe.apply(img)                                        # normalize the IR array based on defined CLAHE.

    # Denoise the IR intensity image array based on a spatial filter:
    if IR_filter_type == "gaussian":
        IR_array_filtered = cv2.GaussianBlur(IR_array_norm.astype(np.uint8), (IR_kernel_size, IR_kernel_size), 0)
    elif IR_filter_type == "median":
        IR_array_filtered = cv2.medianBlur(IR_array_norm.astype(np.uint8), IR_kernel_size)
    elif IR_filter_type == "non":
        IR_array_filtered = IR_array_norm

    # Upscale the size of IR intensity image array to 10 times of the original one:
    IR_array_up = cv2.resize(IR_array_filtered, (width*10, height*10), interpolation=IR_interpolation)

    # Draw the IR intensity image:
    IR_img = IR_array_up.astype(np.uint8)
    IR_img = cv2.cvtColor(IR_img, cv2.COLOR_GRAY2BGR)

    # Display image:
    if SHOW:
        cv2.namedWindow("IR Intensity View", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("IR Intensity View", np.shape(IR_img)[1], np.shape(IR_img)[0])
        cv2.imshow("IR Intensity View", IR_img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    # Save the result:
    if SAVE:
        cv2.imwrite(save_path, IR_img)

    return IR_img



def draw_IR_img_for_yolo(input_IR):
    """ Convert the IR data to a IR intensity image, for yolo skeleton extraction.
    Args:
        input_array: An array of the IR image, (height, width).
    Returns:
        IR_img: An array of the drawing result, (height*10, width*10, 3).
    """
    # Normalize the IR intensity image array:
    min_IR = 0
    max_IR = 900
    out_of_range = input_IR > max_IR
    input_IR[out_of_range] = max_IR
    input_IR_norm = (input_IR - min_IR) * 255.0 / (max_IR - min_IR)

    # Upscale the size of IR intensity image array to 10 times of the original one:
    IR_array_up = cv2.resize(input_IR_norm, (width*10, height*10), interpolation=cv2.INTER_LINEAR)

    # Draw the IR intensity image:
    IR_img = cv2.cvtColor(IR_array_up.astype(np.uint8), cv2.COLOR_GRAY2BGR)

    return IR_img



class Point_Cloud_Visualizer:

    def __init__(self):
        """ Construct a point-cloud visualizer using Open3D.
        """

        def create_lineset(size_x, size_z, step):
            """ Create the line set on a plane (xy or xz or yz) for a grid.
            Args:
                size_x: Lenght of x-axis in mm.
                size_z: Lenght of z-axis in mm.
                step: Step in axes in mm.
            Returns:
                line_set: line set on a plane.
            """
            # Initialize two lists for lines and points:
            lines = []
            points = []

            # Create lines in X direction:
            for i in range(int(size_x / step) + 1):
                x = -size_x / 2 + i * step
                points.append([x, 0, -size_z / 2])
                points.append([x, 0, size_z / 2])
                lines.append([2 * i, 2 * i + 1])

            # Create lines in Z direction:
            for j in range(int(size_z / step) + 1):
                z = -size_z / 2 + j * step
                points.append([-size_x / 2, 0, z])
                points.append([size_x / 2, 0, z])
                lines.append([2 * j + 2 * (int(size_x / step) + 1), 2 * j + 1 + 2 * (int(size_x / step) + 1)])

            # Create LineSet object:
            line_set = o3d.geometry.LineSet()
            line_set.points = o3d.utility.Vector3dVector(points)
            line_set.lines = o3d.utility.Vector2iVector(lines)
            line_set.paint_uniform_color([0.7, 0.7, 0.7])

            return line_set


        def create_grids(x_length = 6000, y_length = 5000, z_length = 2500, step = 500):
            """ Create the line set on a plane (xy or xz or yz) for a grid.
            Args:
                x_length: Lenght of x-axis in mm.
                y_length: Lenght of y-axis in mm.
                z_length: Lenght of z-axis in mm.
                step: Step in axes in mm.
            Returns:
                grid_xz: Line set on the xz plane for a grid.
                grid_xy: Line set on the xy plane for a grid.
                grid_yz: Line set on the yz plane for a grid.
            """
            # Create the grid on xz plane:
            grid_xz = create_lineset(x_length, z_length, step)
            grid_xz.translate([x_length/2, -y_length/2, z_length/2-table_height])

            # Create the grid on xy plane:
            grid_xy = create_lineset(x_length, y_length, step)
            grid_xy.rotate(o3d.geometry.get_rotation_matrix_from_axis_angle([np.pi/2, 0, 0]))
            grid_xy.translate([x_length/2, 0, -table_height])

            # Create the grid on yz plane:
            grid_yz = create_lineset(y_length, z_length, step)
            grid_yz.rotate(o3d.geometry.get_rotation_matrix_from_axis_angle([0, 0, np.pi/2]))
            grid_yz.translate([0, 0, z_length/2-table_height])

            return grid_xz, grid_xy, grid_yz


        # Initialize an Open3D visualizer and create its window:
        self.vis = o3d.visualization.Visualizer()
        self.vis.create_window(window_name='Human Point-cloud', width=800, height=800)

        # Create and add grids:
        grid_xz, grid_xy, grid_yz = create_grids()
        self.vis.add_geometry(grid_xz)
        self.vis.add_geometry(grid_xy)
        self.vis.add_geometry(grid_yz)

        # Create and add coordinate frame:
        coordinate_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=500, origin=[0, 0, 0])
        self.vis.add_geometry(coordinate_frame)

        # Initialize the point-cloud and add it to the visualizer:
        self.point_cloud = o3d.geometry.PointCloud()
        self.vis.add_geometry(self.point_cloud)

        # Initialize the human point sphere and add it to the visualizer:
        self.human_sphere = o3d.geometry.TriangleMesh.create_sphere(radius=29)
        self.vis.add_geometry(self.human_sphere)

        # Initialize the hand1 point sphere and add it to the visualizer:
        self.hand1_sphere = o3d.geometry.TriangleMesh.create_sphere(radius=29)
        self.hand1_sphere.paint_uniform_color([0, 0, 1]) # blue
        self.vis.add_geometry(self.hand1_sphere)

        # Initialize the hand2 point sphere and add it to the visualizer:
        self.hand2_sphere = o3d.geometry.TriangleMesh.create_sphere(radius=29)
        self.hand2_sphere.paint_uniform_color([1, 0, 1]) # purple
        self.vis.add_geometry(self.hand2_sphere)

        # Set the initial observation point, direction, and zooming scale:
        view_ctl = self.vis.get_view_control()
        view_ctl.set_lookat([-1000, 1000, 2000]) # observation point
        view_ctl.set_front([-1, 0.5, 0.5])       # observation forward direction
        view_ctl.set_up([0, 0, 1])               # observation up direction
        view_ctl.set_zoom(0.2)                   # zooming scale


    def show(self, points, human_point, hand1_point, hand2_point):
        """ Update the point-cloud and key-point shperes.
        Args:
            points: point-cloud' coordiantes, [array (points amount, 3)].
            human_point: human point coordinate, [array (3, )].
            hand1_point: hand1 point coordinate, [array (3, )].
            hand2_point: hand2 point coordinate, [array (3, )].
        """
        # Update point-cloud:
        if points is not None and points.shape[0]>0:
            # If points isn't None, update the self.point_cloud with points:
            self.point_cloud.points = o3d.utility.Vector3dVector(points)
            green_color = np.array([[0.53, 0.81, 0.92]] * len(self.point_cloud.points)) # sky blue
            self.point_cloud.colors = o3d.utility.Vector3dVector(green_color)
        else:
            # If points is None, update the self.point_cloud with a point at origin point:
            self.point_cloud.points = o3d.utility.Vector3dVector(np.array([[0, 0, 0]]))
        self.vis.update_geometry(self.point_cloud)

        # Update human sphere:
        self.human_sphere.translate(-np.array(self.human_sphere.get_center())) # translate the sphere back to the origin point
        if not np.any(np.isnan(human_point)):
            # If the value of human_point is valid, translate the sphere to its location:
            self.human_sphere.translate(human_point)
            if human_point[0] > 3000:
                self.human_sphere.paint_uniform_color([0, 1, 0]) # green
            elif 2000 < human_point[0] <= 3000:
                self.human_sphere.paint_uniform_color([1, 1, 0]) # yellow
            elif 1000 < human_point[0] <= 2000:
                self.human_sphere.paint_uniform_color([1.0, 0.65, 0.0]) # orange
            else:
                self.human_sphere.paint_uniform_color([1, 0, 0]) # red
        self.vis.update_geometry(self.human_sphere)

        # Update hand1 sphere:
        self.hand1_sphere.translate(-np.array(self.hand1_sphere.get_center())) # translate the sphere back to the origin point
        if not np.any(np.isnan(hand1_point)):
            # If the value of hand1_point is valid, translate the sphere to its location:
            self.hand1_sphere.translate(hand1_point)
        self.vis.update_geometry(self.hand1_sphere)

        # Update hand2 sphere:
        self.hand2_sphere.translate(-np.array(self.hand2_sphere.get_center())) # translate the sphere back to the origin point
        if not np.any(np.isnan(hand2_point)):
            # If the value of hand2_point is valid, translate the sphere to its location:
            self.hand2_sphere.translate(hand2_point)
        self.vis.update_geometry(self.hand2_sphere)

        # Update the rendering:
        self.vis.poll_events()
        self.vis.update_renderer()





########################################################################################################################################################################
### Transformations
########################################################################################################################################################################

def depth_array_2_pcd_points(depth_array):
    """ Get the point-cloud points from a depth array.
    Args:
        depth_array: An array of the depth image, (height, width).
    Returns:
        points: An array of the point-cloud points, (height, width, 3).
    """

    # Generates a coordinate matrix in the pixel coordinate system:
    j_indices, i_indices = np.meshgrid(np.arange(width), np.arange(height))
    coord_PCS_h = np.stack([j_indices, i_indices, np.ones_like(j_indices)], axis=-1).reshape(-1, 3).T # shape: (3, height*width)

    # Convert pixel coordinates to normalized coordinates in the camera coordinate system:
    coord_CCS_norm = np.dot(intrinsic_matrix_inv, coord_PCS_h) # shape: (3, height*width)

    # Use depth information to expand to the camera coordinate system:
    z = depth_array.flatten()                                  # shape: (height*width)
    x = z * coord_CCS_norm[0, :]                               # shape: (height*width)
    y = z * coord_CCS_norm[1, :]                               # shape: (height*width)
    coord_CCS_h = np.stack([x, y, z, np.ones_like(z)], axis=0) # shape: (4, height*width)

    # Convert the camera coordinate system point to the world coordinate system:
    coord_WCS_h = np.dot(extrinsic_matrix_inv, coord_CCS_h) # shape: (4, height*width)

    # Reshape the result into the desired shape:
    points = coord_WCS_h[:-1, :].T.reshape(height, width, 3) # shape: (height, width, 3)

    # Set points corresponding to depth_array == 0 to (0, 0, 0):
    points[depth_array == 0] = [0, 0, 0]

    return points



def key_points_2_pcd_points(depth_array, points2D):
    """ Get the point-cloud points of the asked points from a depth array.
    Args:
        depth_array: An array of the depth image, (height, width).
        points2D: A array representing 2D pixel coordinates in the image, (points number, 2).
    Returns:
        points3D: A array representing 3D points in world coordinates, (points number, 3).
    """
    # Set points in points2D with value [np.nan, np.nan] to [0, 0]:
    points2D_temp = np.copy(points2D)
    mask_temp = np.all(np.isnan(points2D_temp), axis=1)
    points2D_temp[mask_temp] = [0, 0]

    # Generate the 2D indices for the provided points2D:
    j_indices = points2D_temp[:, 0].astype(int) # x-coordinates in PCS, shape: (points number, )
    i_indices = points2D_temp[:, 1].astype(int) # y-coordinates in PCS, shape: (points number, )

    # Get the depth values corresponding to these 2D points:
    z = depth_array[i_indices, j_indices] # z-coordinates in CCS, shape: (points number, )

    # Convert the pixel coordinates to normalized camera coordinates:
    coord_PCS_h = np.stack([j_indices, i_indices, np.ones_like(j_indices)], axis=0) # shape: (3, points number)
    coord_CCS_norm = np.dot(intrinsic_matrix_inv, coord_PCS_h)                      # shape: (3, points number)

    # Expand to camera coordinate system (CCS) by applying depth:
    x = z * coord_CCS_norm[0, :]  # x-coordinates in CCS, shape: (points number, )
    y = z * coord_CCS_norm[1, :]  # y-coordinates in CCS, shape: (points number, )
    coord_CCS_h = np.stack([x, y, z, np.ones_like(z)], axis=0)  # shape: (4, points number)

    # Convert to world coordinate system (WCS) using the extrinsic matrix:
    coord_WCS_h = np.dot(extrinsic_matrix_inv, coord_CCS_h)  # shape: (4, points number)

    # Reshape the result into (points number, 3), dropping the homogeneous component:
    points3D = coord_WCS_h[:-1, :].T  # shape: (points number, 3)

    # Set points where depth is zero to (np.nan, np.nan, np.nan)
    mask_zeros = np.all(points2D_temp == [0, 0], axis=1)
    points3D[mask_zeros] = [np.nan, np.nan, np.nan]

    return points3D



def pcd_points_2_image_points(points3D):
    """ Get the 2D pixel coordinates of the points from 3D points in world coordinates.
    Args:
        points3D: A array representing 3D points in world coordinates, (points number, 3).
    Returns:
        points2D: A array representing 2D pixel coordinates in the image, (points number, 2).
    """
    # Convert 3D world coordinates to homogeneous coordinates:
    points3D_h = np.hstack([points3D, np.ones((points3D.shape[0], 1))]) # shape: (points number, 4)

    # Apply the extrinsic matrix to convert to camera coordinates:
    coord_CCS_h = np.dot(extrinsic_matrix, points3D_h.T)  # shape: (4, points number)

    # Normalize the camera coordinates (divide by z to get normalized coordinates in camera space):
    x_CCS = coord_CCS_h[0, :] / coord_CCS_h[2, :]  # shape: (points number,)
    y_CCS = coord_CCS_h[1, :] / coord_CCS_h[2, :]  # shape: (points number,)

    # Stack the normalized camera coordinates into a homogeneous form:
    coord_CCS_norm = np.stack([x_CCS, y_CCS, np.ones_like(x_CCS)], axis=0)  # shape: (3, points number)

    # Apply the intrinsic matrix to convert to pixel coordinates:
    coord_PCS_h = np.dot(intrinsic_matrix, coord_CCS_norm)  # shape: (3, points number)

    # Stack the 2D coordinates into the final points2D array:
    x_PCS = coord_PCS_h[0, :]
    y_PCS = coord_PCS_h[1, :]
    points2D = np.stack([x_PCS, y_PCS], axis=1)                         # shape: (points number, 2)
    points2D = np.where(np.isnan(points2D), np.nan, np.round(points2D))

    return points2D





########################################################################################################################################################################
### Frame Spatial Processing
########################################################################################################################################################################

def get_background_csv(background_path):
    """ Read the depth and IR background frames from csv files, then calculate the average background.
    Args:
        background_path: The path of the folder which stores the depth and IR background frames csv files.
    Returns:
        depth_background: The average depth background, [array (height, width)].
        IR_background: The average IR background, [array (height, width)].
    """
    # Read the csv data:
    depth_data = pd.read_csv(background_path+"/depth_data.csv")
    IR_data = pd.read_csv(background_path+"/IR_data.csv")

    # Reshape the data to array with shape (frame_number, height, width):
    frame_number = int(np.shape(depth_data)[0]/height)  # frame amount of the whole sample
    depth_array = np.asarray(depth_data.iloc[:, 3:]).reshape(frame_number, height, width)
    IR_array = np.asarray(IR_data.iloc[:, 3:]).reshape(frame_number, height, width)

    # Calculate the average depth background:
    mask = depth_array != 0                             # Boolean mask for non-zero elements in depth_array, [array (frame_number, height, width)]
    non_zero_count = mask.sum(axis=0)                   # amount of non-zero frames for each pixel, [array (height, width)]
    sum_depth_array = depth_array.sum(axis=0)           # sum of the depth values for each pixel, [array (height, width)]
    depth_background = sum_depth_array / non_zero_count # average depth background, [array (height, width)]

    # Calculate the average IR background:
    IR_background = IR_array.sum(axis=0)/ frame_number  # average IR background, [array (height, width)]

    return depth_background, IR_background


class Frame_data:

    def __init__(self, depth_array, IR_array, timestamp=0, frame_id=0):
        """ Construct a new Frame_data object
        Args:
            self: This Frame_data object.
            depth_array: The depth data sampled from ToF camera, [array (height, width)].
            IR_array: The IR intensity data sampled from ToF camera, [array (height, width)].
            timestamp: The timestamp of this frame.
            frame_id: The frame ID of this frame.
        """
        # The attributes of inputs:
        self.depth_array = depth_array                                      # the depth data sampled from ToF camera, [array (height, width)]
        self.IR_array = IR_array                                            # the IR intensity data sampled from ToF camera, [array (height, width)]
        self.timestamp = timestamp                                          # the timestamp of this frame
        self.frame_id = frame_id                                            # the frame ID of this frame

        # The attributes of point-cloud processing result:
        self.human_coordinate_pcd = np.array([np.nan, np.nan, np.nan])      # the human location coordinates from the point-cloud processing, [array (3, )]
        self.hands_coordinate_pcd = np.full((2, 3), np.nan)                 # the coordinates of two hands from the point-cloud processing, [array (2, 3)]
        self.points_of_human = None                                         # the point-cloud points of the possible human points, [array (human points amount, 3)]
        self.mask_of_human = np.full(4800, False)                           # the mask showing the possible human pixels, [array (height*width, )]

        # The attributes of yolo skeleton extraction result:
        self.human_coordinate_skeleton = np.array([np.nan, np.nan, np.nan]) # the human location coordinates from the extracted skeleton, [array (3, )]
        self.hands_coordinate_skeleton = np.full((2, 3), np.nan)            # the coordinates of two hands from the extracted skeleton, [array (2, 3)]
        self.IR_img = None                                                  # the IR image for skeleton extracton with yolo, [array (height, width, 3)]
        self.skeleton2D = np.full((17, 2), np.nan)                          # the pixel coodinates of the skeleton key-points, [array (17, 2)]
        self.skeleton3D = np.full((17, 3), np.nan)                          # the world coodinates of the skeleton key-points, [array (17, 3)]

        # The attributes of temporal processing result:
        self.human_state = 'No Human Detected'                              # the action class of human
        self.human_position = np.array([np.nan, np.nan, np.nan])            # the estimated human position after temporal processing, [array (3, )]
        self.human_velocity = np.array([np.nan, np.nan, np.nan])            # the estimated human velocity after temporal processing, [array (3, )]
        self.hand1_position = np.array([np.nan, np.nan, np.nan])            # the estimated hand1 position after temporal processing, [array (3, )]
        self.hand1_velocity = np.array([np.nan, np.nan, np.nan])            # the estimated hand1 velocity after temporal processing, [array (3, )]
        self.hand2_position = np.array([np.nan, np.nan, np.nan])            # the estimated hand2 position after temporal processing, [array (3, )]
        self.hand2_velocity = np.array([np.nan, np.nan, np.nan])            # the estimated hand2 velocity after temporal processing, [array (3, )]


    def processing_point_cloud(self, background_depth, background_IR):
        """ Get the point-cloud points (height, width, 3) from the subtracted depth array and the the subtracted IR intensity array.
            Then, convert them from array form to Open3D point-cloud form.
            Then, use DBSCAN clustering method to do the point-cloud segmentation, and select the points which belong to human.
            Moreover, if there is a human detected, calculate the human location by averaging the shoulder area points' coordinates.
        Args:
            self: This Frame_data object.
        """
        # Compute the depth array and IR intensity array with background subtraction, to find the relevant pixels:
        depth_difference = np.abs(self.depth_array - background_depth)                             # depth difference array, (height, width)
        depth_array_s = np.where(depth_difference <= subtract_treshold_depth, 0, self.depth_array) # subtracted depth array, irrelevant pixel value as 0, (height, width)
        IR_difference = np.abs(self.IR_array - background_IR)                                      # IR difference array, (height, width)
        IR_array_s = np.where(IR_difference <= subtract_treshold_IR, 0, self.IR_array)             # subtracted IR array, irrelevant pixel value as 0, (height, width)

        # Fuse the information of two subtracted arrays to get the final depth array:
        depth_array_s = np.where(IR_array_s == 0, 0, depth_array_s) # fused depth array, irrelevant pixel value as 0, (height, width)

        # Transform the depth data to point coordinates:
        points_s = depth_array_2_pcd_points(depth_array_s).reshape(height*width, 3) # points array, irrelevant point value as (0, 0, 0), (height*width, 3)

        # Get the mask which indicates the relevant point is outside the robot table or not, select the points
        # and convert them to points of an Open3D point-cloud, then clustering with DBSCAN with a big eps value:
        mask = (points_s[:, 0] > table_width)                                                              # Boolean array with shape (height*width, )
        points = points_s[mask]                                                                            # only the relevant points outside the robot table will be considered
        pcd = o3d.geometry.PointCloud()                                                                    # convert the points to points of an Open3D point-cloud
        pcd.points = o3d.utility.Vector3dVector(points)
        labels = np.array(pcd.cluster_dbscan(eps=200, min_points=10)) if points.size > 0 else np.array([]) # apply DBSCAN, get the labels (noise point as -1)
        cluster_num = labels.max() + 1 if labels.size > 0 else 0                                           # the amount of clusters
        #print('Cluster amount by big eps: '+ str(cluster_num))

        # If the the value of cluster_num_human is at list 1, it means there is possibly a human:
        if cluster_num > 0:

            # Estimate the human location (middle point of the shoulders) based on the point-cloud:
            points_temp = points[labels >= 0]                                                                                     # eliminate the noise point (label -1)
            shoulder_points = points_temp[(points_temp[:, 2] >= 1400-table_height) & (points_temp[:, 2] <= 1600-table_height)]    # select the points in shoulder height
            human_location = np.mean(shoulder_points, axis=0) if shoulder_points.size > 0 else np.array([np.nan, np.nan, np.nan]) # estimate the human location, array with shape (3,)
            self.human_coordinate_pcd = human_location                                                                            # update the values of self.human_coordinate_pcd

            # If the human is not far away enough (there is possibility that human reaching hands over the tabel edge):
            if self.human_coordinate_pcd[0] < 800+table_width:

                # Get the mask which indicates the relevant point, select the points
                # and convert them to points of an Open3D point-cloud, then clustering with DBSCAN with a small eps value:
                mask = (depth_array_s != 0).reshape(height*width)                                                 # Boolean array with shape (height*width, )
                points = points_s[mask]                                                                           # only the relevant points will be considered
                pcd = o3d.geometry.PointCloud()
                pcd.points = o3d.utility.Vector3dVector(points)                                                   # convert the points to points of an Open3D point-cloud
                labels = np.array(pcd.cluster_dbscan(eps=75, min_points=10)) if points.size > 0 else np.array([]) # apply DBSCAN, get the labels (noise point as -1)
                cluster_num = labels.max() + 1 if labels.size > 0 else 0                                          # the amount of clusters
                #print('Cluster amount by small eps: '+ str(cluster_num))

                # Calculate the clusters' location, then find the clusters which are not belong to human and update label:
                for i in range(cluster_num):
                    indices_temp = np.where(labels == i)[0]               # get the index of the point of the current label
                    part_location = np.mean(points[indices_temp], axis=0) # calculate the average coordinates of the part
                    if part_location[0] < 400:                            # if the x coordinate of a part is too low, this part is not part of human, update the labels
                        labels[labels == i] = -1

        # Update the value of self.points_of_human, only keep the human-relevant points:
        self.points_of_human = points[labels != -1]

        # Merge the result of mask and labels to get the mask showing which pixel is possibly representing human:
        if labels.size != 0:
            true_indices = np.nonzero(mask)[0]             # find the indices of self.mask with value True
            elements_to_change = (labels == -1)            # find the elements in self.labels with value -1
            mask[true_indices[elements_to_change]] = False # change the asked values in mask of human from True to False
            self.mask_of_human = mask                      # update the result


    def processing_point_cloud_hands(self):
        """ process the point-cloud based on the points of self.points_of_human, use DBSCAN to compute the coordinates of two hands.
        Args:
            self: This Frame_data object.
        """
        # Select the human points which are above the table:
        points = self.points_of_human
        points = points[(points[:, 0] < table_width) & (points[:, 1] > -table_length / 2) & (points[:, 1] < table_length / 2)]

        # Filter out the points which are possibly belong to arms:
        shoulder_point = self.human_coordinate_pcd
        points = points[~((points[:, 0] >= shoulder_point[0] - 150) & (points[:, 1] >= shoulder_point[1] - 150) & (points[:, 1] <= shoulder_point[1] + 150))]
        arm_points = points[~((points[:, 0] >= shoulder_point[0] - 200) & (points[:, 1] >= shoulder_point[1] - 200) & (points[:, 1] <= shoulder_point[1] + 200) & (points[:, 2] >= shoulder_point[2]))]

        # Convert them to points of an Open3D point-cloud, then clustering with DBSCAN with a small eps value:
        arm_pcd = o3d.geometry.PointCloud()
        arm_pcd.points = o3d.utility.Vector3dVector(arm_points)
        arm_labels = np.array(arm_pcd.cluster_dbscan(eps=100, min_points=10)) if arm_points.size > 0 else np.array([])
        cluster_num = arm_labels.max() + 1 if arm_labels.size > 0 else 0 # the amount of clusters
        #print('Cluster of arm points: '+ str(cluster_num))

        # If there is one cluster:
        if cluster_num == 1:

            # Calculate the average coordinates of the first 10 points with the smallest x coordinates:
            cluster_points = arm_points[arm_labels == 0]                        # filter out the points of the current cluster
            points_temp = cluster_points[np.argsort(cluster_points[:, 0])][:10] # sort the points by their x-coordinate, take out the first 10 points with the smallest x coordinates
            points_mean = np.mean(points_temp, axis=0)                          # calculate the average coordinates of these points
            if points_mean[0] > 100:                                            # if DBSCAN not mistakenly clusters robot and arm into one category
                self.hands_coordinate_pcd[0] = points_mean

        # If there are two clusters:
        if cluster_num == 2:

            # Calculate the average coordinates of the first 10 points with the smallest x coordinates for both clusters:
            hands_coordinate = np.full((2, 3), np.nan)
            for i in range(2):
                cluster_points = arm_points[arm_labels == i]                        # filter out the points of the current cluster
                points_temp = cluster_points[np.argsort(cluster_points[:, 0])][:10] # sort the points by their x-coordinate, take out the first 10 points with the smallest x coordinates
                points_mean = np.mean(points_temp, axis=0)                          # calculate the average coordinates of these points
                if points_mean[0] > 100:                                            # if DBSCAN not mistakenly clusters robot and arm into one category
                    hands_coordinate[i] = points_mean

            # If the two points might belong to same arm, keep the point with smallest x coordinates:
            if np.sqrt(np.sum((hands_coordinate[0][1:] - hands_coordinate[1][1:])**2)) < 150:
                if hands_coordinate[0][0] < hands_coordinate[1][0]:
                    hands_coordinate[1] = np.array([np.nan, np.nan, np.nan])
                else:
                    hands_coordinate[0] = np.array([np.nan, np.nan, np.nan])
            self.hands_coordinate_pcd = hands_coordinate


    def skeleton_extraction(self):
        """ Draw a IR intensity image based on the IR_array value, and feed this image to yolo v8 pose model to extract human skeleton.
            Then, use mask_of_human to verify each point of the skeleton, and convert these points coordinates from PCS to WCS.
            Moreover, if the points of the shoulders are successfully extracted, calculate the human location by averaging the shoulder points' coordinates.
        Args:
            self: This Frame_data object.
        """
        # Draw a IR intensity image based on the IR_array value:
        IR_img = draw_IR_img_for_yolo(self.IR_array) # shape: (height, width, 3)
        self.IR_img = IR_img

        # Use yolo v8 pose model to extract human skeleton:
        result = yolo_pose(IR_img, verbose=False)

        # If the result of yolo shows that there is a human and the confidence is higher than 50%, then process the extracted skeleton key-points:
        if len(result[0].boxes)==1 and result[0].boxes.conf[0]>=0.75:

            # Get the skeleton pixel coodinates from yolo result:
            skeleton = result[0].keypoints.xy[0].cpu().numpy()
            skeleton = np.rint(skeleton/10).astype(int)

            print(skeleton)
            # Limit x coordinates to a max of 59 and y coordinates to a max of 79:
            skeleton[:, 0] = np.clip(skeleton[:, 0], 0, 59)  # x column
            skeleton[:, 1] = np.clip(skeleton[:, 1], 0, 79)  # y column

            # Use mask_of_human to verify each point of the skeleton:
            x_coords = skeleton[:, 0]                                                   # x-coordinates in PCS, shape: (17, )
            y_coords = skeleton[:, 1]                                                   # y-coordinates in PCS, shape: (17, )
            mask = self.mask_of_human.reshape(height, width)                            # reshape the mask_of_human to (height, width)
            valid_mask = mask[y_coords, x_coords]                                       # create a Boolean mask to determine which points are valid
            skeleton_select = np.where(valid_mask[:, None], skeleton, [np.nan, np.nan]) # select the skeleton key-points with the boolean mask
            self.skeleton2D = skeleton_select

            # Compute the world coodinates of the skeleton key-points:
            skeleton3D = key_points_2_pcd_points(self.depth_array, skeleton_select) # shape: (17, 3)
            self.skeleton3D = skeleton3D
            # skeleton3D = key_points_2_pcd_points(self.depth_array, skeleton) # shape: (17, 3)
            # self.skeleton3D = skeleton3D

            # Calculate the human location coordinates from the extracted skeleton:
            point1 = skeleton3D[5]                                                                                            # point of the left shoulder, shape: (3, )
            point2 = skeleton3D[6]                                                                                            # point of the right shoulder, shape: (3, )
            if not np.array_equal(point1, [np.nan, np.nan, np.nan]) and not np.array_equal(point2, [np.nan, np.nan, np.nan]): # if both points are valid
                average_point = (point1 + point2) / 2                                                                         # point of the shoulder middle, shape: (3, )
                self.human_coordinate_skeleton = average_point

            # Update the hands location coordinates from the extracted skeleton:
            self.hands_coordinate_skeleton[0:] = skeleton3D[9]
            self.hands_coordinate_skeleton[1:] = skeleton3D[10]


    def update_state(self):

        # Initilaize the state value as 0 (no human detected):
        state = 'No Human Detected'

        # If the value of self.human_position is not empty, update the state as 1 (stand still):
        if not np.isnan(self.human_position[0]):
            state = 'Stand Still'

            # If the value of self.human_velocity is big enough, update the state as 2 (walking):
            if not np.isnan(self.human_velocity[0]) and np.sqrt(self.human_velocity[0]**2 + self.human_velocity[1]**2) > 250:
                state = 'Walking'

                # Calculate the angle between velocity direction and robot direction:
                AB = np.array([0, 0]) - self.human_position[:2]           # robot direction
                CB = self.human_velocity[:2]                              # velocity direction
                cos_theta = np.dot(AB, CB) / (np.linalg.norm(AB) * np.linalg.norm(CB))
                theta_radians = np.arccos(cos_theta)
                theta_degrees = np.degrees(theta_radians)

                # If the angle is lower than 85 degrees, update the state as 3 (walking towards):
                if  theta_degrees < 85:
                    state = 'Walking Toward Robot'

                # If the angle is higher than 95 degrees, update the state as 4 (walking away):
                if  theta_degrees > 95:
                    state = 'Walking Away From Robot'

            # If the value of self.human_velocity is not big enough, and the human is in collaboration area, update the state as 5 (collaboration):
            elif (self.human_position[0] < table_width+200) and (self.human_position[1] > -table_length/2) and (self.human_position[1] < table_length/2):
                state = 'Collaboration'

            # No matter what values do self.human_velocity and self.human_position have, if there are hands on the table, update the state as 5:
            if ((not np.isnan(self.hand1_position[0])) and (self.hand1_position[0] < table_width)
                and (self.hand1_position[1] > -table_length/2) and (self.hand1_position[1] < table_length/2)):
                state = 'Collaboration'
            if ((not np.isnan(self.hand2_position[0])) and (self.hand2_position[0] < table_width)
                and (self.hand2_position[1] > -table_length/2) and (self.hand2_position[1] < table_length/2)):
                state = 'Collaboration'

        # Update the value of human_state
        self.human_state = state


    def draw_IR_result(self):
        """ Draw the IR image with human location point and skeleton.
        Args:
            self: This Frame_data object.
        """
        # Draw the IR image:
        IR_img = draw_IR_image(self.IR_array)

        # Draw the human point:
        human_point3D = np.copy(self.human_position)
        if not np.any(np.isnan(human_point3D)):
            human_point2D = pcd_points_2_image_points(human_point3D.reshape((1, 3)))[0]*10
            center_coordinates = (int(human_point2D[0]), int(human_point2D[1]))
            if human_point3D[0] > 3000:
                human_point_color = (0, 255, 0)    # green
            elif 2000 < human_point3D[0] <= 3000:
                human_point_color = (0, 255, 255)  # yellow
            elif 1000 < human_point3D[0] <= 2000:
                human_point_color = (0, 125, 255)  # orange
            else:
                human_point_color = (0, 0, 255)    # red
            cv2.circle(IR_img, center=center_coordinates, radius=5, color=human_point_color, thickness=-1)

        # Draw the hand1 point:
        hand1_point3D = np.copy(self.hand1_position)
        if not np.any(np.isnan(hand1_point3D)):
            hand1_point2D = pcd_points_2_image_points(hand1_point3D.reshape((1, 3)))[0]*10
            center_coordinates = (int(hand1_point2D[0]), int(hand1_point2D[1]))
            cv2.circle(IR_img, center=center_coordinates, radius=5, color=(255, 0, 0), thickness=-1) # blue

        # Draw the hand2 point:
        hand2_point3D = np.copy(self.hand2_position)
        if not np.any(np.isnan(hand2_point3D)):
            hand2_point2D = pcd_points_2_image_points(hand2_point3D.reshape((1, 3)))[0]*10
            center_coordinates = (int(hand2_point2D[0]), int(hand2_point2D[1]))
            cv2.circle(IR_img, center=center_coordinates, radius=5, color=(255, 0, 255), thickness=-1) # purple

        # Create a new 1000x800 blank image with white color:
        new_image = np.ones((800, 1000, 3), dtype=np.uint8) * 255

        # Copy the original image to the left of the new image:
        new_image[:, :600] = IR_img

        # Show the information in text:
        cv2.putText(new_image, 'The state of human: ', (610, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        cv2.putText(new_image, str(self.human_state), (650, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        cv2.putText(new_image, 'Human position and velocity: ', (610, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        cv2.putText(new_image, 'p: ('+str(round(self.human_position[0],2))+', '+str(round(self.human_position[1],2))+')', (650, 250), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        cv2.putText(new_image, 'v: ('+str(round(self.human_velocity[0],2))+', '+str(round(self.human_velocity[1],2))+')', (650, 300), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        cv2.putText(new_image, 'Hand 1 position and velocity: ', (610, 400), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        cv2.putText(new_image, 'p: ('+str(round(self.hand1_position[0],2))+', '+str(round(self.hand1_position[1],2))+', '+str(round(self.hand1_position[2],2))+')', (650, 450), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        cv2.putText(new_image, 'v: ('+str(round(self.hand1_velocity[0],2))+', '+str(round(self.hand1_velocity[1],2))+', '+str(round(self.hand1_position[2],2))+')', (650, 500), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        cv2.putText(new_image, 'Hand 2 position and velocity: ', (610, 600), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        cv2.putText(new_image, 'p: ('+str(round(self.hand2_position[0],2))+', '+str(round(self.hand2_position[1],2))+', '+str(round(self.hand2_position[2],2))+')', (650, 650), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        cv2.putText(new_image, 'v: ('+str(round(self.hand2_velocity[0],2))+', '+str(round(self.hand2_velocity[1],2))+', '+str(round(self.hand2_position[2],2))+')', (650, 700), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        self.IR_img = new_image


    def draw_IR_result_all(self):
        """ Draw the IR image with human location point and skeleton.
        Args:
            self: This Frame_data object.
        """
        IR_img = draw_IR_image(self.IR_array)

        # Draw the human point:
        human_point3D = np.copy(self.human_position)
        if not np.any(np.isnan(human_point3D)):
            human_point2D = pcd_points_2_image_points(human_point3D.reshape((1, 3)))[0]*10
            center_coordinates = (int(human_point2D[0]), int(human_point2D[1]))
            if human_point3D[0] > 3000:
                human_point_color = (0, 255, 0)    # green
            elif 2000 < human_point3D[0] <= 3000:
                human_point_color = (0, 255, 255)  # yellow
            elif 1000 < human_point3D[0] <= 2000:
                human_point_color = (0, 125, 255)  # orange
            else:
                human_point_color = (0, 0, 255)    # red
            cv2.circle(IR_img, center=center_coordinates, radius=5, color=human_point_color, thickness=-1)

        # Draw the hand points:
        hand1_point3D = np.copy(self.hand1_position)
        if not np.any(np.isnan(hand1_point3D)):
            hand1_point2D = pcd_points_2_image_points(hand1_point3D.reshape((1, 3)))[0]*10
            center_coordinates = (int(hand1_point2D[0]), int(hand1_point2D[1]))
            cv2.circle(IR_img, center=center_coordinates, radius=5, color=(255, 0, 0), thickness=-1) # blue

        hand2_point3D = np.copy(self.hand2_position)
        if not np.any(np.isnan(hand2_point3D)):
            hand2_point2D = pcd_points_2_image_points(hand2_point3D.reshape((1, 3)))[0]*10
            center_coordinates = (int(hand2_point2D[0]), int(hand2_point2D[1]))
            cv2.circle(IR_img, center=center_coordinates, radius=5, color=(255, 0, 255), thickness=-1) # purple

        # # Draw the skeleton key-points:
        # skeleton2D = np.copy(self.skeleton2D)*10
        # for point in skeleton2D:
        #     if not np.isnan(point[0]) and not np.isnan(point[1]):
        #         center = (int(point[0]), int(point[1]))
        #         cv2.circle(self.IR_img, center, radius=4, color=(255, 126, 0), thickness=-1)

        # # Define pairs of connected skeleton points:
        # connections = [(0, 1), (0, 2), (1, 2), (1, 3), (2, 4), # Connections between the nose, eyes, and ears
        #             (3, 5), (4, 6),                         # Connections between the ears and shoulders
        #             (5, 6), (5, 11), (6, 12), (11, 12),     # Connections between the shoulders and hips
        #             (5, 7), (6, 8), (7, 9), (8, 10),        # Connections between the upper limbs
        #             (11, 13), (12, 14), (13, 15), (14, 16), # Connections between the lower limbs
        #             ]

        # # Draw the skeleton connection lines:
        # for connection in connections:
        #     point1 = skeleton2D[connection[0]]
        #     point2 = skeleton2D[connection[1]]
        #     if not (np.isnan(point1).any() or np.isnan(point2).any()):
        #         pt1 = (int(point1[0]), int(point1[1]))
        #         pt2 = (int(point2[0]), int(point2[1]))
        #         cv2.line(self.IR_img, pt1, pt2, color=(255, 126, 0), thickness=2)


        # Create a new 1000x800 blank image with white color:
        new_image = np.ones((800, 1000, 3), dtype=np.uint8) * 255

        # Copy the original image to the left of the new image:
        new_image[:, :600] = IR_img

        # Show the information in text:
        cv2.putText(new_image, 'The state of human: ', (610, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        cv2.putText(new_image, str(self.human_state), (650, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        cv2.putText(new_image, 'Human position and velocity: ', (610, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        cv2.putText(new_image, 'p: ('+str(round(self.human_position[0],2))+', '+str(round(self.human_position[1],2))+')', (650, 250), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        cv2.putText(new_image, 'v: ('+str(round(self.human_velocity[0],2))+', '+str(round(self.human_velocity[1],2))+')', (650, 300), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        cv2.putText(new_image, 'Hand 1 position and velocity: ', (610, 400), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        cv2.putText(new_image, 'p: ('+str(round(self.hand1_position[0],2))+', '+str(round(self.hand1_position[1],2))+', '+str(round(self.hand1_position[2],2))+')', (650, 450), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        cv2.putText(new_image, 'v: ('+str(round(self.hand1_velocity[0],2))+', '+str(round(self.hand1_velocity[1],2))+', '+str(round(self.hand1_position[2],2))+')', (650, 500), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        cv2.putText(new_image, 'Hand 2 position and velocity: ', (610, 600), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        cv2.putText(new_image, 'p: ('+str(round(self.hand2_position[0],2))+', '+str(round(self.hand2_position[1],2))+', '+str(round(self.hand2_position[2],2))+')', (650, 650), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        cv2.putText(new_image, 'v: ('+str(round(self.hand2_velocity[0],2))+', '+str(round(self.hand2_velocity[1],2))+', '+str(round(self.hand2_position[2],2))+')', (650, 700), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        self.IR_img = new_image





########################################################################################################################################################################
### Temporal Processing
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
        self.Q = np.eye(6, dtype=float) * 0.01 * 10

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



def hand_assign(observation, data_deque1, kalman_filter1, data_deque2, kalman_filter2, time_deque, type='Kalman'):
    if type == 'Kalman':
        kalman_filter1_temp = copy.copy(kalman_filter1)
        kalman_filter2_temp = copy.copy(kalman_filter2)

        if kalman_filter1_temp.started == True:
            dt = time_deque[-1] - time_deque[-2]
            kalman_filter1_temp.predict(dt)
            predict1 = kalman_filter1_temp.x[:3]
        else:
            predict1 = np.array([np.nan,np.nan,np.nan])

        if kalman_filter2_temp.started == True:
            dt = time_deque[-1] - time_deque[-2]
            kalman_filter2_temp.predict(dt)
            predict2 = kalman_filter2_temp.x[:3]
        else:
            predict2 = np.array([np.nan,np.nan,np.nan])

    elif type == 'nearst':
        predict1 = data_deque1[-1]
        predict2 = data_deque2[-1]

    observed1 = observation[0]
    observed2 = observation[1]

    if not np.isnan(predict1).all() and not np.isnan(observed1).all():
        d11 = np.linalg.norm(predict1 - observed1)
    else:
        d11 = np.inf

    if not np.isnan(predict1).all() and not np.isnan(observed2).all():
        d12 = np.linalg.norm(predict1 - observed2)
    else:
        d12 = np.inf

    if not np.isnan(predict2).all() and not np.isnan(observed1).all():
        d21 = np.linalg.norm(predict2 - observed1)
    else:
        d21 = np.inf

    if not np.isnan(predict2).all() and not np.isnan(observed2).all():
        d22 = np.linalg.norm(predict2 - observed2)
    else:
        d22 = np.inf

    assignment_1 = d11 + d22
    assignment_2 = d12 + d21

    if assignment_1 > assignment_2:
        observation[[0, 1]] = observation[[1, 0]]

    return observation



class Data_series:

    def __init__(self, series_length=5):
        """ Construct a new Data_series object.
        Args:
            self: This Data_series object.
            series_length: The length of the series.
        """
        # The attributes:
        self.timestamps = deque(maxlen=series_length) # the timestamp series for computing, [deque of float]
        self.h_p = deque(maxlen=series_length)        # the series of human point's coordinates, [deque of array (3, )]
        self.h1_p = deque(maxlen=series_length)       # the series of hand point 1's coodinates, [deque of array (3, )]
        self.h2_p = deque(maxlen=series_length)       # the series of hand point 2's coodinates, [deque of array (3, )]
        self.h_kf = KalmanFilter3D()              # the Kalman filter for human point
        self.h1_kf = KalmanFilter3D()             # the Kalman filter for hand point 1
        self.h2_kf = KalmanFilter3D()             # the Kalman filter for hand point 2


    def update(self, frame_data, human_mode = "PCD", hands_mode = "PCD"):
        """ Update the estimated key point position and velocity using Kalman filtering.
        Args:
            self: This Data_series object.
            frame_data: A Frame_data object.
            human_mode: The mode flag for human points updating based on different human points input source.
                        "pcd": Use the series of human locations from the point-cloud processing.
                        "skeleton": Use the series of human locations from the extracted skeleton.
                        "combination": Use the series of human locations from the combination of two methods.
            hands_mode: The mode flag for hand points updating based on different hand points input source.
                        "pcd": Use the series of hand locations from the point-cloud processing.
                        "skeleton": Use the series of hand locations from the extracted skeleton.
        Return:
            h_vnp: estimated human point position and velocity.
            h1_vnp: estimated hand point 1 position and velocity.
            h2_vnp: estimated hand point 2 position and velocity.
        """
        # Get the timestamps:
        self.timestamps.append(frame_data.timestamp)

        # Get the human points based on the asked mode:
        if human_mode == "pcd":
            self.h_p.append(frame_data.human_coordinate_pcd)
        elif human_mode == "skeleton":
            self.h_p.append(frame_data.human_coordinate_skeleton)
        elif human_mode == "combination":
            if not np.isnan(frame_data.human_coordinate_skeleton).all():
                self.h_p.append(frame_data.human_coordinate_skeleton)
            else:
                self.h_p.append(frame_data.human_coordinate_pcd)

        # Get the hand points based on the asked mode:
        if hands_mode == "pcd":
            # h1_p.append(frame_data.hands_coordinate_pcd[0])
            # h2_p.append(frame_data.hands_coordinate_pcd[1])
            if len(self.timestamps) > 1:
                observation = hand_assign(frame_data.hands_coordinate_pcd, self.h1_p, self.h1_kf, self.h2_p, self.h2_kf, self.timestamps, type='Kalman')
                self.h1_p.append(observation[0])
                self.h2_p.append(observation[1])
            else:
                self.h1_p.append(frame_data.hands_coordinate_pcd[1])
                self.h2_p.append(frame_data.hands_coordinate_pcd[0])
        elif hands_mode == "skeleton":
            self.h1_p.append(frame_data.hands_coordinate_skeleton[0])
            self.h2_p.append(frame_data.hands_coordinate_skeleton[1])

        # Apply Kalman filtering:
        h_vnp = apply_kalman(self.h_p, self.timestamps, self.h_kf)
        h1_vnp = apply_kalman(self.h1_p, self.timestamps, self.h1_kf)
        h2_vnp = apply_kalman(self.h2_p, self.timestamps, self.h2_kf)

        return h_vnp, h1_vnp, h2_vnp





########################################################################################################################################################################
### Main Application
########################################################################################################################################################################


def sample_data(data_path):
    """ Sample the depth data and IR data from the ToF camera.
    Args:
        data_name: a string, self-defined name for a sequence of depth data and IR data.
    """
    # Define the file paths to store the results:
    depth_images_path = data_path + "/depth_images"   # File path of depth images folder
    depth_video_path = data_path + '/depth_video.avi' # File path of depth video
    depth_csv_path = data_path + "/depth_data.csv"    # File path of depth data csv file
    os.makedirs(depth_images_path, exist_ok=True)
    IR_images_path = data_path + "/IR_images"         # File path of IR images folder
    IR_video_path = data_path + '/IR_video.avi'       # File path of IR video
    IR_csv_path = data_path + "/IR_data.csv"          # File path of IR data csv file
    os.makedirs(IR_images_path, exist_ok=True)

    # Define the video codec and create VideoWriter objects:
    fourcc = cv2.VideoWriter_fourcc(*'XVID')                                           # Specify the video codec with a Four Character Code
    out_depth = cv2.VideoWriter(depth_video_path, fourcc, 30.0, (width*10, height*10)) # Create a video writing object for writing depth frames to a video file.
    out_IR = cv2.VideoWriter(IR_video_path, fourcc, 30.0, (width*10, height*10))       # Create a video writing object for writing IR frames to a video file.

    # Initialize the empty DataFrame to store depth and IR data in 2 csv files:
    depth_data_df = pd.DataFrame()
    IR_data_df = pd.DataFrame()

    # Initialize int for frame counting:
    frame_count = 0

    # Create two windows to show the depth view and IR view:
    cv2.namedWindow("Depth View", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Depth View", width*10, height*10)
    cv2.namedWindow("IR Intensity View", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("IR Intensity View", width*10, height*10)

    # Initialize OpenNI:
    if platform.system() == "Windows":
        openni2.initialize("C:/Program Files/OpenNI2/Redist")  # Specify path for Redist
    else:
        openni2.initialize()                                   # Can also accept the path of the OpenNI redistribution

    # Connect and open the ToF device:
    dev = openni2.Device.open_any()

    # Create the depth stream and IR stream, then start them:
    depth_stream = dev.create_depth_stream()
    IR_stream = dev.create_stream(openni2.SENSOR_IR)
    depth_stream.start()
    IR_stream.start()

    try:

        # Read depth and IR information in loop, if the window is not closed and there is no keyboard input:
        while cv2.waitKey(1) == -1 and cv2.getWindowProperty("Depth View", cv2.WND_PROP_FULLSCREEN) != -1 and cv2.getWindowProperty("IR Intensity View", cv2.WND_PROP_FULLSCREEN) != -1:

            # Get the timestamp right now:
            timestamp = time.time()

            # Get the depth and IR frame data:
            depth_frame = depth_stream.read_frame()
            IR_frame = IR_stream.read_frame()
            depth_data = depth_frame.get_buffer_as_uint16()
            IR_data = IR_frame.get_buffer_as_uint16()

            if height < width:
                depth_array = np.asarray(depth_data).reshape((height, width))
                IR_array = np.asarray(IR_data).reshape((height, width))
            else:
                depth_array = np.asarray(depth_data).reshape((width, height))
                IR_array = np.asarray(IR_data).reshape((width, height))
                depth_array = np.rot90(depth_array, 1)
                IR_array = np.rot90(IR_array, 1)

            # Update the current depth array data, including frame count, timestamp and depth frame data:
            depth_array_df = pd.DataFrame(depth_array)
            depth_array_df.insert(0, 'Frame', frame_count)
            depth_array_df.insert(1, 'Timestamp', timestamp)
            depth_array_df.insert(2, 'Y', range(0,height))

            # Update the current IR intensity array data, including frame count, timestamp and IR frame data:
            IR_array_df = pd.DataFrame(IR_array)
            IR_array_df.insert(0, 'Frame', frame_count)
            IR_array_df.insert(1, 'Timestamp', timestamp)
            IR_array_df.insert(2, 'Y', range(0,height))

            # Append current frame data to the main DataFrame:
            depth_data_df = pd.concat([depth_data_df, depth_array_df])
            IR_data_df = pd.concat([IR_data_df, IR_array_df])

            depth_img = draw_depth_image(depth_array)
            IR_img = draw_IR_image(IR_array)

            cv2.imshow("Depth View", depth_img)
            cv2.imshow("IR Intensity View", IR_img)

            # Save the images:
            depth_image_filename = os.path.join(depth_images_path, f"frame_{frame_count:04d}.png")
            cv2.imwrite(depth_image_filename, depth_img)
            IR_image_filename = os.path.join(IR_images_path, f"frame_{frame_count:04d}.png")
            cv2.imwrite(IR_image_filename, IR_img)

            # Write the frame to the video file:
            out_depth.write(depth_img)
            out_IR.write(IR_img)

            # Update the frame count:
            frame_count += 1

    except Exception as e:
        print(f"An error occurred: {e}")

    finally:
        # Save the depth data DataFrame to a CSV file:
        print("Saving DataFrame to CSV files...")
        depth_data_df.to_csv(depth_csv_path, index=False)
        IR_data_df.to_csv(IR_csv_path, index=False)

    # Release everything if job is finished:
    cv2.destroyAllWindows()
    out_depth.release()
    out_IR.release()
    depth_stream.stop()
    IR_stream.stop()
    openni2.unload()



def har_offline(data_name, output_name, begin_index, end_index):
    """ Apply HAR programm on sampled data.
    Args:
        data_name: a string, the folder name of sampled data.
        output_name: a string, the file name of output csv file.
        begin_index: begin frame index.
        end_index: end frame index.
    """
    # Initialize an empty DataFrame to store the estimation result:
    columns = ['frame_id',
               'timestamp',
               'action_class',
               'computing_time_spatial',
               'computing_time_temporal',
               'human_pos_x', 'human_pos_y', 'human_pos_z',
               'human_vel_x', 'human_vel_y', 'human_vel_z',
               'hand1_pos_x', 'hand1_pos_y', 'hand1_pos_z',
               'hand1_vel_x', 'hand1_vel_y', 'hand1_vel_z',
               'hand2_pos_x', 'hand2_pos_y', 'hand2_pos_z',
               'hand2_vel_x', 'hand2_vel_y', 'hand2_vel_z']
    df = pd.DataFrame(columns=columns)

    # Read the depth and IR data from csv:
    depth_data_all = pd.read_csv(data_name+"/depth_data.csv")
    IR_data_all = pd.read_csv(data_name+"/IR_data.csv")

    # Initialize the visualizers:
    cv2.namedWindow("IR View", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("IR View", 1000, 800)
    visualizer = Point_Cloud_Visualizer()

    # Initialize a Data_series object:
    data_series = Data_series(series_length)

    for frame_index in range(begin_index, end_index+1):
        print(f"Processing frame_{frame_index:04d}")

        # Get the depth and IR frame data, and timestamp:
        depth_array = np.asarray(depth_data_all.iloc[height*frame_index:height*frame_index+height, 3:]) # (height, width)
        IR_array = np.asarray(IR_data_all.iloc[height*frame_index:height*frame_index+height, 3:])       # (height, width)
        timestamp = np.asarray(IR_data_all.iloc[height*frame_index, 1])

        # Initialize a Frame_data object:
        frame_data = Frame_data(depth_array, IR_array, timestamp=timestamp, frame_id=frame_index)

        # Apply frame spatial processing:
        begin = time.time()
        frame_data.processing_point_cloud(background_depth=background_depth, background_IR=background_IR)
        frame_data.processing_point_cloud_hands()
        frame_data.skeleton_extraction()
        end = time.time()
        time_spatial = end - begin

        # Apply temporal processing:
        begin = time.time()
        human_vnp, hand1_vnp, hand2_vnp= data_series.update(frame_data, human_mode = human_mode, hands_mode = hands_mode)
        end = time.time()
        time_temporal = end - begin

        # Update the estimated human point and hand points, and the corresponding velocities:
        frame_data.human_position = human_vnp[0:3]
        frame_data.human_velocity = human_vnp[3:6]
        frame_data.hand1_position = hand1_vnp[0:3]
        frame_data.hand1_velocity = hand1_vnp[3:6]
        frame_data.hand2_position = hand2_vnp[0:3]
        frame_data.hand2_velocity = hand2_vnp[3:6]

        # Update the human state:
        frame_data.update_state()

        # Draw the IR image with human state, positions, and velocities:
        frame_data.draw_IR_result()

        # Visualize the result in IR image and point-cloud:

        cv2.imshow("IR View", frame_data.IR_img)
        visualizer.show(frame_data.points_of_human,frame_data.human_position,frame_data.hand1_position,frame_data.hand2_position)

        # Update the result:
        row_data = np.concatenate([frame_data.human_position, frame_data.human_velocity, frame_data.hand1_position, frame_data.hand1_velocity, frame_data.hand2_position, frame_data.hand2_velocity])
        row_data = np.append(time_temporal, row_data)
        row_data = np.append(time_spatial, row_data)
        row_data = np.append(frame_data.human_state, row_data)
        row_data = np.append(frame_data.timestamp, row_data)
        row_data = np.append(frame_data.frame_id, row_data)
        df.loc[frame_index-begin_index] = row_data

    # Store the result to a csv file:
    df.to_csv(data_name+"/"+output_name+".csv", index=False)

    # Release everything if job is finished:
    cv2.destroyAllWindows()
    visualizer.vis.destroy_window()



def har_online():
    """ Apply HAR programm online.
    """
    # Initialize a int for frame counting:
    frame_count = 0

    # Initialize the visualizers:
    cv2.namedWindow("IR View", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("IR View", 1000, 800)
    visualizer = Point_Cloud_Visualizer()

    # Initialize a Data_series object:
    data_series = Data_series(series_length)

    # Initialize OpenNI:
    if platform.system() == "Windows":
        openni2.initialize("C:/Program Files/OpenNI2/Redist")  # Specify path for Redist
    else:
        openni2.initialize()                                   # Can also accept the path of the OpenNI redistribution

    # Connect and open the ToF device:
    dev = openni2.Device.open_any()

    # Create the depth stream and IR stream, then start them:
    depth_stream = dev.create_depth_stream()
    IR_stream = dev.create_stream(openni2.SENSOR_IR)
    depth_stream.start()
    IR_stream.start()

    try:

        # Read depth and IR information in loop, if the window is not closed and there is no keyboard input:
        while cv2.waitKey(1) == -1 and cv2.getWindowProperty("IR View", cv2.WND_PROP_FULLSCREEN) != -1:

            # Get the timestamp right now:
            timestamp = time.time()

            # Get the depth and IR frame data:
            depth_frame = depth_stream.read_frame()
            IR_frame = IR_stream.read_frame()
            depth_data = depth_frame.get_buffer_as_uint16()
            IR_data = IR_frame.get_buffer_as_uint16()
            if height < width:
                depth_array = np.asarray(depth_data).reshape((height, width))
                IR_array = np.asarray(IR_data).reshape((height, width))
            else:
                depth_array = np.asarray(depth_data).reshape((width, height))
                IR_array = np.asarray(IR_data).reshape((width, height))
                depth_array = np.rot90(depth_array, 1)
                IR_array = np.rot90(IR_array, 1)

            # Initialize a Frame_data object:
            frame_data = Frame_data(depth_array, IR_array, timestamp=timestamp, frame_id=frame_count)

            # Apply frame spatial processing:
            frame_data.processing_point_cloud(background_depth=background_depth, background_IR=background_IR)
            frame_data.processing_point_cloud_hands()
            frame_data.skeleton_extraction()

            # Apply temporal processing:
            human_vnp, hand1_vnp, hand2_vnp= data_series.update(frame_data, human_mode = human_mode, hands_mode = hands_mode)

            # Update the estimated human point and hand points, and the corresponding velocities:
            frame_data.human_position = human_vnp[0:3]
            frame_data.human_velocity = human_vnp[3:6]
            frame_data.hand1_position = hand1_vnp[0:3]
            frame_data.hand1_velocity = hand1_vnp[3:6]
            frame_data.hand2_position = hand2_vnp[0:3]
            frame_data.hand2_velocity = hand2_vnp[3:6]

            # Update the human state:
            frame_data.update_state()

            # Draw the IR image with human state, positions, and velocities:
            frame_data.draw_IR_result()

            # Visualize the result in IR image and point-cloud:
            cv2.imshow("IR View", frame_data.IR_img)
            visualizer.show(frame_data.points_of_human,frame_data.human_position,frame_data.hand1_position,frame_data.hand2_position)

            # Update the frame count:
            frame_count += 1

    except Exception as e:
        print(f"An error occurred: {e}")

    # Release everything if job is finished:
    cv2.destroyAllWindows()
    visualizer.vis.destroy_window()
    depth_stream.stop()
    IR_stream.stop()
    openni2.unload()





########################################################################################################################################################################
### Global Variables
########################################################################################################################################################################

# Robot table:
table_height = 1025                          # Height of the table.
table_length = 1200                          # Length of the table (y direction).
table_width = 760 - 120                      # Width of the table (x direction).


# Image Resolution and Camera Setting:
height = 80                                                                                          # Frame height in pixels.
width = 60                                                                                           # Frame width in pixels.
distortion_cofficients = np.array([[0.05751182, -0.08358513, 0.02732825, -0.00016711, -0.00367004]]) # Distortion cofficients of the camera.
intrinsic_matrix = np.array([[56.7449156, 0., 29.19651186],
                             [0., 56.37751997, 36.5738654],
                             [0., 0., 1.]])                                                          # Intrinsic matrix of the camera.
intrinsic_matrix_inv = np.linalg.inv(intrinsic_matrix)                                               # Inverse of the intrinsic matrix.
#intrinsic_matrix_inv_gpu = torch.tensor(intrinsic_matrix_inv, dtype=torch.float32)                  # Inverse of the intrinsic matrix, for GPU computing.
extrinsic_matrix = np.array([[1.00464966e-03, -9.99921044e-01, -1.25257921e-02, 1.94457519e+01],
                             [-6.76528307e-01, 8.54458134e-03, -7.36367055e-01, 8.19376887e+02],
                             [7.36415943e-01, 9.21384383e-03, -6.76466307e-01, 8.31186780e+02],
                             [0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 1.00000000e+00]])      # Extrinsic matrix of the camera.
extrinsic_matrix_inv = np.linalg.inv(extrinsic_matrix)                                               # Inverse of the extrinsic matrix.
#extrinsic_matrix_inv_gpu = torch.tensor(extrinsic_matrix_inv, dtype=torch.float32)                  # Inverse of the intrinsic matrix, for GPU computing.


# Background Subtraction:
subtract_treshold_depth = 100               # Threshold for depth background subtraction, if the value difference between the sampled pixel
                                            # and the corresponding background pixel is lower than this threshold, set this pixel value as 0.
subtract_treshold_IR = 3                    # Threshold for IR intensity background subtraction, if the value difference between the sampled pixel
                                            # and the corresponding background pixel is lower than this threshold, set this pixel value as 0.


# Yolo Models:
yolo_pose = YOLO('yolo11loss.pt')           # The model of yolo v8 pose.


# Visualization of a Depth Image:
max_dist = 7000                             # Maximum of distance for normalizing.
min_dist = 0                                # Minimum of distance for normalizing.
depth_filter_type = "non"                   # Type of the spatial filter for depth image denoising:
                                            #     "gaussian": Gaussian filter.
                                            #     "median": median filter.
                                            #     "non": no filtering.
depth_kernel_size = 3                       # Size of the filter kernel for depth image denoising.
depth_interpolation = cv2.INTER_AREA        # Depth image interpolation method:
                                            #     cv2.INTER_AREA: Pixel area relation resampling.
                                            #     cv2.INTER_NEAREST: Nearest neighbor interpolation.
                                            #     cv2.INTER_LINEAR: Bilinear interpolation.
                                            #     cv2.INTER_LINEAR_EXACT: Bilinear interpolation with high accuracy.
                                            #     cv2.INTER_CUBIC: Bicubic interpolation.
                                            #     cv2.INTER_LANCZOS4: Lanczos interpolation using an 8x8 pixel neighborhood.
depth_img_type = "pseudocolor"              # The type of the depth image:
                                            #     "pseudocolor": the depth will be drawn as a pseudo-color image.
                                            #     "grayscale": the depth will be drawn as a gray-scale image.
color_mode = cv2.COLORMAP_JET               # The mode of pseudo-color.


# Visualization of an IR Intensity Image:
max_intensity = -1                          # If max_intensity=0, the normalizing is based on single frame's maximum and minimum.
                                            # If max_intensity>0, the normalizing is based on max_intensity thresholding.
                                            # If max_intensity=-1, the normalizing is based on CLAHE (Contrast Limited Adaptive Histogram Equalization).
clipLimit = 2.0                             # Contrast limit for CLAHE.
tileGridSize = (3, 3)                       # Tile size for CLAHE.
IR_filter_type = "gaussian"                 # Type of the spatial filter for IR intensity image denoising:
                                            #     "gaussian": Gaussian filter.
                                            #     "median": median filter.
                                            #     "non": no filtering.
IR_kernel_size = 3                          # Size of the filter kernel for IR intensity image denoising.
IR_interpolation = cv2.INTER_AREA           # IR intensity image interpolation method:
                                            #     cv2.INTER_AREA: Pixel area relation resampling.
                                            #     cv2.INTER_NEAREST: Nearest neighbor interpolation.
                                            #     cv2.INTER_LINEAR: Bilinear interpolation.
                                            #     cv2.INTER_LINEAR_EXACT: Bilinear interpolation with high accuracy.
                                            #     cv2.INTER_CUBIC: Bicubic interpolation.
                                            #     cv2.INTER_LANCZOS4: Lanczos interpolation using an 8x8 pixel neighborhood.


# Temporal Processing:
series_length = 5                           # Length of the deques.
human_mode = "combination"                  # Human point scource:
                                            #     "skeleton": sekleton-based spatial processing, using YOLO prediction.
                                            #     "pcd": point cloud-based spatial processing, using DBSCAN.
                                            #     "combination": combination of two methods.
                                            # Hand points scource:
hands_mode = "pcd"                          #     "skeleton": sekleton-based spatial processing, using YOLO prediction.
                                            #     "pcd": point cloud-based spatial processing, using DBSCAN.




########################################################################################################################################################################
### Run
########################################################################################################################################################################

# Background Variables:
# sample_data("Data_HarTest/sampling_background_02")
background_name = "Data_HarTest/sampling_background_02"                            # background_data: a string, the folder name of sampled background data.
background_depth, background_IR = get_background_csv(background_name)



# Offline Mode:
data_name_offline="Data_HarTest/sampling_Boxuan_03"                                # data_name_offline: a string, the folder name of sampled data.
output_name_offline="test_result_com"                                              # output_name_offline: a string, the file name of output csv file.
begin_index_offline=0                                                              # begin_index_offline: begin frame index.
end_index_offline=1000                                                             # end_index_offline: end frame index.
har_offline(data_name=data_name_offline, output_name=output_name_offline, begin_index=begin_index_offline, end_index=end_index_offline)



# Online Mode:
def main():
    har_online()


if __name__ == "__main__":
    main()





