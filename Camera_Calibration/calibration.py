import numpy as np
import cv2
from openni import openni2
import os
import pandas as pd
import platform
import time
import matplotlib.pyplot as plt





##########################################################
### Data Sampling for Standard Calibration
##########################################################

# Global Variables:
# Image resolution and camera setting:
height = 80                                  # Frame height in pixels.
width = 60                                   # Frame width in pixels.

# Depth image preprocessing:
invalid_value = 0                            # Invalid value to be filled.
filling_radius = 3                           # Inpaint radius.
filling_method = cv2.INPAINT_NS              # Filling method:
                                             #     cv2.INPAINT_NS: filling with nearest neighbor.
                                             #     cv2.INPAINT_TELEA: Telea inpainting.
max_dist = 7000                              # Maximum of distance for normalizing.
min_dist = 0                                 # Minimum of distance for normalizing.
depth_filter_type = "non"                    # Type of the spatial filter for depth image denoising:
                                             #     "gaussian": Gaussian filter.
                                             #     "median": median filter.
                                             #     "non": no filtering.
depth_kernel_size = 3                        # Size of the filter kernel for depth image denoising.
depth_interpolation = cv2.INTER_CUBIC        # Depth image interpolation method:
                                             #     cv2.INTER_AREA: Pixel area relation resampling.
                                             #     cv2.INTER_NEAREST: Nearest neighbor interpolation.
                                             #     cv2.INTER_LINEAR: Bilinear interpolation.
                                             #     cv2.INTER_LINEAR_EXACT: Bilinear interpolation with high accuracy.
                                             #     cv2.INTER_CUBIC: Bicubic interpolation.
                                             #     cv2.INTER_LANCZOS4: Lanczos interpolation using an 8x8 pixel neighborhood.
depth_img_type = "pseudocolor"                 # The type of the depth image:
                                             #     "pseudocolor": the depth will be drawn as a pseudo-color image.
                                             #     "grayscale": the depth will be drawn as a gray-scale image.
color_mode = cv2.COLORMAP_JET                # The mode of pseudo-color

# IR intensity image preprocessing:
max_intensity = 350                           # If max_intensity=0, the normalizing is based on single frame's maximum and minimum.
                                             # If max_intensity>0, the normalizing is based on max_intensity thresholding.
                                             # If max_intensity=-1, the normalizing is based on CLAHE (Contrast Limited Adaptive Histogram Equalization).
clipLimit = 4.0                              # Contrast limit for CLAHE.
tileGridSize = (7, 7)                        # Tile size for CLAHE.
IR_filter_type = "gaussian"                  # Type of the spatial filter for IR intensity image denoising:
                                             #     "gaussian": Gaussian filter.
                                             #     "median": median filter.
                                             #     "non": no filtering.
IR_kernel_size =  1                           # Size of the filter kernel for IR intensity image denoising.
IR_interpolation = cv2.INTER_CUBIC           # IR intensity image interpolation method:
                                             #     cv2.INTER_AREA: Pixel area relation resampling.
                                             #     cv2.INTER_NEAREST: Nearest neighbor interpolation.
                                             #     cv2.INTER_LINEAR: Bilinear interpolation.
                                             #     cv2.INTER_LINEAR_EXACT: Bilinear interpolation with high accuracy.
                                             #     cv2.INTER_CUBIC: Bicubic interpolation.
                                             #     cv2.INTER_LANCZOS4: Lanczos interpolation using an 8x8 pixel neighborhood.

# Circle detection:
SCALE = 2
pattern_size = (4,6)



def sample_data_for_standard_calibration(data_name):
    """ Sample the IR data for standard camera calibration.
    Args:
        data_name: a string, self-defined name for a sequence of depth data and IR data.
    """

    # Define the file paths to store the results:
    data_path = "Camera_Calibration/Data_calibration/" + data_name   # File path of data folder
    IR_images_path = data_path + "/IR_images"                        # File path of IR images folder
    IR_csv_path = data_path + "/IR_data.csv"                         # File path of IR data csv file
    centers_csv_path = data_path + "/centers_data.csv"               # File path of detected circle-centers data csv file
    os.makedirs(IR_images_path, exist_ok=True)

    # Initialize the empty DataFrame to store depth and IR data in 2 csv files:
    IR_data_df = pd.DataFrame()
    centers_data_df = pd.DataFrame()

    # Initialize int for frame counting:
    frame_count = 0

    # Create two windows to show the depth view and IR view:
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
    IR_stream = dev.create_stream(openni2.SENSOR_IR)
    IR_stream.start()

    try:

        # Read depth and IR information in loop, if the window is not closed and there is no keyboard input:
        while cv2.waitKey(1) == -1 and cv2.getWindowProperty("IR Intensity View", cv2.WND_PROP_FULLSCREEN) != -1:

            # Get the timestamp right now:
            timestamp = time.time()

            # Get the depth and IR frame data:
            IR_frame = IR_stream.read_frame()
            IR_data = IR_frame.get_buffer_as_uint16()
            if height < width:
                IR_array = np.asarray(IR_data).reshape((height, width))
            else:
                IR_array = np.asarray(IR_data).reshape((width, height))
                IR_array = np.rot90(IR_array, 1)

            # Update the current IR intensity array data, including frame count, timestamp and IR frame data:
            IR_array_df = pd.DataFrame(IR_array)
            IR_array_df.insert(0, 'Frame', frame_count)
            IR_array_df.insert(1, 'Timestamp', timestamp)
            IR_array_df.insert(2, 'Y', range(0,height))

            # Append current frame data to the main DataFrame:
            IR_data_df = pd.concat([IR_data_df, IR_array_df])

            # Normalize the IR intensity image array:
            if max_intensity == 0:  # If max_intensity == 0, the normalizing of IR array is based on single frame:
                min_IR = np.min(IR_array)
                max_IR = np.max(IR_array)
                IR_array_norm = (IR_array - min_IR) * 255.0 / (max_IR - min_IR)
            if max_intensity > 0: # If max_intensity > 0, the normalizing of IR array is based on thresholding:
                min_IR = 0
                max_IR = max_intensity
                out_of_range = IR_array > max_IR
                IR_array[out_of_range] = max_IR
                IR_array_norm = (IR_array - min_IR) * 255.0 / (max_IR - min_IR)
            if max_intensity == -1: # If max_intensity == -1, the normalizing of IR array is based on CLAHE:
                min_IR = np.min(IR_array)
                max_IR = np.max(IR_array)
                IR_array_norm = (IR_array - min_IR) * 255.0 / (max_IR - min_IR)
                img = IR_array_norm.astype(np.uint8)                                    # Convert IR intensity array to a gray-scale image.
                clahe = cv2.createCLAHE(clipLimit=clipLimit, tileGridSize=tileGridSize) # Define a CLAHE.
                IR_array_norm = clahe.apply(img)                                        # Normalize the IR array based on defined CLAHE.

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

            # Detect the circles on the IR intensity image:
            IR_img = cv2.resize(IR_img, (int(np.shape(IR_img)[1]/SCALE), int(np.shape(IR_img)[0]/SCALE)), interpolation=cv2.INTER_LINEAR)
            ret, centers = cv2.findCirclesGrid(IR_img, pattern_size, cv2.CALIB_CB_SYMMETRIC_GRID)
            if ret:
                IR_img = cv2.cvtColor(IR_img, cv2.COLOR_GRAY2BGR)
                cv2.drawChessboardCorners(IR_img, pattern_size, centers, ret)
                cv2.imshow("IR Intensity View", IR_img)
                centers = centers.reshape(24, 2)
                centers_array_df = pd.DataFrame(centers)
                centers_array_df.insert(0, 'Frame', frame_count)
            else:
                IR_img = cv2.cvtColor(IR_img, cv2.COLOR_GRAY2BGR)
                cv2.imshow("IR Intensity View", IR_img)
                centers_array_df = pd.DataFrame(np.ones((24,2))*-1)
                centers_array_df.insert(0, 'Frame', frame_count)
            centers_data_df = pd.concat([centers_data_df, centers_array_df])

            # Save the images:
            IR_image_filename = os.path.join(IR_images_path, f"frame_{frame_count:04d}.png")
            cv2.imwrite(IR_image_filename, IR_img)

            # Update the frame count:
            frame_count += 1

    except Exception as e:
        print(f"An error occurred: {e}")

    finally:
        # Save the depth data DataFrame to a CSV file:
        print("Saving DataFrame to CSV files...")
        IR_data_df.to_csv(IR_csv_path, index=False)
        centers_data_df.to_csv(centers_csv_path, index=False)

    # Release everything if job is finished:
    cv2.destroyAllWindows()
    IR_stream.stop()
    openni2.unload()



# sample_data_for_standard_calibration("Extrinsic2_07")





##########################################################
### 3D Coordinate in robot coordinate system
##########################################################

def get_centers_in_BCS():
    """ Use an array to store the circle-centers coordinates in board coordinate system.
    Returns:
        centers_inB: an array to store the circle-centers coordinates in board coordinate system.
    """
    d = 46.45       # Circle diameter
    width1 = 51     # The distance from the corner circle edge to the x axis edge
    width2 = 19     # The distance from the corner circle edge to the y axis edge
    thickness = 33  # The thickness of the board
    centers_inB = np.array([[width1+d/2, width2+d/2+d*2*5, thickness],
                            [width1+d/2+d*2, width2+d/2+d*2*5, thickness],
                            [width1+d/2+d*4, width2+d/2+d*2*5, thickness],
                            [width1+d/2+d*6, width2+d/2+d*2*5, thickness],
                           ])
    for i in range(0,5):
        centers_temp = np.array([[width1+d/2, width2+d/2+d*2*(4-i), thickness],
                                 [width1+d/2+d*2, width2+d/2+d*2*(4-i), thickness],
                                 [width1+d/2+d*4, width2+d/2+d*2*(4-i), thickness],
                                 [width1+d/2+d*6, width2+d/2+d*2*(4-i), thickness],
                                ])
        centers_inB = np.vstack((centers_inB, centers_temp))

    return centers_inB



def get_centers_in_RCS(keypoints_inR, centers_inB):
    """ Calculate the circle-centers coordinates in robot coordinate system.
    Args:
        keypoints_inR: the board coordinate system key-points in robot coordinate system.
                       [[The Origin of the board coordinate system in robot coordinate system],
                        [A point on the x-axis of the board coordinate system in robot coordinate system],
                        [A pre-defined point on the xy-plane of the board coordinate system in robot coordinate system]]
        centers_inB: the circle-centers coordinates in board coordinate system.
    Returns:
        centers_inR: the circle-centers coordinates in robot coordinate system.
    """

    # Coordinates of the board coordinate system key-points in the robot coordinate system:
    op_inR = keypoints_inR[0, :]                                                           # The origin of the board coordinate system in robot coordinate system
    xp_inR = keypoints_inR[1, :]                                                           # A point on the x-axis of the board coordinate system in robot coordinate system
    yp_inR = (keypoints_inR[0, :] - keypoints_inR[1, :]) * 212 / 466 + keypoints_inR[2, :] # A point on the y-axis of the board coordinate system in robot coordinate system

    # Calculate the directions of x- and y-axis, then normalize them:
    x_axis_inR = xp_inR - op_inR
    y_axis_inR = yp_inR - op_inR
    x_axis_inR_norm = x_axis_inR / np.linalg.norm(x_axis_inR)
    y_axis_inR_norm = y_axis_inR / np.linalg.norm(y_axis_inR)

    # Calculate the direction of z-axis:
    z_axis_inR_norm = np.cross(x_axis_inR_norm, y_axis_inR_norm)

    # Ensure orthogonality and right-handed system
    y_axis_inR_norm = np.cross(z_axis_inR_norm, x_axis_inR_norm)

    # Get the transformation matrix T:
    R = np.column_stack([x_axis_inR_norm, y_axis_inR_norm, z_axis_inR_norm]) # Rotation matrix
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = op_inR

    # Calculate the circle-centers coordinates in robot coordinate system:
    centers_inB_homogeneous = np.hstack((centers_inB, np.ones((centers_inB.shape[0], 1))))
    centers_inR = np.zeros((centers_inB.shape[0], 3))
    for i in range(0, centers_inB.shape[0]):
        centers_inR[i, :] = np.dot(T, centers_inB_homogeneous[i])[:3]

    return centers_inR



# Pose_01:
# centers_inB = get_centers_in_BCS()
# print(centers_inB)
# keypoints_inR = np.array([[294, 75, 259],[294, -391, 259],[640, -137, 670]])
# centers_inR = get_centers_in_RCS(keypoints_inR, centers_inB)
# print(centers_inR)





##########################################################
### 2D Coordinate in image coordinate system
##########################################################

def get_centers_in_ICS(data_name,frames):
    """ Get the centers coordinates in image coordinate system.
    Args:
        data_name: the name of the data file.
        frames: a list to store the frames to be processed. IF the list is empty, then all images will be used.
    Returns:
        centers_inI: the circle-centers coordinates in image coordinate system.
    """

    # Get the data of centers in image coordinate system:
    centers_path = "Camera_Calibration/Data_calibration/" + data_name + "/centers_data.csv"
    centers_data = pd.read_csv(centers_path)

    # Get the size of a single frame image:
    images_path = "Camera_Calibration/Data_calibration/" + data_name + "/IR_images"
    img = cv2.imread(images_path+"/frame_0000.png", cv2.IMREAD_UNCHANGED)
    img_height = np.shape(img)[0]

    # Check the length of the frames list, if it is empty, then the list will have all frame indexes:
    if len(frames) == 0:
        frame_amount = int(np.shape(centers_data)[0]/24)
        frames = np.array(range(0,frame_amount))
    else:
        frames = np.array(frames)

    # Select the frames based on the frames list, then store the centers data in an array:
    centers_selected = np.zeros((np.shape(frames)[0], 24, 2))
    for i in range(0, np.shape(frames)[0]):
        centers_selected[i,:,:] = np.asarray(centers_data.iloc[frames[i]*24:frames[i]*24+24,1:])

    # Calculate the average centers coordinates:
    centers_mean = np.mean(centers_selected, axis=0)

    # Scale the centers coordinates based on the original resolution:
    centers_inI = centers_mean * 80 / img_height

    return centers_inI



# Pose_01:
# data_name = "pose_01"
# frames = []
# centers_inI = get_centers_in_ICS(data_name,frames)
# print(centers_inI)





##########################################################
### Intrinsic Calibration
##########################################################

# Geometrical parameters on the calibration board:
w = 4     # Column bumber
h = 6     # Row number
d = 46.45 # Circle diameter in mm



def intrinsic_calibration():
    """ Apply the intrinsic calibration.
    """
    # Initialize 2 lists to store the coordinates of the key-points:
    objpoints = [] # 3D points in world coordinate system
    imgpoints = [] # 2D points in pixel coordinate system

    # Circle-center's world coordinates for intrinsic calibration:
    objp = np.zeros((w*h,3), np.float32)
    objp[:,:2] = np.mgrid[0:w,0:h].T.reshape(-1,2)
    objp = objp*d*2

    # Get the data of the first points group of intrinsic calibration data:
    data_name = "Intrinsic_01" # Folder name of the intrinsic calibration data
    frames = [287, 466, 559, 654, 792, 833, 1074,1254,1440,1514,
              1598,1687,1817,1889,1908,1965,2047,2076,2169,2197,
              2229,2373,2518,2593,2699,3065,3112,3270,3416,3537,
              3717,4023] # The frames for the intrinsic calibration
    imgp_data = pd.read_csv("Camera_Calibration/Data_calibration/"+data_name+"/centers_data.csv") # Circle-center's pixel coordinates for intrinsic calibration
    img_height = np.shape(cv2.imread("Camera_Calibration/Data_calibration/"+data_name+"/IR_images/frame_0000.png", cv2.IMREAD_UNCHANGED))[0] # Height of the image
    for i in range(len(frames)): # Get the 3D world coordinates and 2D pixel coordinates for asked frames
        imgp = np.asarray(imgp_data.iloc[frames[i]*24:frames[i]*24+24,1:]) * 800 / img_height
        objpoints.append(objp.astype(np.float32))
        imgpoints.append(imgp.astype(np.float32))

    # Get the data of the second points group of intrinsic calibration data:
    data_name = "Intrinsic_02" # Folder name of the intrinsic calibration data
    frames = [576,627,666,743,825,873,1707,1879,1900,1926] # The frames for the intrinsic calibration
    imgp_data = pd.read_csv("Camera_Calibration/Data_calibration/"+data_name+"/centers_data.csv") # Circle-center's pixel coordinates for intrinsic calibration
    img_height = np.shape(cv2.imread("Camera_Calibration/Data_calibration/"+data_name+"/IR_images/frame_0000.png", cv2.IMREAD_UNCHANGED))[0] # Height of the image
    for i in range(len(frames)): # Get the 3D world coordinates and 2D pixel coordinates for asked frames
        imgp = np.asarray(imgp_data.iloc[frames[i]*24:frames[i]*24+24,1:]) * 800 / img_height
        objpoints.append(objp.astype(np.float32))
        imgpoints.append(imgp.astype(np.float32))

    # Apply the intrinsic calibration:
    ret, intrinsic_matrix, dist, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, (60, 80), None, None)

    # Show the results:
    print("Average Reprojection Error (pixels):", ret)
    print("Distortion Coefficients (k_1, k_2, p_1, p_2, k_3):\n", dist)
    print("Intrinsic Matrix:\n", intrinsic_matrix)



# # Apply the intrinsic calibration:
intrinsic_calibration()

# Calibration results:
distortion_cofficients = np.array([[0.06089027, -0.09621899, 0.02761327, -0.00021859, 0.00983165]])
intrinsic_matrix = np.array([[56.95057647, 0., 29.16079384],
                             [0., 56.58255753, 36.62075486],
                             [0., 0., 1.]])



# # Check the image undistortion:
# distortion_cofficients_undistortion_example = np.array([[0.06089022, -0.09621881, 0.02761327, -0.0002186, 0.00983148]])
# intrinsic_matrix_undistortion_example = np.array([[569.50578317, 0., 291.60793556],
#                                                   [0., 565.8255941, 366.20751649],
#                                                   [0., 0., 1.]])
# image_path = 'Camera_Calibration/Data_calibration/Chessboard_test/frame_0069.png'
# image = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
# image_array = np.array(image) # Original image array
# intrinsic_matrix_new, roi = cv2.getOptimalNewCameraMatrix(intrinsic_matrix_undistortion_example, distortion_cofficients_undistortion_example[0], (600, 800), 1, (600, 800)) # Intrinsic matrix for undistorted image
# image_undistorted = cv2.undistort(image_array, intrinsic_matrix_undistortion_example, distortion_cofficients_undistortion_example, None, intrinsic_matrix_new) # Undistorted image array
# border_width = 50
# border_mask = np.zeros((800, 600), dtype=bool)
# border_mask[:border_width, :] = True
# border_mask[-border_width:, :] = True
# border_mask[:, :border_width] = True
# border_mask[:, -border_width:] = True
# black_pixels = np.where((image_undistorted[:, :, 0] == 0) & 
#                         (image_undistorted[:, :, 1] == 0) & 
#                         (image_undistorted[:, :, 2] == 0) & 
#                         border_mask)
# image_undistorted[black_pixels] = [255, 160, 0]
# cv2.imwrite('Camera_Calibration/Data_calibration/Chessboard_test/frame_0069_undistorted.png', image_undistorted)





##########################################################
### Extrinsic Calibration
##########################################################

def extrinsic_calibration():
    """ Apply the extrinsic calibration.
    """
    # Get the data of the 1. points group of intrinsic calibration data:
    x = 48 + 0.5*d + 3*2*d + 180 # The x coordinate of the first circle center in robot (world) coordinate system, in mm
    y = 19 + 0.5*d + 5*2*d - 268 # The y coordinate of the first circle center in robot (world) coordinate system, in mm
    z = 290                      # The z coordinate of the first circle center in robot (world) coordinate system, in mm
    objp = np.zeros((w*h,3), np.float32) # Circle-center's world coordinates for extrinsic calibration
    for i in range(0, h):
        for j in range(0, w):
            objp[i*4+j] = np.array([x-j*2*d, y-i*2*d, z], np.float32)
    data_name = "Extrinsic_01" # Folder name of the extrinsic calibration data
    imgp_data = pd.read_csv("Camera_Calibration/Data_calibration/"+data_name+"/centers_data.csv") # Circle-center's pixel coordinates for extrinsic calibration
    img_height = np.shape(cv2.imread("Camera_Calibration/Data_calibration/"+data_name+"/IR_images/frame_0000.png", cv2.IMREAD_UNCHANGED))[0] # Height of the image
    imgp_selected = np.zeros((int(np.shape(imgp_data)[0]/(w*h)), w*h, 2))
    for i in range(0, int(np.shape(imgp_data)[0]/(w*h))):
        imgp_selected[i,:,:] = np.asarray(imgp_data.iloc[i*24:i*24+24,1:]) * 80 / img_height
    imgp = np.mean(imgp_selected, axis=0).astype(np.float32) # The average pixel coordinates for extrinsic calibration
    objp_all = objp
    imgp_all = imgp

    # Get the data of the 2. points group of intrinsic calibration data:
    x = 611                     # The x coordinate of the first circle center in robot (world) coordinate system, in mm
    y = 192 - 48 - 0.5*d        # The y coordinate of the first circle center in robot (world) coordinate system, in mm
    z = 220 + 19 + 0.5*d + 10*d # The z coordinate of the first circle center in robot (world) coordinate system, in mm
    objp = np.zeros((w*h,3), np.float32) # Circle-center's world coordinates for extrinsic calibration
    for i in range(0, h):
        for j in range(0, w):
            objp[i*4+j] = np.array([x, y-j*2*d, z-i*2*d], np.float32)
    data_name = "Extrinsic_02" # Folder name of the extrinsic calibration data
    imgp_data = pd.read_csv("Camera_Calibration/Data_calibration/"+data_name+"/centers_data.csv") # Circle-center's pixel coordinates for extrinsic calibration
    img_height = np.shape(cv2.imread("Camera_Calibration/Data_calibration/"+data_name+"/IR_images/frame_0000.png", cv2.IMREAD_UNCHANGED))[0] # Height of the image
    imgp_selected = np.zeros((int(np.shape(imgp_data)[0]/(w*h)), w*h, 2))
    for i in range(0, int(np.shape(imgp_data)[0]/(w*h))):
        imgp_selected[i,:,:] = np.asarray(imgp_data.iloc[i*24:i*24+24,1:]) * 80 / img_height
    imgp = np.mean(imgp_selected, axis=0).astype(np.float32) # The average pixel coordinates for extrinsic calibration
    objp_all = np.vstack((objp_all, objp[:16,:]))
    imgp_all = np.vstack((imgp_all, imgp[:16,:]))

    # Get the data of the 3. points group of intrinsic calibration data:
    x = 641                      # The x coordinate of the first circle center in robot (world) coordinate system, in mm
    y = -308 + 19 + 0.5*d + 10*d # The y coordinate of the first circle center in robot (world) coordinate system, in mm
    z = 220 + 48 + 0.5*d + 6*d   # The z coordinate of the first circle center in robot (world) coordinate system, in mm
    objp = np.zeros((w*h,3), np.float32) # Circle-center's world coordinates for extrinsic calibration
    for i in range(0, h):
        for j in range(0, w):
            objp[i*4+j] = np.array([x, y-i*2*d, z-j*2*d], np.float32)
    data_name = "Extrinsic_03" # Folder name of the extrinsic calibration data
    imgp_data = pd.read_csv("Camera_Calibration/Data_calibration/"+data_name+"/centers_data.csv") # Circle-center's pixel coordinates for extrinsic calibration
    img_height = np.shape(cv2.imread("Camera_Calibration/Data_calibration/"+data_name+"/IR_images/frame_0000.png", cv2.IMREAD_UNCHANGED))[0] # Height of the image
    imgp_selected = np.zeros((17, w*h, 2))
    for i in range(0, 17):
        imgp_selected[i,:,:] = np.asarray(imgp_data.iloc[i*24:i*24+24,1:]) * 80 / img_height
    imgp = np.mean(imgp_selected, axis=0).astype(np.float32) # The average pixel coordinates for extrinsic calibration
    objp_all = np.vstack((objp_all, objp))
    imgp_all = np.vstack((imgp_all, imgp))

    # Get the data of the 4. points group of intrinsic calibration data:
    x = 611                     # The x coordinate of the first circle center in robot (world) coordinate system, in mm
    y = 131 - 48 - 0.5*d        # The y coordinate of the first circle center in robot (world) coordinate system, in mm
    z = 340 + 19 + 0.5*d + 10*d # The z coordinate of the first circle center in robot (world) coordinate system, in mm
    objp = np.zeros((w*h,3), np.float32) # Circle-center's world coordinates for extrinsic calibration
    for i in range(0, h):
        for j in range(0, w):
            objp[i*4+j] = np.array([x, y-j*2*d, z-i*2*d], np.float32)
    data_name = "Extrinsic_04" # Folder name of the extrinsic calibration data
    imgp_data = pd.read_csv("Camera_Calibration/Data_calibration/"+data_name+"/centers_data.csv") # Circle-center's pixel coordinates for extrinsic calibration
    img_height = np.shape(cv2.imread("Camera_Calibration/Data_calibration/"+data_name+"/IR_images/frame_0000.png", cv2.IMREAD_UNCHANGED))[0] # Height of the image
    imgp_selected = np.zeros((int(np.shape(imgp_data)[0]/(w*h)), w*h, 2))
    for i in range(0, int(np.shape(imgp_data)[0]/(w*h))):
        imgp_selected[i,:,:] = np.asarray(imgp_data.iloc[i*24:i*24+24,1:]) * 80 / img_height
    imgp = np.mean(imgp_selected, axis=0).astype(np.float32) # The average pixel coordinates for extrinsic calibration
    objp_all = np.vstack((objp_all, objp[:16,:]))
    imgp_all = np.vstack((imgp_all, imgp[:16,:]))

    # Get the data of the 5. points group of intrinsic calibration data:
    x = 641                      # The x coordinate of the first circle center in robot (world) coordinate system, in mm
    y = -338 + 19 + 0.5*d + 10*d # The y coordinate of the first circle center in robot (world) coordinate system, in mm
    z = 340 + 48 + 0.5*d + 6*d   # The z coordinate of the first circle center in robot (world) coordinate system, in mm
    objp = np.zeros((w*h,3), np.float32) # Circle-center's world coordinates for extrinsic calibration
    for i in range(0, h):
        for j in range(0, w):
            objp[i*4+j] = np.array([x, y-i*2*d, z-j*2*d], np.float32)
    data_name = "Extrinsic_05" # Folder name of the extrinsic calibration data
    imgp_data = pd.read_csv("Camera_Calibration/Data_calibration/"+data_name+"/centers_data.csv") # Circle-center's pixel coordinates for extrinsic calibration
    img_height = np.shape(cv2.imread("Camera_Calibration/Data_calibration/"+data_name+"/IR_images/frame_0000.png", cv2.IMREAD_UNCHANGED))[0] # Height of the image
    imgp_selected = np.zeros((50, w*h, 2))
    for i in range(0, 50):
        imgp_selected[i,:,:] = np.asarray(imgp_data.iloc[(i+350)*24:(i+350)*24+24,1:]) * 80 / img_height
    imgp = np.mean(imgp_selected, axis=0).astype(np.float32) # The average pixel coordinates for extrinsic calibration
    objp_all = np.vstack((objp_all, objp))
    imgp_all = np.vstack((imgp_all, imgp))

    # Apply the extrinsic calibration:
    ret, rvec, tvec = cv2.solvePnP(objp_all, imgp_all, intrinsic_matrix, distortion_cofficients)

    # Calculate the extrinsic matrix:
    R, _ = cv2.Rodrigues(rvec)
    extrinsic_matrix = np.hstack((R, tvec))
    extrinsic_matrix = np.vstack([extrinsic_matrix, [0, 0, 0, 1]]) # The transformation matrix from temporary WCS to CCS
    
    # Show the results:
    print("Key-points Pairs Amount:", np.shape(imgp_all)[0])
    print("Extrinsic Matrix:\n", extrinsic_matrix)

    # Check the placement of the camera:
    p = np.dot(np.linalg.inv(extrinsic_matrix), np.array([[0, 0, 0, 1]]).T)
    print("Camera placement location in robot coordinate system:\n", p[:3])



# # Apply the extrinsic calibration:
# extrinsic_calibration()

extrinsic_matrix = np.array([[2.37415266e-02, -9.98914047e-01, -4.00882411e-02, 2.14725407e+01],
                             [-7.12582630e-01, 1.12162232e-02, -7.01498533e-01, 8.15341741e+02],
                             [7.01186377e-01, 4.52208304e-02, -7.11542508e-01, 8.50518497e+02],
                             [0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 1.00000000e+00]])
camera_coordinates = np.array([[-51.21136283],[10.06973058],[1171.82346072]])





##########################################################
### Extrinsic Calibration 2
##########################################################

# Parameters for circle-center finding:
file_name = 'Extrinsic2_06'

Gaussian_kernel = (5, 5)
Canny_threshold = (50, 150)
min_major_axis = 35
max_major_axis = 60
min_minor_axis = 35 
max_minor_axis = 60

def find_circle_center():
    """ Find the circle-center on a single image.
    """
    os.makedirs('Camera_Calibration/Data_calibration/'+file_name+'/IR_images_processed', exist_ok=True)
    for i in range(100,400):
        # Read the IR image:
        image_path_in = 'Camera_Calibration/Data_calibration/' + file_name + f'/IR_images/frame_{i:04d}.png'
        print(image_path_in)
        img = cv2.imread(image_path_in, cv2.IMREAD_UNCHANGED)

        # Convert the image to gray-scale image and Gaussian filter it:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, Gaussian_kernel, 0)
        blurred_img = cv2.cvtColor(blurred, cv2.COLOR_GRAY2BGR)

        # Detect the edges:
        edged = cv2.Canny(blurred, Canny_threshold[0], Canny_threshold[1])

        # Find the contours:
        contours, _ = cv2.findContours(edged, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

        # Find the ellipses:
        for contour in contours:
            if len(contour) >= 5:
                ellipse = cv2.fitEllipse(contour)
                (x, y), (MA, ma), angle = ellipse
                center = (int(x), int(y))
                if min_major_axis <= MA <= max_major_axis and min_minor_axis <= ma <= max_minor_axis:
                    cv2.ellipse(blurred_img, ellipse, (0, 255, 0), 1)
                    cv2.circle(blurred_img, center, 2, (0, 128, 255), -1)
                    print(f'Circle Center of frame_{i:04d}: ('+str(x)+','+str(y)+')')
    
        # Save the result:
        image_path_out = 'Camera_Calibration/Data_calibration/' + file_name + f'/IR_images_processed/frame_{i:04d}.png'
        cv2.imwrite(image_path_out, blurred_img)

# # Find the circle-center on a single image:
# find_circle_center()



# Process the data:
centers_data = pd.read_csv("Camera_Calibration/Data_calibration/Extrinsic2_01/centers.csv")
imgp = np.mean(np.asarray(centers_data.iloc[:-1, 1:]), axis=0).reshape((1, 2))
objp = np.asarray(centers_data.iloc[-1, :]).reshape((1, 3))
imgp_all = imgp
objp_all = objp

centers_data = pd.read_csv("Camera_Calibration/Data_calibration/Extrinsic2_02/centers.csv")
imgp = np.mean(np.asarray(centers_data.iloc[:-1, 1:]), axis=0).reshape((1, 2))
objp = np.asarray(centers_data.iloc[-1, :]).reshape((1, 3))
imgp_all = np.vstack((imgp_all, imgp))
objp_all = np.vstack((objp_all, objp))

centers_data = pd.read_csv("Camera_Calibration/Data_calibration/Extrinsic2_03/centers.csv")
imgp = np.mean(np.asarray(centers_data.iloc[:-1, 1:]), axis=0).reshape((1, 2))
objp = np.asarray(centers_data.iloc[-1, :]).reshape((1, 3))
imgp_all = np.vstack((imgp_all, imgp))
objp_all = np.vstack((objp_all, objp))

centers_data = pd.read_csv("Camera_Calibration/Data_calibration/Extrinsic2_04/centers.csv")
imgp = np.mean(np.asarray(centers_data.iloc[:-1, 1:]), axis=0).reshape((1, 2))
objp = np.asarray(centers_data.iloc[-1, :]).reshape((1, 3))
imgp_all = np.vstack((imgp_all, imgp))
objp_all = np.vstack((objp_all, objp))

centers_data = pd.read_csv("Camera_Calibration/Data_calibration/Extrinsic2_05/centers.csv")
imgp = np.mean(np.asarray(centers_data.iloc[:-1, 1:]), axis=0).reshape((1, 2))
objp = np.asarray(centers_data.iloc[-1, :]).reshape((1, 3))
imgp_all = np.vstack((imgp_all, imgp))
objp_all = np.vstack((objp_all, objp))

centers_data = pd.read_csv("Camera_Calibration/Data_calibration/Extrinsic2_06/centers.csv")
imgp = np.mean(np.asarray(centers_data.iloc[:-1, 1:]), axis=0).reshape((1, 2))
objp = np.asarray(centers_data.iloc[-1, :]).reshape((1, 3))
imgp_all = np.vstack((imgp_all, imgp))
objp_all = np.vstack((objp_all, objp))



# Apply the extrinsic calibration:
dist = np.array([[0.06089022, -0.09621881, 0.02761327, -0.0002186, 0.00983148]])
in_mtx = np.array([[284.75289159, 0., 145.80396778],
                   [0., 282.91279706, 183.10375826],
                   [0., 0., 1.]])
ret, rvec, tvec = cv2.solvePnP(objp_all, imgp_all, in_mtx, dist)

# Calculate the extrinsic matrix:
R, _ = cv2.Rodrigues(rvec)
extrinsic_matrix = np.hstack((R, tvec))
extrinsic_matrix = np.vstack([extrinsic_matrix, [0, 0, 0, 1]]) # The transformation matrix from temporary WCS to CCS
print("Extrinsic Matrix:\n", extrinsic_matrix)

# Check the placement of the camera:
p = np.dot(np.linalg.inv(extrinsic_matrix), np.array([[0, 0, 0, 1]]).T)
print("Camera placement location in robot coordinate system:\n", p[:3])

# Result:
extrinsic_matrix = np.array([[1.00464966e-03, -9.99921044e-01, -1.25257921e-02, 1.94457519e+01],
                             [-6.76528307e-01, 8.54458134e-03, -7.36367055e-01, 8.19376887e+02],
                             [7.36415943e-01, 9.21384383e-03, -6.76466307e-01, 8.31186780e+02],
                             [0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 1.00000000e+00]])
camera_coordinates = np.array([[-57.78707392],[4.7845589],[1165.87557035]])

