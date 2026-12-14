import numpy as np
import cv2





##########################################################
### Calibration Pattern Generation
##########################################################

def create_chessboard_image(rows, cols, square_size, output_path):
    """ Create a chess board image for camera calibration.
    Args:
        rows: block number in row
        cols: block number in column
        square_size: pixel number of a block in row or column
        output_path: path to store the result
    """
    # Calculate the hight and width of chess board:
    img_height = rows * square_size
    img_width = cols * square_size
    
    # Initialize an array to store the chess board image:
    chessboard = np.zeros((img_height, img_width), dtype=np.uint8)

    # Draw the chess board image:
    for i in range(rows):
        for j in range(cols):
            if (i + j) % 2 == 0:
                cv2.rectangle(chessboard, (j * square_size, i * square_size),((j + 1) * square_size, (i + 1) * square_size), 255, -1)

    # Save the chess board image:
    cv2.imwrite(output_path, chessboard)
  


def create_circle_grid(pattern_size, circle_diameter, spacing, output_path):
    """ Create a circle grid image for camera calibration.
    Args:
        pattern_size: circle amount in (column, row)
        circle_diameter: diameter of circle
        spacing: distance between circles
        output_path: path to store the result
    """
    # Calcutate the basic geometrical parameters:
    rows, cols = pattern_size
    img_height = int((rows + 0.4) * spacing)
    img_width = int((cols + 0.4) * spacing)
    
    # Initialize an array to store circle grid image:
    img = np.ones((img_height, img_width), dtype=np.uint8) * 255
    
    # Draw the circles:
    for y in range(rows):
        for x in range(cols):
            center = (int((x + 0.5 + 0.4/2) * spacing), int((y + 0.5 + 0.4/2) * spacing))
            cv2.circle(img, center, circle_diameter // 2, (0, 0, 0), -1)
    
    # Save the circle grid image:
    cv2.imwrite(output_path, img)





##########################################################
### Test
##########################################################

create_chessboard_image(9, 6, 200, 'Camera_Calibration/Patterns/chessboard_test.png')
# create_circle_grid((4,6), 200, 400, 'Camera_Calibration/Patterns/circle_grid_test.png')
# create_circle_grid((1,1), 2000, 1500, 'Camera_Calibration/Patterns/circle_grid_test.png')




