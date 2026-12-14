# Human action recognition for human–robot collaboration using a single time-of-flight camera

## Introduction
This project implements a human action recognition (HAR) pipeline for human–robot collaboration (HRC) using a single 80 × 60 time-of-flight (ToF) camera. The repository includes tools for sensor placement and calibration, YOLO-Pose training and inference, and evaluation of keypoint localization and action classification.

## Installation
Install the required Python packages:
```bash
pip install -r requirements.txt
```

## Repository Structure
1. Camera_Placement/camera_position.py: ToF sensor placement problem solving.

2. Camera_Calibration/calibration.py: ToF sensor calibration, including intrinsic and extrinsic calibration.

3. yolo.ipynb: YOLO-Pose model training and prediction.
        Datasets, pose.yaml, pose_test.yaml: For model training and testing.
        yolo8n.pt: Pre-trained YOLO v8.
        yolo8n-pose.pt: Pre-trained YOLO-Pose v8.
        yolo11n-pose.pt: Pre-trained YOLO-Pose v11.
        yolo11nself.pt: self-trained YOLO-Pose v11, default loss function.
        yolo11nloss.pt: self-trained YOLO-Pose v11, loss function for skeleton with 24 times weight.

4. main.py: HAR application, including online and offline modes for pre-sampled data.

5. confusion_matrix.py: Evaluation of classification.

6. ground_truth.py: Evaluation of key points estimation.

## Contact
zhangboxuannick@gmail.com

## Visualization
https://boxuan1123.github.io/projects/project1/ToF.html
