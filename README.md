# Human action recognition for human–robot collaboration using a single time-of-flight camera

## Introduction
This project implements a human action recognition (HAR) pipeline for human–robot collaboration (HRC) using a single 80 × 60 time-of-flight (ToF) camera. The repository includes tools for sensor placement and calibration, YOLO-Pose training and inference, and evaluation of keypoint localization and action classification.

## Installation
Install the required Python packages:
```bash
pip install -r requirements.txt
```

## Repository Structure
1. `Camera_Placement/camera_position.py` — ToF sensor placement problem solving.

2. `Camera_Calibration/calibration.py` — ToF sensor calibration, including intrinsic and extrinsic calibration.

3. `yolo.ipynb` — YOLO-Pose model training and inference.
   - `Datasets/`, `pose.yaml`, and `pose_test.yaml` — Data and configuration files for training and testing.
   - `yolo8n.pt` — Pretrained YOLOv8 model.
   - `yolo8n-pose.pt` — Pretrained YOLOv8 pose model.
   - `yolo11n-pose.pt` — Pretrained YOLO11 pose model.
   - `yolo11nself.pt` — YOLO11 pose model trained with the default loss settings.
   - `yolo11nloss.pt` — YOLO11 pose model trained with a 24× weight on the skeleton loss term.

5. `main.py` — HAR application, including online and offline modes for pre-sampled data.

6. `confusion_matrix.py` — Evaluation of classification.

7. `ground_truth.py` — Evaluation of key points estimation.

## Contact
zhangboxuannick@gmail.com

## Visualization
https://boxuan1123.github.io/projects/project1/ToF.html
