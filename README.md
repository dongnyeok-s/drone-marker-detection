# Drone Marker Detection

PX4 drone autonomous marker detection and bombing simulation using YOLOv11 and ROS 2.

## Overview

This project implements an autonomous drone system that:
1. Collects aerial images of ground markers in Gazebo simulation
2. Trains a YOLOv11 object detection model to identify X-shaped markers
3. Uses ROS 2 to control a PX4 drone for marker tracking and bombing

## Project Structure

```
drone-marker-detection/
├── data/                          # Training datasets
│   ├── dataset_improved/          # 926 labeled images (train/valid/test)
│   │   ├── train/                # 647 images (70%)
│   │   ├── valid/                # 185 images (20%)
│   │   ├── test/                 # 94 images (10%)
│   │   └── data.yaml             # YOLOv8 dataset config
│   └── textures/                 # 4K texture images (Git LFS)
│
├── scripts/
│   ├── data_collection/          # Data collection pipeline
│   │   ├── collect_marker_dataset.py    # Autonomous data collection
│   │   ├── improve_dataset.py           # Dataset quality improvement
│   │   └── prepare_roboflow_dataset.py  # Roboflow preparation
│   └── training/
│       └── train_yolo.py         # YOLOv8 training script
│
├── models/                       # Trained models (Git LFS)
│   └── training_results/         # Training outputs
│
├── ros2_ws/                      # ROS 2 workspace
│   └── src/drone_control/        # Drone control package
│       ├── drone_control/
│       │   └── go_to_marker.py   # Offboard flight control
│       ├── package.xml
│       └── setup.py
│
└── gazebo/                       # Gazebo resources
    └── models/x_marker/          # X-shaped marker model
        └── model.sdf
```

## Features

### Dataset (926 images)
- **Marker images**: 695 images with tight bounding boxes
- **Background images**: 231 images without markers (false positive prevention)
- **Augmentation**: 4 realistic textures (grass, concrete, dirt, asphalt)
- **Split**: 70% train / 20% valid / 10% test

### Data Collection
- Automated waypoint navigation (432 waypoints)
- Motion blur prevention (velocity < 0.1 m/s)
- Lighting diversity (6 sun angles)
- 3D→2D projection for accurate annotations

### Training
- YOLOv11 nano model (lightweight, state-of-the-art)
- 320×240 resolution (optimized for embedded systems)
- GPU accelerated training
- Improved accuracy over YOLOv8 (+2-3% mAP)

## Requirements

### System Dependencies
```bash
# ROS 2 Jazzy
sudo apt install ros-jazzy-rclpy ros-jazzy-sensor-msgs ros-jazzy-cv-bridge

# PX4 SITL (Software-In-The-Loop)
# Follow: https://docs.px4.io/main/en/dev_setup/dev_env_linux_ubuntu.html

# Gazebo Harmonic
sudo apt install gz-harmonic

# Git LFS
sudo apt install git-lfs
git lfs install
```

### Python Dependencies
```bash
pip install -r requirements.txt
```

## Installation

```bash
# Clone repository
git clone https://github.com/dongnyeok-s/drone-marker-detection.git
cd drone-marker-detection

# Pull Git LFS files (textures and datasets)
git lfs pull

# Install Python dependencies
pip install -r requirements.txt
```

## Usage

### 1. Training YOLOv11 Model

```bash
# Basic training (100 epochs, YOLOv11 nano)
python scripts/training/train_yolo.py

# Use larger model for better accuracy
python scripts/training/train_yolo.py --model yolo11s.pt --epochs 150

# Custom training
python scripts/training/train_yolo.py --epochs 150 --batch 32 --imgsz 320

# CPU-only training
python scripts/training/train_yolo.py --device -1
```

**Expected Results**:
- Training time: ~35 minutes (GPU) / ~3.5 hours (CPU)
- mAP50: 0.97+ (improved from v8's 0.95)
- Model size: ~6.5 MB (yolo11n.pt)

### 2. Running Drone Simulation

```bash
# Terminal 1: Start PX4 SITL
cd ~/PX4-Autopilot
make px4_sitl gz_x500_vision

# Terminal 2: Start Micro XRCE-DDS Agent
MicroXRCEAgent udp4 -p 8888

# Terminal 3: Run ROS 2 node
cd drone-marker-detection
source ~/ros2_ws/install/setup.bash
ros2 run drone_control go_to_marker
```

### 3. Data Collection (Optional)

```bash
# Collect new dataset (requires Gazebo + PX4 running)
python scripts/data_collection/collect_marker_dataset.py

# Improve dataset quality
python scripts/data_collection/improve_dataset.py
```

## Dataset Details

### Collection Parameters
- **Altitudes**: 9 levels (1m to 5m)
- **Distances**: 6 radii (0.0m to 0.6m from marker center)
- **Angles**: 8 directions (0° to 315°)
- **Sun angles**: 6 lighting conditions
- **Captures per waypoint**: 2-3 images

### Preprocessing
- Red marker pixel detection (HSV color space)
- Seamless texture synthesis (random crop, no tiling)
- Tight bounding boxes (pixel-perfect)
- Background-only images (25% of dataset)

### Annotation Format
YOLO format (normalized):
```
0 x_center y_center width height
```

Example:
```
0 0.523438 0.487500 0.084375 0.112500
```

## Model Performance

| Metric | YOLOv11n |
|--------|----------|
| mAP50 | 0.97+ |
| mAP50-95 | 0.82+ |
| Inference Speed | ~28 FPS (GPU) |
| Model Size | 6.5 MB |

## ROS 2 Package Build

```bash
cd ros2_ws
colcon build --packages-select drone_control
source install/setup.bash
```

## Configuration

### Camera Parameters
Edit [collect_marker_dataset.py:130-135](scripts/data_collection/collect_marker_dataset.py#L130-L135):
```python
self.fx = 277.1    # Focal length X
self.fy = 277.1    # Focal length Y
self.cx = 160.0    # Principal point X
self.cy = 120.0    # Principal point Y
```

### Marker Position
Edit [collect_marker_dataset.py:96](scripts/data_collection/collect_marker_dataset.py#L96):
```python
self.MARKER_POSITION = (3.0, 3.0, 0.0)  # NED coordinates
```

## Troubleshooting

### Git LFS Bandwidth Limit
- GitHub Free: 1 GB/month bandwidth
- If exceeded, download LFS files manually or upgrade to GitHub Pro

### PX4 Offboard Mode Not Working
```bash
# Manual commands in PX4 console
commander arm -f
commander takeoff
commander mode offboard
```

### Camera Topic Not Found
```bash
# Check available topics
ros2 topic list | grep image

# Verify ros-gz-bridge is running
ps aux | grep ros_gz_bridge
```

## License

MIT License

## Acknowledgments

- PX4 Autopilot: https://px4.io/
- YOLOv11 (Ultralytics): https://github.com/ultralytics/ultralytics
- ROS 2: https://docs.ros.org/

## Contact

For questions or issues, please open an issue on GitHub.
