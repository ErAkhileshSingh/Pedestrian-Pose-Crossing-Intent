# 🧍 Pedestrian Pose Estimation & Crossing Intent Analytics for Autonomous Navigation

[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![YOLOv8-Pose](https://img.shields.io/badge/YOLOv8--Pose-00FFFFFF?style=for-the-badge&logo=ultralytics&logoColor=black)](https://docs.ultralytics.com/)
[![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)
[![DeepSORT](https://img.shields.io/badge/DeepSORT-Tracking-FF6F00?style=for-the-badge)](https://github.com/nwojke/deep_sort)

> **A vision-based Autonomous Driving safety pipeline combining 17-Keypoint Pose Estimation, Pedestrian Orientation Tracking, Crossing Intent Scoring, DeepSORT Tracking, and LSTM Trajectory Forecasting to enable proactive collision avoidance.**

---

## 🚗 System Overview

Traditional autonomous driving systems often rely solely on bounding-box proximity to trigger braking. This system goes a step further by **understanding human posture and intent**. By extracting 17 body keypoints in real time, the system evaluates:
1. **Pedestrian Orientation**: Is the person facing toward the vehicle, walking parallel, or turned away?
2. **Head Gaze & Body Movement**: Is the person looking at oncoming traffic or turning toward the roadway?
3. **Crossing Intent**: Fuses orientation dynamics, velocity vectors, and bounding-box expansion into a continuous **Crossing Intent Score (0–100)**.
4. **Proactive Braking**: Throttles or stops the ego vehicle *before* the pedestrian enters the drive lane if high intent is detected.

---

## 🎯 Key Features

### 1. 17-Keypoint Body Pose Estimation
Utilizes **YOLOv8-Pose** to track 17 COCO body joints per person:
* **Head**: Nose, Left/Right Eyes, Left/Right Ears
* **Upper Body**: Left/Right Shoulders, Left/Right Elbows, Left/Right Wrists
* **Lower Body**: Left/Right Hips, Left/Right Knees, Left/Right Ankles

### 2. Pedestrian Orientation Classification
Determines real-time facing direction relative to the approaching ego-vehicle:
* 🔴 **FRONT (High Risk)**: Pedestrian is directly facing the camera/vehicle.
* 🟠 **SIDE (Medium Risk)**: Pedestrian is profile-facing (left or right), indicating movement parallel or perpendicular to the lane.
* 🟡 **BACK (Low Risk)**: Pedestrian is facing away from the vehicle.

### 3. Crossing Intent Scoring Engine
Calculates a weighted **Intent Score (0–100)** based on 3 primary indicators:
* **Current Facing Angle**: Frontal orientation yields higher baseline intent.
* **Angular Turn Rate**: Rapid rotation toward the road indicates sudden crossing intention.
* **Approach Velocity**: Movement toward the vehicle's path increases intent score.

| Intent Level | Score Range | Meaning | System Reaction |
| :--- | :--- | :--- | :--- |
| 🔴 **HIGH_INTENT** | $\ge 70$ | Pedestrian actively preparing to cross | Immediate vehicle deceleration / prepare stop |
| 🟠 **MEDIUM_INTENT** | $40 - 69$ | Potential crossing trajectory | Reduce speed to Caution margin |
| 🟢 **LOW_INTENT** | $< 40$ | Unlikely to enter road | Maintain cruising speed |

### 4. Risk Assessment & Ego Vehicle Control
Combines intent score with **LSTM Trajectory Prediction (5-step lookahead)** and **DeepSORT ID Tracking** to adjust vehicle dynamics:

| Risk Level | Target Speed | Description |
| :--- | :--- | :--- |
| 🔴 **STOP** | `0.0` units | Immediate stop required (imminent collision risk or HIGH_INTENT close by) |
| 🟠 **SLOW** | `2.5` units | Moderate braking (MEDIUM_INTENT or approaching trajectory) |
| 🟡 **CAUTION** | `4.5` units | Mild speed reduction (pedestrian on sidewalk with low/medium intent) |
| 🟢 **SAFE** | `8.0` units | Full cruising speed (clear path / low risk) |

---

## 📊 System Architecture

```text
┌─────────────────────────────────────────────────────────┐
│                    VIDEO INPUT                          │
│              (Camera / Video File / Webcam)             │
└────────────────────┬────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────┐
│              YOLOv8-POSE DETECTION                      │
│         • Bounding Boxes                                │
│         • 17 Keypoints per person                       │
└────────────────────┬────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────┐
│              DEEPSORT TRACKING                          │
│         • Unique Persistent Track IDs                   │
│         • Spatial-Temporal Association                  │
└────────────────────┬────────────────────────────────────┘
                     │
         ┌───────────┴───────────┐
         │                       │
         ▼                       ▼
┌──────────────────┐   ┌──────────────────────┐
│  POSE ANALYZER   │   │  LSTM PREDICTION     │
│  • Orientation   │   │  • 5-step lookahead  │
│  • Body Posture  │   │  • Motion history    │
│  • Intent Score  │   │    (25 frames)       │
└────────┬─────────┘   └──────────┬───────────┘
         │                        │
         └────────────┬───────────┘
                      │
                      ▼
         ┌────────────────────────┐
         │     SAFETY PLANNER     │
         │   • Intent + TTC Fusion│
         │   • Risk Evaluation    │
         └────────┬───────────────┘
                  │
                  ▼
         ┌────────────────────────┐
         │   EGO VEHICLE CONTROL  │
         │   • Dynamic Throttling │
         │   • Real-Time Overlay  │
         └────────────────────────┘
```

---

## 📂 Repository Structure

```text
.
├── enhanced_av_system.py        # 🚀 Main pipeline: Pose + Intent + DeepSORT + LSTM + Control
├── pedestrian_pose_detection.py # 🧍 Standalone Pose & Orientation visualization script
├── onlypedestrian.py            # 🔍 Standalone Bounding-Box detection baseline
├── main.py                      # Basic pipeline runner
├── run.py                       # CLI execution script
├── run2.py                      # Core detection pipeline
│
├── perception/                  # YOLO models & DeepSORT tracking modules
│   ├── detection_yolov8.py      # Detection wrapper
│   └── tracking_deepsort.py     # Tracking & CSV generator
│
├── planner/                     # Safety Planner & Vehicle Control
│   └── safety_planner.py        # Risk rules & TTC logic
│
├── prediction/                  # LSTM trajectory forecasting models
│   ├── model_lstm.py            # PyTorch LSTM architecture
│   ├── train_lstm.py            # Trajectory training script
│   └── predict_lstm.py          # Prediction visualizer
│
├── notebooks/                   # Jupyter notebooks for model exploration
├── docs/                        # Detailed documentation & guides
│   ├── ENHANCED_AV_README.md
│   ├── POSE_DETECTION_README.md
│   ├── QUICK_START.md
│   └── RESEARCH.md
│
├── .gitignore                   # Excludes heavy weights & temporary artifacts
└── README.md                    # Main Project Overview
```

---

## ⚡ Quick Start Guide

### 1. Prerequisites & Installation
Ensure you have Python 3.10+ installed. Install the required dependencies:

```bash
pip install opencv-python torch ultralytics deep-sort-realtime numpy scikit-learn
```

### 2. Run Full Enhanced AV System
Launch the complete pipeline with Pose Intent Analysis + LSTM + Vehicle Control:

```bash
python enhanced_av_system.py
```

When prompted:
1. Select **`1`** for Video File or **`2`** for Live Webcam.
2. The output video with live overlay will be rendered and saved under `results/av_pose_output/`.

### 3. Run Pose Detection Only
To test lightweight pose keypoint extraction and orientation classification:

```bash
python pedestrian_pose_detection.py
```

---

## 🔬 Key Algorithms

### Orientation Vector Math
The facing direction is derived from shoulder and hip keypoint vectors relative to the ego-vehicle position:

$$\vec{v}_{\text{shoulder}} = \mathbf{P}_{\text{right\_shoulder}} - \mathbf{P}_{\text{left\_shoulder}}$$

$$\vec{v}_{\text{facing}} = \begin{pmatrix} -v_y \\ v_x \end{pmatrix}$$

By calculating the cosine similarity between $\vec{v}_{\text{facing}}$ and the direction vector to the camera bottom center $\vec{v}_{\text{vehicle}}$, the orientation state (*FRONT*, *SIDE*, *BACK*) is accurately assigned.

---

## 📦 Model Weights & Data

* **`yolov8n-pose.pt`**: Automatically downloads on the first run via `ultralytics`.
* **Custom Models**: Larger model checkpoints can be downloaded from our [Google Drive Repository](https://drive.google.com/drive/folders/1NaMs1OjLCVguRCruh2--RlYEVeUTYZIp?usp=sharing).

---

## 📜 License & Citation

Distributed under the MIT License. Feel free to use and expand upon this project for research and autonomous driving applications.
