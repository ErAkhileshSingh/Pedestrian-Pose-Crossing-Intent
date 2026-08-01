"""
Enhanced ADAS (Advanced Driver Assistance System) with Pose Estimation
Provides real-time driving recommendations based on:
- YOLO-Pose: Pedestrian detection with 17 keypoints
- DeepSORT: Multi-object tracking
- LSTM: Trajectory prediction
- Pose Analysis: Orientation + Crossing intent
- Safety Planner: Risk assessment
"""

import cv2
import torch
import numpy as np
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
from prediction.model_lstm import TrajectoryLSTM
from planner.safety_planner import SafetyPlanner
from collections import defaultdict, deque
from prediction.data_preprocessing import load_scalers
import os
from datetime import datetime
import math

print("🚀 Starting Enhanced ADAS with Pose-Based Recommendations...")

# =============================
# MODELS
# =============================

# YOLOv8-Pose Model
try:
    if os.path.exists("best_pose_model_fast.pt"):
        yolo_model = YOLO("best_pose_model_fast.pt")
        print("✅ Loaded custom best_pose_model_fast.pt")
    else:
        # yolo_model = YOLO("yolov8n-pose.pt")
        # print("✅ Loaded YOLOv8n-pose (will auto-download if needed)")
        print("❌ best_pose_model_fast.pt not found")
except Exception as e:
    print(f"❌ YOLO-Pose load error: {e}")
    exit(1)

# DeepSORT Tracker
tracker = DeepSort(max_age=30, n_init=1, max_iou_distance=0.9)
print("✅ DeepSORT tracker initialized")

# LSTM Trajectory Predictor
lstm_model = None
try:
    ckpt = torch.load("prediction/prediction_best.pt", map_location="cpu")
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        args = ckpt.get("args", {}) or {}
        lstm_model = TrajectoryLSTM(
            input_size=args.get("input_size", 4),
            hidden_size=args.get("hidden_size", 128),
            num_layers=args.get("num_layers", 2),
            pred_len=args.get("pred_len", 5),
            bidirectional=args.get("bidirectional", True),
            dropout=args.get("dropout", 0.2),
            fc_hidden=args.get("fc_hidden", 64),
        )
        lstm_model.load_state_dict(ckpt["model_state_dict"])
    else:
        lstm_model = TrajectoryLSTM()
        lstm_model.load_state_dict(ckpt)
    lstm_model.eval()
    print("✅ LSTM Trajectory Predictor loaded")
except Exception as e:
    print(f"⚠️ LSTM not available: {e}")
    lstm_model = None

# Load scalers for LSTM
scalers = None
if lstm_model:
    try:
        scalers = load_scalers("prediction/prediction_best.pt.scalers.pkl")
        print("✅ Scalers loaded")
    except Exception as e:
        print(f"⚠️ Scalers missing: {e}")

# Safety Planner
planner = SafetyPlanner(safe_distance=120)
print("✅ Safety Planner initialized")

# =============================
# MEMORY & TRACKING
# =============================
track_memory = defaultdict(lambda: deque(maxlen=25))
area_history = defaultdict(lambda: deque(maxlen=10))
pose_history = defaultdict(lambda: deque(maxlen=10))  # NEW: Store pose data

# =============================
# POSE ANALYSIS FUNCTIONS
# =============================

def calculate_orientation(keypoints):
    """Calculate pedestrian orientation from shoulder keypoints"""
    if len(keypoints) > 6:
        left_shoulder = keypoints[5][:2]
        right_shoulder = keypoints[6][:2]
        
        if left_shoulder[0] > 0 and right_shoulder[0] > 0:
            dx = right_shoulder[0] - left_shoulder[0]
            dy = right_shoulder[1] - left_shoulder[1]
            angle = math.degrees(math.atan2(dy, dx))
            
            # Determine facing direction
            if -45 <= angle <= 45:
                return "FRONT", angle, (0, 0, 255)  # Red - High risk
            elif 45 < angle <= 135:
                return "RIGHT", angle, (255, 165, 0)  # Orange - Medium risk
            elif -135 <= angle < -45:
                return "LEFT", angle, (255, 165, 0)  # Orange - Medium risk
            else:
                return "BACK", angle, (0, 255, 255)  # Yellow - Low risk
    
    return "UNKNOWN", 0, (128, 128, 128)

def analyze_posture(keypoints):
    """Analyze pedestrian posture"""
    if len(keypoints) < 17:
        return "INCOMPLETE", (128, 128, 128)
    
    # Get key points
    nose = keypoints[0][:2]
    left_hip = keypoints[11][:2]
    right_hip = keypoints[12][:2]
    left_ankle = keypoints[15][:2]
    right_ankle = keypoints[16][:2]
    
    # Check if keypoints are valid
    valid_points = all([
        nose[0] > 0, left_hip[0] > 0, right_hip[0] > 0,
        left_ankle[0] > 0, right_ankle[0] > 0
    ])
    
    if not valid_points:
        return "PARTIAL", (200, 200, 0)
    
    # Calculate body vertical alignment
    hip_y = (left_hip[1] + right_hip[1]) / 2
    ankle_y = (left_ankle[1] + right_ankle[1]) / 2
    
    # Normal standing/walking
    if ankle_y > hip_y:
        return "STANDING", (0, 255, 0)
    else:
        return "UNUSUAL", (0, 0, 255)

def estimate_crossing_intent(orientation, orientation_history, velocity):
    """
    Estimate if pedestrian intends to cross based on:
    - Orientation (front-facing = higher intent)
    - Orientation change (turning toward road)
    - Velocity toward camera
    """
    intent_score = 0
    
    # Orientation factor
    if orientation == "FRONT":
        intent_score += 40
    elif orientation in ["LEFT", "RIGHT"]:
        intent_score += 20
    
    # Orientation change (turning toward camera)
    if len(orientation_history) >= 3:
        recent_orientations = list(orientation_history)[-3:]
        if recent_orientations[-1] == "FRONT" and recent_orientations[0] != "FRONT":
            intent_score += 30  # Turned to face camera
    
    # Velocity toward camera (y-axis movement)
    if velocity is not None and len(velocity) > 0:
        vy = velocity[-1][1] if len(velocity[-1]) > 1 else 0
        if vy > 2:  # Moving downward (toward camera)
            intent_score += 30
    
    # Classify intent
    if intent_score >= 70:
        return "HIGH_INTENT", (0, 0, 255)  # Red
    elif intent_score >= 40:
        return "MEDIUM_INTENT", (0, 165, 255)  # Orange
    else:
        return "LOW_INTENT", (0, 255, 0)  # Green
    
    return "UNKNOWN", (128, 128, 128)

# =============================
# RECOMMENDATION SYSTEM (ADAS)
# =============================
def get_recommendation(risk, crossing_intent):
    """
    Provide driving recommendation based on risk and crossing intent
    Returns: (recommendation_text, urgency_level, color)
    """
    if risk == "STOP":
        return "STOP NOW!", "CRITICAL", (0, 0, 255)
    elif risk == "SLOW":
        if crossing_intent == "HIGH_INTENT":
            return "SLOW DOWN - Pedestrian may cross", "HIGH", (0, 100, 255)
        else:
            return "SLOW DOWN", "HIGH", (0, 165, 255)
    elif risk == "CAUTION":
        if crossing_intent == "HIGH_INTENT":
            return "BE READY TO STOP", "MEDIUM", (0, 200, 255)
        else:
            return "STAY ALERT", "MEDIUM", (255, 255, 0)
    else:
        return "SAFE TO PROCEED", "LOW", (0, 255, 0)

# =============================
# VIDEO INPUT
# =============================
print("\n" + "="*50)
print("Choose input source:")
print("1. Video file")
print("2. Webcam")
print("="*50)
choice = input("Enter your choice (1/2): ").strip()

source_path = None
is_webcam = False

if choice == "1":
    try:
        from tkinter import filedialog, Tk
        root = Tk()
        root.withdraw()
        source_path = filedialog.askopenfilename(
            title="Select a video file",
            filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv"), ("All files", "*.*")]
        )
        if not source_path:
            print("❌ No video file selected. Exiting.")
            exit()
        print(f"✅ Selected video: {source_path}")
    except ImportError:
        print("⚠️ tkinter not available. Please enter the video path manually:")
        source_path = input("Enter video path: ").strip()
        if not source_path or not os.path.exists(source_path):
            print("❌ Invalid or non-existent video path. Exiting.")
            exit()

elif choice == "2":
    is_webcam = True
    try:
        camera_index = int(input("Enter camera index (e.g., 0 for default, 1 for external): "))
        source_path = camera_index
        print(f"✅ Using camera index: {camera_index}")
    except ValueError:
        print("⚠️ Invalid input. Using default camera (0).")
        source_path = 0
else:
    print("❌ Invalid choice. Exiting.")
    exit()

cap = cv2.VideoCapture(source_path)
if not cap.isOpened():
    print(f"❌ Error: Could not open source: {source_path}")
    exit()

# Setup output
os.makedirs("results/adas_recommendations", exist_ok=True)
timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
video_path = f"results/adas_recommendations/adas_{timestamp}.mp4"
fps = cap.get(cv2.CAP_PROP_FPS) or 30
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(video_path, fourcc, fps, (width, height))

try:
    cv2.namedWindow("ADAS - Driver Recommendations", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("ADAS - Driver Recommendations", 1280, 720)
    gui_enabled = True
except:
    gui_enabled = False

print("🎥 Running ADAS Recommendation System... Press Q to quit.")

# =============================
# MAIN LOOP
# =============================

# COCO skeleton connections
skeleton = [
    [16, 14], [14, 12], [17, 15], [15, 13], [12, 13],  # Legs
    [6, 12], [7, 13], [6, 7],  # Torso
    [6, 8], [7, 9], [8, 10], [9, 11],  # Arms
    [2, 3], [1, 2], [1, 3], [2, 4], [3, 5], [4, 6], [5, 7]  # Head
]

frame_id = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame_id += 1

    # Run YOLO-Pose detection
    results = yolo_model(frame, conf=0.3)[0]
    
    # Prepare detections for DeepSORT
    detections = []
    pose_data = {}  # Store pose keypoints by detection index
    
    if results.boxes is not None and len(results.boxes) > 0:
        for idx, box in enumerate(results.boxes):
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            conf = float(box.conf[0])
            detections.append(([x1, y1, x2 - x1, y2 - y1], conf, "person"))
            
            # Store pose keypoints if available
            if results.keypoints is not None and idx < len(results.keypoints):
                kpts = results.keypoints[idx].xy[0].cpu().numpy()
                pose_data[idx] = kpts

    # Update tracker
    tracks = tracker.update_tracks(detections, frame=frame)
    
    # Track highest urgency recommendation
    highest_urgency = "LOW"
    critical_recommendation = None

    # Process each track
    for track_idx, t in enumerate(tracks):
        if not t.is_confirmed():
            continue
            
        x, y, w, h = t.to_ltwh()
        track_id = t.track_id
        cx, cy = x + w/2, y + h/2
        current_area = w * h

        # Update tracking memory
        track_memory[track_id].append([cx, cy])
        area_history[track_id].append(current_area)

        # =============================
        # POSE ANALYSIS (NEW)
        # =============================
        orientation = "UNKNOWN"
        orientation_angle = 0
        orient_color = (128, 128, 128)
        posture = "UNKNOWN"
        posture_color = (128, 128, 128)
        crossing_intent = "UNKNOWN"
        intent_color = (128, 128, 128)
        
        # Get pose keypoints for this track
        if track_idx in pose_data:
            kpts = pose_data[track_idx]
            
            # Calculate orientation
            orientation, orientation_angle, orient_color = calculate_orientation(kpts)
            
            # Analyze posture
            posture, posture_color = analyze_posture(kpts)
            
            # Store pose history
            pose_history[track_id].append({
                'orientation': orientation,
                'angle': orientation_angle,
                'posture': posture
            })
            
            # Estimate crossing intent
            orientation_hist = [p['orientation'] for p in pose_history[track_id]]
            velocity = list(track_memory[track_id])
            crossing_intent, intent_color = estimate_crossing_intent(
                orientation, orientation_hist, velocity
            )
            
            # Draw skeleton
            for connection in skeleton:
                pt1_idx, pt2_idx = connection[0] - 1, connection[1] - 1
                if pt1_idx < len(kpts) and pt2_idx < len(kpts):
                    pt1 = tuple(map(int, kpts[pt1_idx]))
                    pt2 = tuple(map(int, kpts[pt2_idx]))
                    
                    if pt1[0] > 0 and pt1[1] > 0 and pt2[0] > 0 and pt2[1] > 0:
                        cv2.line(frame, pt1, pt2, (255, 0, 255), 2)
            
            # Draw keypoints
            for kpt in kpts:
                x_kpt, y_kpt = int(kpt[0]), int(kpt[1])
                if x_kpt > 0 and y_kpt > 0:
                    cv2.circle(frame, (x_kpt, y_kpt), 3, (0, 255, 0), -1)

        # =============================
        # LSTM TRAJECTORY PREDICTION
        # =============================
        pred_future = None
        if lstm_model and scalers and len(track_memory[track_id]) >= 25:
            past_seq = np.array(track_memory[track_id], dtype=np.float32)
            vel = np.vstack([[0, 0], past_seq[1:] - past_seq[:-1]])
            feats = np.hstack([past_seq, vel])
            feats_norm = scalers["X"].transform(feats)
            input_tensor = torch.tensor(feats_norm, dtype=torch.float32).reshape(1, 25, 4)
            
            with torch.no_grad():
                pred_norm = lstm_model(input_tensor).numpy().reshape(-1, 2)
            pred_future = scalers["y"].inverse_transform(pred_norm)
            
            # Draw predicted trajectory
            for (fx, fy) in pred_future:
                cv2.circle(frame, (int(fx), int(fy)), 3, (0, 0, 255), -1)

        # =============================
        # RISK ASSESSMENT (Enhanced with Pose)
        # =============================
        risk = planner.compute_risk(
            past_points=list(track_memory[track_id]),
            predicted_points=pred_future
        )

        # ENHANCE RISK with pose-based crossing intent
        if crossing_intent == "HIGH_INTENT":
            if risk == "SAFE":
                risk = "CAUTION"
            elif risk == "CAUTION":
                risk = "SLOW"
        elif crossing_intent == "MEDIUM_INTENT":
            if risk == "SAFE":
                risk = "CAUTION"

        # Bounding box growth check
        if len(area_history[track_id]) >= 5:
            oldest = area_history[track_id][0]
            if current_area > oldest * 1.20:
                risk = "STOP"

        # =============================
        # RECOMMENDATION GENERATION
        # =============================
        recommendation, urgency, rec_color = get_recommendation(risk, crossing_intent)
        
        # Track most critical recommendation
        urgency_priority = {"CRITICAL": 4, "HIGH": 3, "MEDIUM": 2, "LOW": 1}
        if urgency_priority.get(urgency, 0) > urgency_priority.get(highest_urgency, 0):
            highest_urgency = urgency
            critical_recommendation = recommendation

        # =============================
        # VISUALIZATION
        # =============================
        # Risk color
        color = (0, 255, 0)
        if risk == "STOP":
            color = (0, 0, 255)
        elif risk == "SLOW":
            color = (0, 165, 255)
        elif risk == "CAUTION":
            color = (255, 255, 0)

        # Draw bounding box
        cv2.rectangle(frame, (int(x), int(y)), (int(x+w), int(y+h)), color, 2)
        
        # Draw labels
        label_y = int(y) - 70
        cv2.putText(frame, f"ID:{track_id}", (int(x), label_y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        label_y += 15
        cv2.putText(frame, f"Risk: {risk}", (int(x), label_y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        label_y += 15
        cv2.putText(frame, f"Orient: {orientation}", (int(x), label_y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, orient_color, 1)
        
        label_y += 15
        cv2.putText(frame, f"Intent: {crossing_intent}", (int(x), label_y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, intent_color, 1)
        
        # Draw recommendation for this pedestrian
        label_y += 15
        cv2.putText(frame, recommendation, (int(x), label_y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, rec_color, 2)

    # =============================
    # DRIVER RECOMMENDATION DISPLAY
    # =============================
    
    # Display overall recommendation
    if critical_recommendation:
        rec_text = critical_recommendation
        if highest_urgency == "CRITICAL":
            rec_color = (0, 0, 255)  # Red
        elif highest_urgency == "HIGH":
            rec_color = (0, 165, 255)  # Orange
        elif highest_urgency == "MEDIUM":
            rec_color = (255, 255, 0)  # Yellow
        else:
            rec_color = (0, 255, 0)  # Green
    else:
        rec_text = "SAFE TO PROCEED"
        rec_color = (0, 255, 0)
    
    # Draw recommendation box background
    box_height = 80
    cv2.rectangle(frame, (10, 10), (width-10, box_height), (0, 0, 0), -1)
    cv2.rectangle(frame, (10, 10), (width-10, box_height), rec_color, 3)
    
    # Draw recommendation text
    cv2.putText(frame, "DRIVER RECOMMENDATION:", (20, 35),
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(frame, rec_text, (20, 65),
               cv2.FONT_HERSHEY_SIMPLEX, 1.0, rec_color, 3)
    
    # Legend
    legend_y = height - 60
    cv2.putText(frame, "Intent: RED=High | ORANGE=Med | GREEN=Low", (20, legend_y),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    legend_y += 20
    cv2.putText(frame, "Recommendation: RED=Stop | ORANGE=Slow | YELLOW=Caution | GREEN=Safe", (20, legend_y),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    # Write and display
    out.write(frame)
    if gui_enabled:
        cv2.imshow("ADAS - Driver Recommendations", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

# Cleanup
cap.release()
out.release()
if gui_enabled:
    cv2.destroyAllWindows()

print("✅ Completed. Output saved at:", video_path)
print("\n" + "="*50)
print("SYSTEM FEATURES:")
print("✅ YOLOv8-Pose: 17 keypoint detection")
print("✅ DeepSORT: Multi-object tracking")
print("✅ LSTM: Trajectory prediction")
print("✅ Pose Analysis: Orientation + Posture")
print("✅ Crossing Intent: Pose-based prediction")
print("✅ Safety Planner: Risk assessment")
print("✅ Driver Assistance: Real-time recommendations")
print("="*50)
