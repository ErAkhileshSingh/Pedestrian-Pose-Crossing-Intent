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

print("🚀 Starting Pedestrian-Aware Navigation System (AV Planner)...")

# -----------------------------
# MODELS
# -----------------------------
yolo_model = YOLO("best_pose_model_fast.pt")
# yolo_model = YOLO(r"C:\Users\91941\Downloads\Yovov8nKitti.pt")
tracker = DeepSort(max_age=30, n_init=1, max_iou_distance=0.9)

# Load LSTM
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
    print("✅ LSTM Loaded.")
except Exception as e:
    print("⚠️ LSTM load error:", e)
    lstm_model = None

# load scalers
scalers = None
if lstm_model:
    try:
        scalers = load_scalers("prediction/prediction_best.pt.scalers.pkl")
        print("✅ Scalers loaded.")
    except Exception as e:
        print("⚠️ Scalers missing:", e)

# planner
planner = SafetyPlanner(safe_distance=120)

# memory
track_memory = defaultdict(lambda: deque(maxlen=25))
area_history = defaultdict(lambda: deque(maxlen=10))

# -----------------------------
# Ego vehicle simple model
# -----------------------------
class EgoVehicle:
    def __init__(self, max_speed=8.0):
        self.speed = 6.0           # initial pixel/frame (abstract)
        self.max_speed = max_speed
        self.min_speed = 0.0
        self.acc = 0.0
        self.pos = np.array([0.0, 0.0])  # not used for full dynamics here
        self.steer = 0.0

    def update_speed(self, target_speed, dt=1.0):
        # simple acceleration limit
        max_acc = 0.8  # pixel/frame^2
        desired_acc = (target_speed - self.speed) / dt
        desired_acc = np.clip(desired_acc, -max_acc, max_acc)
        self.speed += desired_acc * dt
        # clamp
        self.speed = float(np.clip(self.speed, self.min_speed, self.max_speed))

ego = EgoVehicle()

# -----------------------------
# Video input
# -----------------------------
print("\n" + "="*50)
print("Choose input source:")
print("1. Video file")
print("2. Webcam")
print("="*50)
choice = input("Enter your choice (1/2): ").strip()

source_path = None
is_webcam = False

if choice == "1":
    # Video file - use file picker
    try:
        from tkinter import filedialog, Tk
        root = Tk()
        root.withdraw()
        source_path = filedialog.askopenfilename(
            title="Select a video file",
            filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv"), ("All files", "*.*")]
        )
        if not source_path:
            print("\u274C No video file selected. Exiting.")
            exit()
        print(f"\u2705 Selected video: {source_path}")
    except ImportError:
        print("⚠️ tkinter not available. Please enter the video path manually:")
        source_path = input("Enter video path: ").strip()
        if not source_path or not os.path.exists(source_path):
            print("\u274C Invalid or non-existent video path. Exiting.")
            exit()

elif choice == "2":
    # Webcam
    is_webcam = True
    try:
        camera_index = int(input("Enter camera index (e.g., 0 for default, 1 for external): "))
        source_path = camera_index
        print(f"\u2705 Using camera index: {camera_index}")
    except ValueError:
        print("⚠️ Invalid input. Using default camera (0).")
        source_path = 0
else:
    print("\u274C Invalid choice. Exiting.")
    exit()

cap = cv2.VideoCapture(source_path)
if not cap.isOpened():
    print(f"❌ Error: Could not open source: {source_path}")
    exit()

os.makedirs("results/detection_output", exist_ok=True)
timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
video_path = f"results/detection_output/output_{timestamp}.mp4"
fps = cap.get(cv2.CAP_PROP_FPS) or 30
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(video_path, fourcc, fps, (width, height))

try:
    cv2.namedWindow("AV Navigation", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("AV Navigation", 1280, 720)
    gui_enabled = True
except:
    gui_enabled = False

print("🎥 Running... Press Q to quit.")

frame_id = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame_id += 1

    results = yolo_model(frame, conf=0.3)[0]
    detections = []
    for box in results.boxes:
        x1, y1, x2, y2 = box.xyxy[0]
        conf = float(box.conf[0])
        cls = int(box.cls[0])
        if cls == 0:
            detections.append(([x1, y1, x2 - x1, y2 - y1], conf, "person"))

    tracks = tracker.update_tracks(detections, frame=frame)
    brake_cmd = False
    target_speed = ego.max_speed  # default target

    for t in tracks:
        if not t.is_confirmed():
            continue
        x, y, w, h = t.to_ltwh()
        track_id = t.track_id
        cx, cy = x + w/2, y + h/2
        current_area = w*h

        track_memory[track_id].append([cx, cy])
        area_history[track_id].append(current_area)

        # LSTM multi-step prediction
        pred_future = None
        if lstm_model and scalers and len(track_memory[track_id]) >= 25:
            past_seq = np.array(track_memory[track_id], dtype=np.float32)
            vel = np.vstack([[0,0], past_seq[1:] - past_seq[:-1]])
            feats = np.hstack([past_seq, vel])
            feats_norm = scalers["X"].transform(feats)
            input_tensor = torch.tensor(feats_norm, dtype=torch.float32).reshape(1, 25, 4)
            with torch.no_grad():
                pred_norm = lstm_model(input_tensor).numpy().reshape(-1, 2)
            pred_future = scalers["y"].inverse_transform(pred_norm)  # (pred_len, 2)
            # draw predicted path
            for (fx, fy) in pred_future:
                cv2.circle(frame, (int(fx), int(fy)), 3, (0,0,255), -1)

        # compute risk
        risk = planner.compute_risk(
            past_points=list(track_memory[track_id]),
            predicted_points=pred_future
        )

        # backup bounding-box growth check (keep but less aggressive)
        if len(area_history[track_id]) >= 5:
            oldest = area_history[track_id][0]
            if current_area > oldest * 1.20:
                risk = "STOP"

        # decide vehicle-level commands from risk
        if risk == "STOP":
            target_speed = 0.0
            brake_cmd = True
        elif risk == "SLOW":
            # slow down to conservative speed
            target_speed = min(target_speed, 2.5)
        elif risk == "CAUTION":
            # maintain cautious speed
            target_speed = min(target_speed, 4.5)
        else:
            # safe: target is max
            target_speed = ego.max_speed

        # draw bounding box and labels
        color = (0,255,0)
        if risk == "STOP": color = (0,0,255)
        elif risk == "SLOW": color = (0,165,255)
        elif risk == "CAUTION": color = (255,255,0)

        cv2.rectangle(frame, (int(x), int(y)), (int(x+w), int(y+h)), color, 2)
        cv2.putText(frame, f"ID:{track_id}", (int(x), int(y-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        cv2.putText(frame, risk, (int(x), int(y-30)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    # Update ego speed using controller
    ego.update_speed(target_speed, dt=1.0)

    # Display ego status overlay
    status_col = (0,0,255) if brake_cmd else (0,255,0)
    cv2.putText(frame, f"Ego Speed: {ego.speed:.2f}", (20,50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, status_col, 3)
    cv2.putText(frame, f"Target: {target_speed:.2f}", (20,90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

    # Show final STOP label if brake_cmd
    label = "STOPPING" if brake_cmd else ("MOVING" if ego.speed>0.1 else "IDLE")
    cv2.putText(frame, label, (20,140), cv2.FONT_HERSHEY_SIMPLEX, 1.5, status_col, 3)

    out.write(frame)
    if gui_enabled:
        cv2.imshow("AV Navigation", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
out.release()
if gui_enabled:
    cv2.destroyAllWindows()
print("✅ Completed. Output saved at:", video_path)
