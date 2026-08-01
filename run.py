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

# -------------------------------
# INITIALIZATION
# -------------------------------

print("\U0001F680 Starting Pedestrian-Aware Navigation System...")

# Load YOLOv8 model for pedestrian detection
yolo_model = YOLO("perception/PedestrianModel.pt")

# Initialize DeepSORT tracker
tracker = DeepSort(max_age=30, n_init=1, max_iou_distance=0.9)

# Load LSTM model for pedestrian path prediction
lstm_model = None
try:
    ckpt = torch.load(r"perception\PedestrianModel.pt", map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state = ckpt["model_state_dict"]
        args = ckpt.get("args", {}) or {}
        lstm_model = TrajectoryLSTM(input_size=args.get('input_size', 4),
                                     hidden_size=args.get('hidden_size', 128),
                                     num_layers=args.get('num_layers', 2),
                                     pred_len=args.get('pred_len', 5),
                                     bidirectional=args.get('bidirectional', True),
                                     dropout=args.get('dropout', 0.2),
                                     fc_hidden=args.get('fc_hidden', 64))
    else:
        lstm_model = TrajectoryLSTM()
    lstm_model.load_state_dict(state if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt)
    lstm_model.eval()
    print("\u2705 LSTM Model Loaded Successfully")
except Exception as e:
    print(f"\u26a0\ufe0f LSTM Model loading failed: {e} — predictions will be skipped")
    lstm_model = None

# Load the scalers used during training for normalization
scalers = None
if lstm_model:
    try:
        scalers = load_scalers(r"prediction\prediction_best.pt.scalers.pkl")
        print("\u2705 Normalization scalers loaded successfully.")
    except FileNotFoundError:
        print("\u26A0\uFE0F Scaler file not found. Predictions may be inaccurate.")

planner = SafetyPlanner(safe_distance=50)
track_memory = defaultdict(lambda: deque(maxlen=25))
area_history = defaultdict(lambda: deque(maxlen=10))  # Track bounding box area for proximity detection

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
            print("\u274C No video file selected. Exiting.")
            exit()
    except ImportError:
        print("⚠️ tkinter not available. Please enter the video path manually:")
        source_path = input("Enter video path: ").strip()
elif choice == "2":
    try:
        source_path = int(input("Enter camera index (e.g., 0 for default): "))
    except ValueError:
        print("⚠️ Invalid input. Using default camera (0).")
        source_path = 0
else:
    print("\u274C Invalid choice. Exiting.")
    exit()

cap = cv2.VideoCapture(source_path)
if not cap.isOpened():
    print(f"\u274C Error: Could not open source: {source_path}")
    exit()

# Output setup
os.makedirs("results/detection_output", exist_ok=True)
timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
video_path = f"results/detection_output/output_{timestamp}.mp4"
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(video_path, fourcc, fps, (width, height))

try:
    cv2.namedWindow("AV Navigation", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("AV Navigation", 1280, 720)
    gui_enabled = True
except:
    gui_enabled = False
    print("\u26A0\uFE0F GUI not available. Running headless mode.")

print("\U0001F3A5 Running system. Press 'q' to exit")

# -------------------------------
# MAIN LOOP
# -------------------------------

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = yolo_model(frame, conf=0.3)[0]
    detections = []

    for box in results.boxes:
        x1, y1, x2, y2 = box.xyxy[0]
        conf = float(box.conf[0])
        cls = int(box.cls[0])
        if cls == 0:  # person
            detections.append(([x1, y1, x2 - x1, y2 - y1], conf, "person"))

    tracks = tracker.update_tracks(detections, frame=frame)
    brake = False

    for t in tracks:
        if not t.is_confirmed():
            continue
        x, y, w, h = t.to_ltwh()
        track_id = t.track_id
        cx, cy = x + w/2, y + h/2

        # Track area history to detect if person is getting closer
        current_area = w * h
        area_history[track_id].append(current_area)
        
        # If bounding box grows 10% or more, person is approaching → STOP
        if len(area_history[track_id]) >= 5:
            oldest_area = area_history[track_id][0]
            if current_area > oldest_area * 1.10:
                brake = True
        
        # Draw detection box
        cv2.rectangle(frame, (int(x), int(y)), (int(x + w), int(y + h)), (0, 255, 0), 2)
        cv2.putText(frame, f"ID:{track_id}", (int(x), int(y)-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        # LSTM prediction (optional, for trajectory visualization)
        track_memory[track_id].append([cx, cy])
        pred_future = None
        risk = "SAFE"
        if lstm_model and scalers and len(track_memory[track_id]) >= 25:
            past_seq_raw = np.array(list(track_memory[track_id])[-25:], dtype=np.float32)
            vel = np.vstack([np.zeros(2), past_seq_raw[1:] - past_seq_raw[:-1]])
            feats_raw = np.hstack([past_seq_raw, vel])
            feats_normalized = scalers['X'].transform(feats_raw)
            input_tensor = torch.tensor(feats_normalized, dtype=torch.float32).reshape(1, 25, 4)

            with torch.no_grad():
                pred_normalized = lstm_model(input_tensor).numpy() # (1, pred_len, 2)
            pred_future = scalers['y'].inverse_transform(pred_normalized.reshape(-1, 2)) # shape (pred_len, 2)

            # Draw the first predicted point for visualization
            pred_pixel = pred_future[0]
            cv2.circle(frame, (int(pred_pixel[0]), int(pred_pixel[1])), 5, (0, 0, 255), -1)

        if pred_future is not None:
            risk, _ = planner.compute_risk(past_points=list(track_memory[track_id]), predicted_points=pred_future)
            if risk == "STOP":
                brake = True

    label = "STOP" if brake else "SAFE"
    cv2.putText(frame, label, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 0, 255) if brake else (0, 255, 0), 4)
    out.write(frame)

    if gui_enabled:
        cv2.imshow("AV Navigation", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
out.release()
if gui_enabled:
    cv2.destroyAllWindows()

print("\u2705 System completed. Output saved at:", video_path)
