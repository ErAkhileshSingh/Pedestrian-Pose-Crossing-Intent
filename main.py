import cv2
import torch
import numpy as np
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
from prediction.model_lstm import TrajectoryLSTM
from planner.safety_planner import SafetyPlanner
from collections import defaultdict, deque
import os
from datetime import datetime

# -------------------------------
# INITIALIZATION
# -------------------------------

print("🚀 Starting Pedestrian-Aware Navigation System...")

# Load YOLOv8 model
yolo_model = YOLO(r"perception\PedestrianModel.pt")

# Initialize DeepSORT tracker
tracker = DeepSort(max_age=30, n_init=1, max_iou_distance=0.9)

# Load LSTM model
lstm_model = TrajectoryLSTM()
try:
    lstm_model.load_state_dict(torch.load("prediction/prediction_best.pt", map_location="cpu"))
    lstm_model.eval()
    print("✅ LSTM Model Loaded Successfully")
except:
    print("⚠️ LSTM Model not found — predictions will be skipped")
    lstm_model = None

# Initialize tracking memory
area_history = defaultdict(lambda: deque(maxlen=10)) # Store area history instead of positions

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
    print(f"❌ Error: Could not open source: {source_path}")
    exit()

# Prepare fallback output directory in case GUI is not available
os.makedirs(os.path.join("results", "detection_output"), exist_ok=True)

# Get video properties for output video writer
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

# Create video writer for output
timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
output_filename = f"detection_output_{timestamp}.mp4"
output_video_path = os.path.join("results", "detection_output", output_filename)
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

if not out.isOpened():
    print("⚠️ Warning: Could not initialize video writer. Output video will not be saved.")
    out = None
else:
    print(f"📹 Video output initialized: {output_video_path}")
    print(f"   Video properties: {width}x{height} @ {fps:.2f} FPS, {total_frames} frames total")

# Try to create display window, but handle headless environments
use_imshow = True
try:
    cv2.namedWindow("Pedestrian-Aware Navigation", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Pedestrian-Aware Navigation", 1280, 720)
    test_frame = np.zeros((2, 2, 3), dtype=np.uint8)
    cv2.imshow("Pedestrian-Aware Navigation", test_frame)
    cv2.waitKey(1)
    print("✅ Display window initialized successfully")
except cv2.error as e:
    use_imshow = False
    print(f"⚠️ GUI not available - processing and saving video without live display")
    print(f"   Output will be saved to: {output_video_path}")

# -------------------------------
# MAIN LOOP
# -------------------------------
print("🎥 Running system... press 'q' to exit")
frame_idx = 0
processed_frames = 0

while True:
    ret, frame = cap.read()
    if not ret:
        print("Video ended or camera unavailable.")
        break

    results = yolo_model(frame, conf=0.3)[0]
    detections = []

    # YOLO detections → DeepSORT format
    for box in results.boxes:
        x1, y1, x2, y2 = box.xyxy[0]
        conf = float(box.conf[0])
        cls = int(box.cls[0])
        if cls == 0:  # person
            detections.append(([x1, y1, x2 - x1, y2 - y1], conf, "person"))

    # Update DeepSORT tracks
    tracks = tracker.update_tracks(detections, frame=frame)

    brake = False
    
    # Process each tracked pedestrian
    for t in tracks:
        if not t.is_confirmed():
            continue
        
        x, y, w, h = t.to_ltwh()
        track_id = t.track_id
        
        # --- NEW SAFETY LOGIC ---
        # Calculate the area of the bounding box
        current_area = w * h
        area_history[track_id].append(current_area)
        
        # Check if the pedestrian is getting closer by analyzing area change
        if len(area_history[track_id]) == 10: # Wait for a full history
            oldest_area = area_history[track_id][0]
            # If current area is 10% larger than the oldest area in history, trigger brake
            if current_area > oldest_area * 1.10:
                brake = True

        # Draw detection box for the pedestrian
        cv2.rectangle(frame, (int(x), int(y)), (int(x + w), int(y + h)), (0,255,0), 2)

    # Display planner decision - simple SAFE or BRAKE
    status_text = "STOP" if brake else "SAFE"
    color = (0, 0, 255) if brake else (0, 255, 0)
    cv2.putText(frame, status_text, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 2.0, color, 4)

    # Write frame to output video
    if out is not None:
        out.write(frame)

    # Display progress every 30 frames
    processed_frames += 1
    if processed_frames % 30 == 0:
        progress_pct = (processed_frames / total_frames * 100) if total_frames > 0 else 0
        print(f"✅ Processed {processed_frames}/{total_frames} frames ({progress_pct:.1f}%)")

    if use_imshow:
        try:
            cv2.imshow("Pedestrian-Aware Navigation", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:  # 'q' or ESC to exit
                print("\n⏹️ User pressed 'q' or ESC to exit")
                break
        except cv2.error as e:
            # If display fails at runtime, switch to file-output-only mode
            use_imshow = False
            print(f"⚠️ Display failed during runtime; continuing with video file output only.\n   Error: {e}")
    else:
        # For headless mode, just continue processing without display
        pass

cap.release()
if out is not None:
    out.release()
if use_imshow:
    cv2.destroyAllWindows()
print("✅ System stopped successfully.")
print(f"📹 Output video saved to: {output_video_path}" if out is not None else "⚠️ No output video was saved.")
