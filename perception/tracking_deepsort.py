from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
import cv2, os, csv

# model = YOLO("Yovov8nKitti.pt")
model = YOLO("PedestrianModel.pt")  

tracker = DeepSort(max_age=30, n_init=2, max_iou_distance=0.7)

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

os.makedirs("results", exist_ok=True)
csv_path = "results/tracks.csv"

with open(csv_path, "a", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["frame", "track_id", "cx", "cy", "W", "H"])

    frame_id = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_id += 1

        H, W = frame.shape[:2]    # FIX for normalization

        results = model(frame, conf=0.25)[0]
        detections = []

        for box in results.boxes:
            x1, y1, x2, y2 = box.xyxy[0]
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            if cls == 0:  # person class
                detections.append(([x1, y1, x2 - x1, y2 - y1], conf, "person"))

        tracks = tracker.update_tracks(detections, frame=frame)

        for t in tracks:
            if not t.is_confirmed():
                continue

            x, y, w, h = t.to_ltwh()
            cx, cy = x + w/2, y + h/2

            # FIX 1: normalize coordinates
            cx_norm = cx / W
            cy_norm = cy / H

            writer.writerow([frame_id, t.track_id, cx_norm, cy_norm, W, H])

cap.release()
print("Tracking saved:", csv_path)
