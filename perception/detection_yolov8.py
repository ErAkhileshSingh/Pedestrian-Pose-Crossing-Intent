from ultralytics import YOLO
import cv2
import os

model = YOLO("perception\PedestrianModel.pt")  # path to your trained model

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

# Try to initialize display
use_display = True
try:
    cv2.namedWindow("YOLOv8 Pedestrian Detection", cv2.WINDOW_NORMAL)
    test = cv2.imread("perception\PedestrianModel.pt") if os.path.exists("perception\PedestrianModel.pt") else None
    use_display = True
except cv2.error:
    use_display = False
    print("⚠️ GUI not available - saving output frames only")
    os.makedirs("../results/detection_output", exist_ok=True)

frame_count = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, conf=0.4)[0]
    annotated = results.plot()  # draw boxes
    
    if use_display:
        try:
            cv2.imshow("YOLOv8 Pedestrian Detection", annotated)
            if cv2.waitKey(1) == ord("q"):
                break
        except cv2.error:
            use_display = False
            print("⚠️ Display failed - saving frames instead")
    else:
        # Save every 10th frame as fallback
        frame_count += 1
        if frame_count % 10 == 0:
            output_path = f"../results/detection_output/detection_frame_{frame_count}.jpg"
            cv2.imwrite(output_path, annotated)
            print(f"Saved: {output_path}")

cap.release()
if use_display:
    cv2.destroyAllWindows()
print("✅ Detection completed")
