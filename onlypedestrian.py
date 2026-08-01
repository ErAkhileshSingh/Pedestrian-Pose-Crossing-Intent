import cv2
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import os
from datetime import datetime
import threading
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
import numpy as np

class PedestrianTrackerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Pedestrian Detection & Tracking System")
        self.root.geometry("500x400")
        
        # Variables
        self.source_path = None
        self.is_webcam = False
        self.is_running = False
        self.processing_thread = None
        
        # Load model
        self.model = None
        self.tracker = None
        self.load_models()
        
        # Setup GUI
        self.setup_ui()
        
    def load_models(self):
        """Load YOLO model and DeepSORT tracker"""
        try:
            # Try to load custom model first
            if os.path.exists("perception/PedestrianModel.pt"):
                self.model = YOLO("perception/PedestrianModel.pt")
                print("✅ Loaded custom PedestrianModel.pt")
            else:
                # Fallback to pretrained model
                self.model = YOLO("yolov8n.pt")
                print("⚠️ Custom model not found. Using yolov8n.pt")
            
            # Initialize DeepSORT tracker
            self.tracker = DeepSort(
                max_age=30,
                n_init=3,
                max_iou_distance=0.7,
                max_cosine_distance=0.3,
                nn_budget=100
            )
            print("✅ Models loaded successfully")
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load models: {str(e)}")
    
    def setup_ui(self):
        """Setup the user interface"""
        # Title
        title_label = tk.Label(
            self.root,
            text="Pedestrian Detection & Tracking",
            font=("Arial", 16, "bold")
        )
        title_label.pack(pady=20)
        
        # Model Info
        model_frame = tk.LabelFrame(self.root, text="Model Information", padx=10, pady=10)
        model_frame.pack(fill="x", padx=20, pady=10)
        
        tk.Label(model_frame, text="Model: Pedestrian Detection YOLOv8", anchor="w").pack(fill="x")
        tk.Label(model_frame, text="Mode: Raw Detection (No Tracking)", anchor="w").pack(fill="x")
        tk.Label(model_frame, text="Confidence Threshold: 0.3", anchor="w").pack(fill="x")
        
        # Source Selection Frame
        source_frame = tk.LabelFrame(self.root, text="Input Source", padx=10, pady=10)
        source_frame.pack(fill="x", padx=20, pady=10)
        
        # Video File Button
        video_btn = tk.Button(
            source_frame,
            text="📁 Select Video File",
            command=self.select_video_file,
            width=20,
            height=2
        )
        video_btn.pack(side="left", padx=10, pady=10)
        
        # Webcam Button
        webcam_btn = tk.Button(
            source_frame,
            text="📷 Use Webcam",
            command=self.use_webcam,
            width=20,
            height=2
        )
        webcam_btn.pack(side="right", padx=10, pady=10)
        
        # Selected Source Display
        self.source_label = tk.Label(
            self.root,
            text="No source selected",
            fg="gray",
            wraplength=400
        )
        self.source_label.pack(pady=10)
        
        # Camera Index (only shown for webcam)
        self.cam_frame = tk.Frame(self.root)
        tk.Label(self.cam_frame, text="Camera Index:").pack(side="left", padx=5)
        self.cam_index_var = tk.StringVar(value="0")
        cam_entry = tk.Entry(self.cam_frame, textvariable=self.cam_index_var, width=10)
        cam_entry.pack(side="left", padx=5)
        self.cam_frame.pack_forget()  # Hidden by default
        
        # Output Directory
        output_frame = tk.LabelFrame(self.root, text="Output Settings", padx=10, pady=10)
        output_frame.pack(fill="x", padx=20, pady=10)
        
        tk.Label(output_frame, text="Output will be saved to: results/detection_output/").pack(anchor="w")
        
        # Status Frame
        status_frame = tk.Frame(self.root)
        status_frame.pack(fill="x", padx=20, pady=10)
        
        self.status_label = tk.Label(
            status_frame,
            text="Ready to start",
            fg="green"
        )
        self.status_label.pack(side="left")
        
        # Progress Bar
        self.progress = ttk.Progressbar(
            status_frame,
            mode='indeterminate',
            length=200
        )
        self.progress.pack(side="right", padx=10)
        
        # Control Buttons
        control_frame = tk.Frame(self.root)
        control_frame.pack(pady=20)
        
        self.start_btn = tk.Button(
            control_frame,
            text="▶ Start Detection",
            command=self.start_detection,
            bg="green",
            fg="white",
            width=15,
            height=2,
            state="disabled"
        )
        self.start_btn.pack(side="left", padx=10)
        
        self.stop_btn = tk.Button(
            control_frame,
            text="⏹ Stop",
            command=self.stop_detection,
            bg="red",
            fg="white",
            width=15,
            height=2,
            state="disabled"
        )
        self.stop_btn.pack(side="left", padx=10)
        
    def select_video_file(self):
        """Open file dialog to select video file"""
        file_path = filedialog.askopenfilename(
            title="Select Video File",
            filetypes=[
                ("Video files", "*.mp4 *.avi *.mov *.mkv *.flv *.wmv"),
                ("All files", "*.*")
            ]
        )
        
        if file_path:
            self.source_path = file_path
            self.is_webcam = False
            self.source_label.config(
                text=f"Selected: {os.path.basename(file_path)}",
                fg="blue"
            )
            self.cam_frame.pack_forget()
            self.start_btn.config(state="normal")
            # Auto-start detection
            self.start_detection()
            
    def use_webcam(self):
        """Set up webcam as source"""
        self.is_webcam = True
        self.source_label.config(
            text="Source: Webcam",
            fg="blue"
        )
        self.cam_frame.pack(pady=5)
        self.start_btn.config(state="normal")
        # Auto-start detection
        self.start_detection()
        
    def start_detection(self):
        """Start the pedestrian detection process"""
        if not self.model or not self.tracker:
            messagebox.showerror("Error", "Models not loaded properly")
            return
            
        self.is_running = True
        self.start_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self.progress.start()
        self.status_label.config(text="Processing...", fg="orange")
        
        # Start processing in a separate thread
        self.processing_thread = threading.Thread(target=self.run_detection)
        self.processing_thread.daemon = True
        self.processing_thread.start()
        
    def stop_detection(self):
        """Stop the detection process"""
        self.is_running = False
        self.status_label.config(text="Stopping...", fg="red")
        
    def run_detection(self):
        """Main detection and tracking loop"""
        try:
            # Setup video capture
            if self.is_webcam:
                try:
                    cam_index = int(self.cam_index_var.get())
                    cap = cv2.VideoCapture(cam_index)
                except ValueError:
                    cap = cv2.VideoCapture(0)
            else:
                cap = cv2.VideoCapture(self.source_path)
                
            if not cap.isOpened():
                self.root.after(0, lambda: messagebox.showerror("Error", "Could not open video source"))
                return
                
            # Prepare output directory
            os.makedirs("results/detection_output", exist_ok=True)
            timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            
            # Setup video writer
            fps = cap.get(cv2.CAP_PROP_FPS) or 30
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            
            output_filename = f"results/detection_output/pedestrian_tracking_{timestamp}.mp4"
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_filename, fourcc, fps, (width, height))
            
            # Create window
            cv2.namedWindow("Pedestrian Tracking", cv2.WINDOW_NORMAL)
            cv2.resizeWindow("Pedestrian Tracking", 1280, 720)
            
            frame_count = 0
            pedestrian_count = 0
            
            while self.is_running:
                ret, frame = cap.read()
                if not ret:
                    break
                    
                frame_count += 1
                
                # Run YOLO detection
                results = self.model(frame, conf=0.3, classes=[0])[0]  # Only detect class 0 (person)
                
                # Draw results - RAW DETECTIONS ONLY (No tracking/prediction)
                current_pedestrians = 0
                if results.boxes is not None:
                    for idx, box in enumerate(results.boxes):
                        x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                        conf = float(box.conf[0])
                        
                        # Draw bounding box
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        
                        # Draw label with confidence
                        label = f"Pedestrian {conf:.2f}"
                        cv2.putText(frame, label, (x1, y1-10),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                        
                        current_pedestrians += 1
                
                pedestrian_count = max(pedestrian_count, current_pedestrians)
                
                # Draw statistics overlay
                stats_text = f"Frame: {frame_count} | Current: {current_pedestrians} | Max: {pedestrian_count}"
                cv2.putText(frame, stats_text, (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                
                # Draw instructions
                cv2.putText(frame, "Press 'Q' to quit", (10, height-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                # Write frame to output
                out.write(frame)
                
                # Display frame
                cv2.imshow("Pedestrian Tracking", frame)
                
                # Check for quit command
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    self.is_running = False
                    break
            
            # Cleanup
            cap.release()
            out.release()
            cv2.destroyAllWindows()
            
            # Update UI on main thread
            self.root.after(0, self.detection_completed, {
                'output_path': output_filename,
                'frames_processed': frame_count,
                'max_pedestrians': pedestrian_count
            })
            
        except Exception as e:
            self.root.after(0, lambda: messagebox.showerror("Error", f"Detection failed: {str(e)}"))
            
    def detection_completed(self, stats):
        """Called when detection completes"""
        self.progress.stop()
        self.start_btn.config(state="normal")
        self.stop_btn.config(state="disabled")
        self.status_label.config(text="Completed", fg="green")
        
        # Show completion message
        message = (
            f"Detection completed!\n\n"
            f"Output saved to:\n{stats['output_path']}\n\n"
            f"Statistics:\n"
            f"• Frames processed: {stats['frames_processed']}\n"
            f"• Max pedestrians per frame: {stats['max_pedestrians']}"
        )
        
        messagebox.showinfo("Detection Complete", message)
        
    def on_closing(self):
        """Handle window closing"""
        self.is_running = False
        if self.processing_thread and self.processing_thread.is_alive():
            self.processing_thread.join(timeout=2)
        self.root.destroy()

def main():
    """Main application entry point"""
    root = tk.Tk()
    app = PedestrianTrackerApp(root)
    
    # Handle window closing
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    
    # Start the application
    root.mainloop()

if __name__ == "__main__":
    # Check dependencies
    try:
        import cv2
        import torch
        from ultralytics import YOLO
        from deep_sort_realtime.deepsort_tracker import DeepSort
    except ImportError as e:
        print(f"Missing dependency: {e}")
        print("Please install required packages:")
        print("pip install opencv-python torch ultralytics deep-sort-realtime")
        exit(1)
    
    # Create results directory
    os.makedirs("results/detection_output", exist_ok=True)
    
    # Run the app
    main()