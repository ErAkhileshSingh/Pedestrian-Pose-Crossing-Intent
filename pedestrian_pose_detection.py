import cv2
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import os
from datetime import datetime
import threading
from ultralytics import YOLO
import numpy as np
import math

class PedestrianPoseTrackerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Pedestrian Pose Detection for Autonomous Driving")
        self.root.geometry("550x450")
        
        # Variables
        self.source_path = None
        self.is_webcam = False
        self.is_running = False
        self.processing_thread = None
        
        # Load model
        self.model = None
        self.load_models()
        
        # Setup GUI
        self.setup_ui()
        
    def load_models(self):
        """Load YOLOv8-Pose model"""
        try:
            # Try to load custom pose model first
            if os.path.exists("perception/PedestrianPoseModel.pt"):
                self.model = YOLO("perception/PedestrianPoseModel.pt")
                print("✅ Loaded custom PedestrianPoseModel.pt")
            else:
                # Fallback to pretrained YOLOv8 pose model
                self.model = YOLO("yolov8n-pose.pt")
                print("✅ Loaded YOLOv8n-pose model")
            
            print("✅ Pose estimation model loaded successfully")
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load models: {str(e)}")
    
    def setup_ui(self):
        """Setup the user interface"""
        # Title
        title_label = tk.Label(
            self.root,
            text="Pedestrian Pose Detection",
            font=("Arial", 16, "bold")
        )
        title_label.pack(pady=20)
        
        # Model Info
        model_frame = tk.LabelFrame(self.root, text="Model Information", padx=10, pady=10)
        model_frame.pack(fill="x", padx=20, pady=10)
        
        tk.Label(model_frame, text="Model: YOLOv8-Pose", anchor="w").pack(fill="x")
        tk.Label(model_frame, text="Features: 17 Keypoints Detection", anchor="w").pack(fill="x")
        tk.Label(model_frame, text="Use Case: Autonomous Driving", anchor="w").pack(fill="x")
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
        
        tk.Label(output_frame, text="Output will be saved to: results/pose_output/").pack(anchor="w")
        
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
        """Start the pedestrian pose detection process"""
        if not self.model:
            messagebox.showerror("Error", "Model not loaded properly")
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
    
    def calculate_orientation(self, keypoints):
        """Calculate pedestrian orientation based on shoulder keypoints"""
        # Keypoint indices: 5=left_shoulder, 6=right_shoulder
        if len(keypoints) > 6:
            left_shoulder = keypoints[5][:2]
            right_shoulder = keypoints[6][:2]
            
            # Calculate angle
            dx = right_shoulder[0] - left_shoulder[0]
            dy = right_shoulder[1] - left_shoulder[1]
            angle = math.degrees(math.atan2(dy, dx))
            
            # Determine facing direction
            if -45 <= angle <= 45:
                return "Facing Camera", (0, 0, 255)  # Red
            elif 45 < angle <= 135:
                return "Facing Right", (255, 165, 0)  # Orange
            elif -135 <= angle < -45:
                return "Facing Left", (255, 165, 0)  # Orange
            else:
                return "Back to Camera", (0, 255, 255)  # Yellow
        
        return "Unknown", (128, 128, 128)  # Gray
    
    def analyze_posture(self, keypoints):
        """Analyze pedestrian posture for autonomous driving"""
        # Simple posture analysis based on keypoint positions
        if len(keypoints) < 17:
            return "Incomplete", (128, 128, 128)
        
        # Check if person is standing (hips and ankles visible)
        hip_left = keypoints[11][:2]
        hip_right = keypoints[12][:2]
        ankle_left = keypoints[15][:2]
        ankle_right = keypoints[16][:2]
        
        # Calculate vertical distance between hips and ankles
        hip_y = (hip_left[1] + hip_right[1]) / 2
        ankle_y = (ankle_left[1] + ankle_right[1]) / 2
        
        if ankle_y > hip_y:  # Normal standing/walking
            return "Standing/Walking", (0, 255, 0)  # Green
        else:
            return "Unusual Posture", (0, 0, 255)  # Red
        
    def run_detection(self):
        """Main detection and pose estimation loop"""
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
            os.makedirs("results/pose_output", exist_ok=True)
            timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            
            # Setup video writer
            fps = cap.get(cv2.CAP_PROP_FPS) or 30
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            
            output_filename = f"results/pose_output/pedestrian_pose_{timestamp}.mp4"
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_filename, fourcc, fps, (width, height))
            
            # Create window
            cv2.namedWindow("Pedestrian Pose Detection", cv2.WINDOW_NORMAL)
            cv2.resizeWindow("Pedestrian Pose Detection", 1280, 720)
            
            frame_count = 0
            pedestrian_count = 0
            
            # COCO keypoint connections for skeleton
            skeleton = [
                [16, 14], [14, 12], [17, 15], [15, 13], [12, 13],  # Legs
                [6, 12], [7, 13], [6, 7],  # Torso
                [6, 8], [7, 9], [8, 10], [9, 11],  # Arms
                [2, 3], [1, 2], [1, 3], [2, 4], [3, 5], [4, 6], [5, 7]  # Head
            ]
            
            while self.is_running:
                ret, frame = cap.read()
                if not ret:
                    break
                    
                frame_count += 1
                
                # Run YOLO pose detection
                results = self.model(frame, conf=0.3)[0]
                
                # Draw results - Pose estimation
                current_pedestrians = 0
                if results.keypoints is not None and len(results.keypoints) > 0:
                    for idx, (box, keypoints) in enumerate(zip(results.boxes, results.keypoints)):
                        x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                        conf = float(box.conf[0])
                        
                        # Get keypoints
                        kpts = keypoints.xy[0].cpu().numpy()  # Shape: (17, 2)
                        kpts_conf = keypoints.conf[0].cpu().numpy() if hasattr(keypoints, 'conf') else None
                        
                        # Calculate orientation and posture
                        orientation, orient_color = self.calculate_orientation(kpts)
                        posture, posture_color = self.analyze_posture(kpts)
                        
                        # Draw bounding box
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        
                        # Draw skeleton
                        for connection in skeleton:
                            pt1_idx, pt2_idx = connection[0] - 1, connection[1] - 1
                            if pt1_idx < len(kpts) and pt2_idx < len(kpts):
                                pt1 = tuple(map(int, kpts[pt1_idx]))
                                pt2 = tuple(map(int, kpts[pt2_idx]))
                                
                                # Only draw if both points are valid
                                if pt1[0] > 0 and pt1[1] > 0 and pt2[0] > 0 and pt2[1] > 0:
                                    cv2.line(frame, pt1, pt2, (255, 0, 255), 2)
                        
                        # Draw keypoints
                        for i, kpt in enumerate(kpts):
                            x_kpt, y_kpt = int(kpt[0]), int(kpt[1])
                            if x_kpt > 0 and y_kpt > 0:
                                # Color based on confidence if available
                                if kpts_conf is not None and i < len(kpts_conf):
                                    confidence = kpts_conf[i]
                                    color = (0, int(255 * confidence), int(255 * (1 - confidence)))
                                else:
                                    color = (0, 255, 0)
                                cv2.circle(frame, (x_kpt, y_kpt), 4, color, -1)
                        
                        # Draw labels
                        label_y = y1 - 40
                        cv2.putText(frame, f"Pedestrian {conf:.2f}", (x1, label_y),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                        
                        label_y += 15
                        cv2.putText(frame, f"Orient: {orientation}", (x1, label_y),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, orient_color, 1)
                        
                        label_y += 15
                        cv2.putText(frame, f"Posture: {posture}", (x1, label_y),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, posture_color, 1)
                        
                        current_pedestrians += 1
                
                pedestrian_count = max(pedestrian_count, current_pedestrians)
                
                # Draw statistics overlay
                stats_text = f"Frame: {frame_count} | Current: {current_pedestrians} | Max: {pedestrian_count}"
                cv2.putText(frame, stats_text, (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                
                # Draw legend
                legend_y = 60
                cv2.putText(frame, "Orientation Colors:", (10, legend_y),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                legend_y += 20
                cv2.putText(frame, "Red=Front | Orange=Side | Yellow=Back", (10, legend_y),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                
                # Draw instructions
                cv2.putText(frame, "Press 'Q' to quit", (10, height-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                # Write frame to output
                out.write(frame)
                
                # Display frame
                cv2.imshow("Pedestrian Pose Detection", frame)
                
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
            f"Pose detection completed!\n\n"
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
    app = PedestrianPoseTrackerApp(root)
    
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
    except ImportError as e:
        print(f"Missing dependency: {e}")
        print("Please install required packages:")
        print("pip install opencv-python torch ultralytics")
        exit(1)
    
    # Create results directory
    os.makedirs("results/pose_output", exist_ok=True)
    
    # Run the app
    main()
