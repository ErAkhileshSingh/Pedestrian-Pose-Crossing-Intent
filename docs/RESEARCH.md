Pedestrian-Aware Autonomous Navigation Pipeline – Step-by-Step Guide

Is project me hum ek autonomous vehicle pipeline banayenge jo pedestrians ko detect kare, unka behavior predict kare, multiple sensors fuse kare, vehicle ko localize kare aur safe path plan kare, sab kuch ROS2/Autoware mein integrate hoke. Har step ko simple Hinglish me explain karenge, taaki ML background lekin AVs/ROS naye log bhi easily samajh saken. Har module ke liye toolchain, installation steps, examples, GitHub/dataset links aur pitfalls cover karenge.

1. Pedestrian Detection (Pedestrian Detection)

Pedestrian detection module me camera se aane wala video feed process hota hai aur har frame me pedestrian ko bbox me mark kiya jata hai. Iske liye sabse popular tool YOLOv5 (PyTorch-based) hai. Ultralytics ka YOLOv5 repo clone karo aur Python dependencies install karo
github.com
. Example steps:

Install dependencies: Python 3.8+, pip install PyTorch (GPU ke liye CUDA-enabled) aur phir

git clone https://github.com/ultralytics/yolov5
cd yolov5
pip install -r requirements.txt


(Yeh steps YOLOv5 docs se liye gaye hain
github.com
.) GPU mil jaye to torch.cuda use karna for fast inference
opensourceforu.com
.

Run detection script: YOLOv5 me ek ready-made detect.py script hai. Webcam se run karne ke liye:

python detect.py --weights yolov5s.pt --source 0


Yeh aapke webcam se real-time video lega aur bounding boxes show karega
github.com
. Ya koi image/video file istamaal kar sakte hain.

Pedestrian class filter: YOLO ke COCO model me class 0 = person hota hai. Code me detection results ko loop karke if int(cls)==0 check karen, taaki sirf pedestrians hi next step me jaayen
opensourceforu.com
. For example:

results = model(frame)
for *xyxy, conf, cls in results.xyxy[0]:
    if int(cls)==0:  # class 0 is “person”
        x1,y1,x2,y2 = map(int, xyxy)
        detections.append([x1,y1,x2,y2, float(conf)])


(Code snippet from OpenSourceForU ka YOLO+SORT example
opensourceforu.com
.)

YOLOv5-based detection pipeline (source→YOLOv5 detector→person filter→SORT tracker) with IDs – illustrated from video feed to tracked output.

(Optional) Tracking: Ek baar bounding boxes mil gaye, to SORT jaise tracker use karke IDs assign karo (tracking). pip install sort kar ke tracker create karo (tracker = Sort()). Phir detections array tracker ko do, jo tracker.update(...) se har pedestrian ko ek persistent ID deta hai
opensourceforu.com
.

Demo & Logging: Ek while-loop me har frame se detections nikal ke tracker apply karo, phir OpenCV se rectangles/IDs draw karo
opensourceforu.com
. Final output ek annotated video jisme box+ID saath rotate karta pedestrian dikh raha hai.

Common pitfalls: YOLOv5s (small model) GPU par ~30 FPS deta hai
opensourceforu.com
. CPU only par bahut slow ho sakta hai. Occlusion me IDs switch ho sakte hain (SORT sirf bounding box se track karta hai) – future me DeepSORT ya appearance-based tracker consider karo
opensourceforu.com
. Dark/low-light scenes me preprocessing (histogram eq., contrast) helpful hai
opensourceforu.com
.

Tools & libs: Ultralytics YOLOv5 (GitHub), PyTorch, OpenCV, (optional) SORT tracker, CUDA (for GPU).

2. Pedestrian Intent & Trajectory Prediction (Pedestrian Intent/Trajectory Prediction)

Ab hum ye predict karenge ki detected pedestrian kya karega – jaise crossing karega ya nahi, aur agle kuch seconds me kahan jayega. Iske liye sequence models (RNN/LSTM/GRU) ya CNN-RNN networks banate hain. Kuch specialized dataset bhi hain iske liye:

PIE dataset: Pedestrian Intention Estimation – 6 ghante ka video data (Toronto streets) aur ~300K frames me 1842 pedestrians ke annotations (crossing intent, trajectories) hai
data.nvision2.eecs.yorku.ca
github.com
. Ye largest available dataset hai (videos size ~~74GB
github.com
, careful storage!). GitHub par PIE ke annotations aur demo code milenge
github.com
.

JAAD dataset: 346 short driving clips (North America/Europe) focusing on pedestrian-driver interactions
data.nvision2.eecs.yorku.ca
. Bounding boxes for 2793 pedestrians aur unke behaviors annotated hain (walking, standing, crossing, looking, etc.)
data.nvision2.eecs.yorku.ca
. YECCE - crossing intention cues ke liye useful.

Prediction model banana: Ek common approach hai pedestrian ki past trajectory (image frames se ya bounding box centers se) feed karna LSTM me, aur future positions output lena. Example: nuScenes devkit ka PredictHelper class dikhaata hai kaise future path milta hai
nuscenes.org
. Maan lo past few frames ke (x,y) sequence hai, to LSTM ya fully-connected network se agle 3-5 seconds me position predict karo (training ke liye nuScenes/PIE ke ground-truth future use karo). Agar intention (cross/na-cross) bhi predict karna hai, to classification output ya probability layer add karo.

Implementation steps (summary):

Dataset Prep: PIE or JAAD download karo. (PIE site: [17] aur GitHub [23]). Label format parse karke training pairs banao: input = last N positions/frames, output = next M positions (trajectory) plus intent label. NuScenes ke get_future_for_agent se bhi examples mil jayenge
nuscenes.org
.

Model: PyTorch me simple LSTM model banaye: nn.LSTM followed by nn.Linear. Loss = MSE (trajectory) + BCE (intent) as needed. Make sure GPU use karo for speed.

Training: GPU pe train (e.g. 100 epochs). Batch size depends GPU memory. PIE me 1842 sample pedestrians milte hain
data.nvision2.eecs.yorku.ca
, cross-validate on cityscapes jaise.

Evaluation: Common metrics: Average Displacement Error (ADE) and Final Displacement Error (FDE) for trajectory; accuracy or ROC for intent. PIE authors report ~79% intent accuracy
data.nvision2.eecs.yorku.ca
.

Pitfalls: Label imbalance (mostly “not crossing”); large dataset (PIE videos 74GB
github.com
); training for high accuracy takes time. Overfitting ka dhyan rakhen. Agar GPU limited ho, start small (use nuScenes mini or subset).

Tools & libs: PyTorch (torch.nn.LSTM), numpy, pandas, (optional) Keras. Datasets: PIE Dataset 
data.nvision2.eecs.yorku.ca
, JAAD Dataset 
data.nvision2.eecs.yorku.ca
, nuScenes devkit 
nuscenes.org
. GitHub PIE repo provides scripts for data prep and evaluation
github.com
.

3. Multi-Modal Sensor Fusion

Yahan hum alag-alag sensors (camera, LiDAR, radar, IMU/GPS) ke data ko combine karenge takki perception robust ho jaye. Reasoning: Har sensor ki apni strengths hain – camera se semantic/motion cues milte hain, LiDAR se accurate 3D distance, Radar se velocity info, IMU/GPS se pose
mdpi.com
. Unko fuse karke noise reduction aur continuity achieve karo.

Implementation steps:

Sensor drivers & topics: Make sure ROS2 me sab sensors ke liye nodes hain (e.g. usb_cam or camera_driver for camera, velodyne_pointcloud for LiDAR, imu_driver, etc.). Har sensor se sensor_msgs/Image, sensor_msgs/PointCloud2, sensor_msgs/Imu topics aani chahiye.

Time sync (ROS2): ROS2 ke message_filters ya approximate_time use karke camera-LiDAR data align karo. Timestamps consistent honi chahiye. Sensor clocks sync karna critical hai
mdpi.com
. Calibrate extrinsics (e.g. camera intrinsics/poses, LiDAR->camera transform) properly, nahi to fused data misaligned ho jayega.

Kalman/Graph Fusion: ROS2 me robot_localization (EKF) ya GTSAM (factor graph) use kar sakte ho. Robot_localization EKF node unlimited sensors fuse kar sakta hai
docs.ros.org
. GTSAM se custom factor graph banao like pull ROS odometry, IMU, GPS, LIDAR pose constraints. For example, ek ROS2 tutorial ne TurtleBot3 me GTSAM use kiya jahan odometry, IMU, LiDAR (ICP odometry) ko factor graph me dala gaya
github.com
.

Installation: sudo apt install ros-humble-gtsam aur pip install gtsam open3d
github.com
. Robot_localization to sudo apt install ros-humble-robot-localization.

Fusing detections (optional): Agar objects kar rahe ho, to camera aur LIDAR detections combine kar sakte hain. Example: camera bounding box dekh ke LiDAR pointcloud me cluster associate karna. Deep learning me bhi Sensor Fusion Networks use hote hain (advanced).

Pitfalls: Sabse mushkil hai spatiotemporal alignment. Sensors ke time stamps match hona chahiye; any lag ghosting create karega
mdpi.com
. Calibration inaccuracies se fusion fail ho sakti hai. Har sensor ki field-of-view alag hoti hai – ensure correct transform. For development, shuru me sirf IMU/GPS/odometry fuse karke test kare, tab Baaki add karo.

Tools & libs: ROS2 + sensor drivers (camera, LiDAR, radar), PCL/Open3D (LiDAR points), OpenCV (image), robot_localization (EKF), GTSAM (factor graphs)
github.com
, tf2 (transforms), message_filters. Use Eigen or filterpy for small Kalman if needed. Install commands example:

sudo apt-get install ros-humble-robot-localization ros-humble-gtsam
pip install gtsam open3d


Cite: Robot_localization paper highlights multi-sensor EKF fusion
docs.ros.org
, and GTSAM-based ROS fusion example
github.com
. Also sensor fusion theory notes kehte hain ki camera se semantics, LiDAR se geometry, Radar se speed milta hai
mdpi.com
.

4. Localization with Uncertainty (Localization & Uncertainty)

Localization module me vehicle apne aap ko map ya pose frame me locate karega, with a measure of confidence. ROS me ye kaam AMCL (Monte Carlo Localization) ya SLAM tools se hota hai, plus Graph-based filters. Steps:

Static Map: Agar map available hai to ROS2 Nav2 ka AMCL use kar sakte ho. AMCL robot ko map frame me localize karta hai via particle filter
docs.nav2.org
. Map builder: Gazebo ya ek-liners se occupancy grid bana lo.

SLAM: Agar map nahi hai, to LIDAR/Camera SLAM use karo (e.g. ROS2 Cartographer, ORB-SLAM3). Map banane ke saath hi robot pose estimate honge. Yeh pose inherently uncertain hota hai (error covariance).

Multi-sensor filtering: Robot_localization EKF ya GTSAM use karke odometry, IMU, GPS fuse karke smooth pose estimate nikalo
docs.ros.org
github.com
. EKF se covariance matrix milega jo uncertainty batata hai (for safety planning).

Configuration: AMCL parameters (alpha noise params) tune karo. Robot_localization me sensor noise check karo.

Visualization: RViz me PoseArray particles (AMCL) ya estimated pose path dekho. Uncertainty measure: covariance ellipses draw karna ya robot_pose_ekf/odom_combined topic ka covariance field.

Pitfalls: Frame setup bahut important hai (odom, base_link, map properly TF honi chahiye). Incorrect transforms se localization fail karega. Sensor noise values (odom variance, imu variance) properly set karo, nahi to filter unstable ho sakta hai
docs.ros.org
. Outlier measurements (e.g. GPS spikes) ignore karne ke liye robust tuning (like max covariance).

Tools: ROS2 Nav2’s AMCL (see Nav2 docs
docs.nav2.org
) for 2D localization, robot_localization or GTSAM for full-state fusion (3D position + orientation + velocities). Autoware bhi NDT/LiDAR localization modules offer karte hain. Install examples:

sudo apt-get install ros-humble-nav2-amcl ros-humble-cartographer


Cite: Nav2 documentation kehti hai AMCL se robot map me localize hota hai
docs.nav2.org
. Robot_localization (EKF) integration paper bhi sensor fusion localization batata hai
docs.ros.org
.

5. Motion Planning with Safety Margins (Motion Planning)

Motion planning module aage ka rasta taiyaar karta hai, pedestrians aur obstacles ko dhyan me rakhte hue. Planning me har trajectory collision-free hona chahiye, aur uncertainty ke hisab se safety margin enlarge hota hai.

Global Path Planning: Agar map hai to map me from-start-to-goal path nikalne wala planner use karo (graph search ya sampling). ROS2 me Nav2 global planner (NavFn/A*) ya OMPL se karo.

Local (Reactive) Planning: Dynamic obstacles ke liye local planner chahiye. Nav2 me DWB, EBRT planners use hote hain, jo moving obstacles ko avoid karke trajectory output karte hain. Autoware me Obstacle Avoidance Planner bhi hai jo kinematically feasible trajectory banata hai
autowarefoundation.github.io
.

Safety Margins: Pedestrians ke liye aapko unke predicted path ke aage radius add karna hai. Ye inflation layer jaisa karta hai – matlab detected pedestrian ke aas-paas ek buffer zone add karo. MoveIt docs me costmap inflation layer se explain hota hai (jo static obstacles ke liye cost bada deta hai). Nav2 me costmap params inflation_radius badhao.

Dynamic Update: Har cycle me latest pedestrian detection/prediction add karo ROS2 costmap obstacles (ya Autoware obstacle message). Agar koyi predicted path bahut close hai, to planner ko replan karna padega. Kuch advanced approaches me chance-constrained planning hai, but beginner ke liye simple gap violations se doro.

Pitfalls: Planners real-time me heavy ho sakte hain – ensure fast re-planning (global plan > 50m and local ~10m length). Inflation bahut zyada set kiya toh rasta nai milega. Obstacle list me static/dynamic clear separation na ho toh weird behavior. Testing me stop-to-avoid strategies check karo.

Tools: ROS2 Nav2 planners (NavFn, DWB), OMPL (for custom planning), Autoware Motion Planners
autowarefoundation.github.io
. Configure Nav2 costmap_2d inflation parameters for safety. (Autoware tutorial shows obstacle avoidance planner that outputs collision-free trajectory
autowarefoundation.github.io
.)

6. System Integration (ROS2 & Autoware)

Ab tak ke sab modules ko ROS2 nodes ke roop me likhna hai aur inko ek saath chalana hai. Yeh sab ROS2 ke launch files se ya Autoware ke compose se hoga.

ROS2 Setup: Ubuntu 22.04 + ROS2 Humble/M1. Agar pehle se ROS2 nahi hai to [ROS2 install guide](https://docs.ros.org/ 
autowarefoundation.github.io
) follow karo. apt update && apt upgrade ke baad sudo apt install ros-humble-desktop karein.

Workspace & Build: Ek ROS2 workspace banao:

mkdir -p ~/pednav_ws/src && cd ~/pednav_ws
# Clone apne packages (detector, predictor, fusion code etc.) ya Autoware


Autoware use kar rahe ho to Autoware Universe clone karo:

git clone https://github.com/autowarefoundation/autoware.git
cd autoware
./setup-dev-env.sh   # installs dependencies via ansible:contentReference[oaicite:48]{index=48} 
mkdir src && vcs import src < autoware.repos
source /opt/ros/humble/setup.bash
rosdep update && rosdep install -y --from-paths src --ignore-src --rosdistro humble:contentReference[oaicite:49]{index=49}  # dependencies
colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release:contentReference[oaicite:50]{index=50} 


(Autoware docs ka ye recommended procedure hai
autowarefoundation.github.io
autowarefoundation.github.io
.)

Launching: Har node ko launch files se start karo. e.g. ros2 launch <your_package> detection.launch.py ye video/camera node shuru karega, phir tracker node, phir fusion node, etc. Autoware ke planner nodes bhi launch karo (Nav2 bringup etc.).

Visualization: RViz me topics subscribe karo (e.g. /detected_objects, /map, /local_costmap, etc.) taaki sab sahi chal raha ho nazar aaye. RQt ya ros2 topic echo se bhi data check karo.

Pitfalls: Sourcing na bhoolen – har new terminal me source /opt/ros/humble/setup.bash && source ~/pednav_ws/install/setup.bash. Frame names uniform rakhen (base_link, camera_frame, map). QoS setting important: sensors ke liye “sensor_data” best effort karo. CPU/GPU ressources manage karo: har node alag machine ya Docker me rakhna ho sakta hai heavy load ke liye.

7. Simulation (LGSVL / Gazebo)

Integration aur planning ka sabse aacha test simulator pe hai. Do popular tools: LGSVL Simulator (Unity-based AV sim) ya Gazebo.

LGSVL Simulator: LG Electronics ka open-source sim jisme HD maps (e.g. Borregas Ave), vehicles, pedestrians hoti hain
github.com
. Download releases karo (Windows/Linux) aur run karo
github.com
. Autoware ke saath use karne ke docs available hain
github.com
. ROS2 se connect karne ke liye LGSVL ROS2 bridge use hota hai (clone lgsvl/ros repo). Sim me map select karo (e.g. small town), phir ROS2 launch se vehicle control nodes attach karo.

Gazebo: ROS2 Humble ke saath built-in Gazebo (Gazebo Classic ya Gazebo Fortress). sudo apt install ros-humble-gazebo-ros-pkgs se install karo. Launch ek world:

ros2 launch gazebo_ros empty_world.launch.py 


Fir vehicle model (like Turtlebot3 ya ek car model) spawn karo (ros2 run gazebo_ros spawn_entity.py). Gazebo me pedestrian models manually daalne ke liye SDF format me pedestrian spawn commands likho ya pre-made worlds use karo (jahan static people models ho).

Testing pipeline: Simulator me vehicle drive karo (ROS ke Twist commands) aur sensors output dekho. Apne code ke detection/prediction results verify karo simulation se (e.g. pedestrian model pe detection check). In sim tools ke sath real-time data mil jati hai jisse modules ka integration proof-of-concept hota hai.

Pitfalls: LGSVL needs strong GPU; linux pe thoda setup complex hai (unzip binary, run Unity). Gazebo me ROS2 version mismatch mat karo. Ensure /use_sim_time true ros parameter so system clock sync with sim. Autoware-Gazebo integration mushkil ho sakta hai (driver compatibility), so start with basic publisher/subscriber test.

8. Dataset Preparation & Training (Datasets & Training)

Training ke liye open-source driving datasets ka use karo. Kuch important ones:

KITTI – Classic AV benchmark (Karlsruhe city) with stereo cameras + LiDAR
cvlibs.net
. Isme 2D object detection aur tracking benchmarks hain (cars, pedestrians). Up to ~30 pedestrians har image me ho sakte hain
cvlibs.net
. YOLO ya custom detector train karne ke liye KITTI ka training/images aur training/labels (bounding boxes) use karo. Website: kitti vision benchmark{ 
cvlibs.net
}.

nuScenes – Large-scale multi-sensor dataset (6 cameras + 1 LiDAR + 5 radars + GPS/IMU) for perception and prediction. Iska devkit se data extract ho jata hai (images, pointclouds, annotations). Path prediction ke liye nuScenes prediction challenge me examples hain
nuscenes.org
. Mini version (v1.0-mini) chhota subset hai. Devkit install karo pip install nuscenes-devkit
github.com
. Tutorial dikhata hai kaise agent ka future XYZ nikale (jaise get_future_for_agent)
nuscenes.org
.

PIE & JAAD – Jaise module 2 me. For detection, aap PIE’s annotations (bounding boxes) bhi use kar sakte hain.

Cityscapes / COCO – Agar generalized detection chahiye (segmentation, small pedestrians, etc.), Cityscapes (segmentation) ya COCO (multi-class) datasets ka pretraining kar sakte hain.

Data preparation tips: Data augmentations karo (light, flip, crop) for robustness. For YOLO training on custom data, Ultralytics docs recommend train.py --data <yaml> --img 640 --batch 16 etc
github.com
. Always split train/val. For prediction, ensure continuous sequence samples (sliding window) from trajectories.

Tools: Python scripts to parse KITTI, nuScenes devkit functions, YOLOv5 train.py. Example YOLO KITTI tutorial Ultralytics docs (official YOLO docs) suggests data YAML and configs
github.com
. NuScenes tutorial for prediction (as above
nuscenes.org
). PIE repo has data extraction scripts
github.com
.

Pitfalls: Datasets bahut bade hain – download pe dhyan dein (speed, space). Format differences: KITTI labels in 3D or 2D, convert accordingly. nuScenes subscription required (sign up). Ensure licensing abide karein (e.g. KITTI and PIE are CC BY-NC-SA
cvlibs.net
data.nvision2.eecs.yorku.ca
, etc.).

9. Benchmarking and Evaluation (Benchmarking)

Finally, apne pipeline ka performance measure karo using standard metrics and scenarios.

Pedestrian Detection: Use Precision/Recall and mAP (mean average precision) on test sequences. KITTI 2D detection metric (AP@IoU0.5) common hai. Evaluate detections vs ground truth boxes (KITTI eval server, COCO eval code, or custom script).

Tracking: Metrics like MOTA/MOTP (multiple object tracking accuracy) for tracked IDs. KITTI tracking benchmark use karta hai CLEAR metrics (FP, FN, ID switches). A simple way: use py-motmetrics library.

Trajectory Prediction: Compute ADE/FDE (avg/final displacement error) between predicted and true paths. PIE paper uses those to compare models
data.nvision2.eecs.yorku.ca
. nuScenes competition has its own metrics (nuScenes devkit provides eval functions).

Localization: Plot estimated vs ground-truth path, compute RMSE. For particle filters, check covariance consistency.

Planning: Use simulated test scenarios (e.g. set up a crossing pedestrian scenario in Gazebo) and measure safety (min distance to pedestrian, jerk, deviation). Autoware’s simulator tests do this.

Generally, small city test loops me ye metrics calculate karo. Rosbag record karke offline analyze kar sakte ho (Park metrics library, Numpy). Achhi tarah document karo results (tables/graphs).

Note: Ye modules hain guidance ke liye. Aap apne requirement ke hisab se inme changes kar sakte hain. Sahi se environment setup aur step-by-step integration se complete pedestrian-aware AV pipeline tayaar ho jayega. Shubh kamnaayein!