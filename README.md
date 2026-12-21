web server: http://192.168.14.80:8080/ <br>
best.pt for yolo is in drive <br>
max range for detection is 75 cm <br>
command for running yolo with torso-21 training:  python3 ~/rajanwita/k1_ball_tracker.py   --rgb /boostercamera/head/rgb   --info /boostercamera/head/rgb/camera_info   --weights ~/rajanwita/ball_yolo26s.pt   --class-id 0   --imgsz 544   --cores 4   --conf-far 0.10   --conf-close 0.15
