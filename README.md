web server: http://192.168.14.80:8080/ <br>
best.pt for yolo is in drive <br>
max range for detection is 75 cm <br>
command for running yolo with torso-21 training: <br>
python3 ~/rajanwita/k1_ball_tracker.py   --rgb /boostercamera/head/rgb   --info /boostercamera/head/rgb/camera_info   --weights ~/rajanwita/ball_yolo26s.pt   --class-id 0   --imgsz 544   --cores 4   --conf-far 0.10   --conf-close 0.15 <br>
command for running yolo-dfine: <br>
/usr/bin/python3 /home/booster/rajanwita/k1_ball_tracker_dfine.py \
  --weights /home/booster/rajanwita/yolo26s_dfine_torso21.onnx \
  --class-id 1 \
  --rgb /boostercamera/head/rgb \
  --info /boostercamera/head/rgb/camera_info \
  --conf-far 0.60 --conf-close 0.70 --cores 4
