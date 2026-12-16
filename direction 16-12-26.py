#!/usr/bin/env python3
import argparse
from collections import deque
import math
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image, JointState
import torch
from ultralytics import YOLO


# Measured K1 BoosterMipi defaults (544x448 rectified, head_color_optical_frame)
DEFAULT_FX = 204.1119
DEFAULT_FY = 204.1119
DEFAULT_CX = 254.2361
DEFAULT_CY = 221.2264
DEFAULT_W = 544
DEFAULT_H = 448

# URDF offset: aahead_pitch_link -> head_booster_stereo_rgb_link (meters)
CAM_OFFSET_X = 0.060138
CAM_OFFSET_Y = 0.035100
CAM_OFFSET_Z = 0.092774


class ReusableHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True


def stamp_to_sec(stamp) -> float:
    t = float(stamp.sec) + float(stamp.nanosec) * 1e-9
    return t if t > 0.0 else time.time()


def configure_runtime_affinity(use_cuda: bool, cores_arg: str):
    """Keep user inference off Core 5 (reserved for 500 Hz PREEMPT_RT locomotion)."""
    cv2.setNumThreads(2)
    torch.set_num_threads(2)

    if cores_arg:
        cores = {int(c.strip()) for c in cores_arg.split(",") if c.strip()}
    else:
        # Core 4 is unassigned on K1; if CPU-only fallback, allow 0-4 (still never Core 5)
        cores = {4} if use_cuda else {0, 1, 2, 3, 4}

    cores.discard(5)
    if not cores:
        cores = {4}
    try:
        os.sched_setaffinity(0, cores)
        return sorted(cores)
    except OSError:
        return None


class K1BallViewer(Node):
    def __init__(self, args):
        super().__init__("k1_ball_viewer")

        self.use_cuda = (args.device != "cpu") and torch.cuda.is_available()
        self.device = 0 if self.use_cuda else "cpu"
        self.use_half = self.use_cuda and (not args.fp32)
        pinned = configure_runtime_affinity(self.use_cuda, args.cores)

        self.model = YOLO(args.weights)
        self.conf = args.conf
        self.imgsz = (DEFAULT_H, DEFAULT_W) if args.native_size else args.imgsz
        self.window = args.window
        self.speed_thresh = args.speed_thresh
        self.frame_mode = args.frame

        # Warm up CUDA/FP16 kernels so the first live frame has no latency spike
        dummy = np.zeros((DEFAULT_H, DEFAULT_W, 3), dtype=np.uint8)
        self.model(
            dummy, classes=[32], conf=self.conf, imgsz=self.imgsz,
            device=self.device, half=self.use_half, verbose=False,
        )

        # Seed with K1 calibrated intrinsics; updated automatically when camera_info arrives
        self.fx = DEFAULT_FX
        self.fy = DEFAULT_FY
        self.cx = DEFAULT_CX
        self.cy = DEFAULT_CY
        self.info_w = DEFAULT_W
        self.info_h = DEFAULT_H
        self.info_locked = False

        # Head joint angles (radians) from /joint_states
        self.head_yaw = 0.0
        self.head_pitch = 0.0
        self.got_joints = False

        # Latest stereo depth frame (544x448 mono16, mm)
        self.depth_img = None
        self.depth_stamp = 0.0
        self.got_first_rgb = False
        self.got_first_depth = False

        # Rolling motion history & FPS tracking
        self.pos_history = deque()          # (ros_stamp, x, y, z)
        self.px_history = deque(maxlen=12)  # (u, v)
        self.last_seen_stamp = 0.0
        self.last_dir = ""
        self.last_log_mono = 0.0
        self.fps_times = deque(maxlen=20)

        self.frame_lock = threading.Lock()
        self.latest_jpeg = None

        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        self.create_subscription(Image, args.rgb, self.rgb_cb, sensor_qos)
        self.create_subscription(Image, args.depth, self.depth_cb, sensor_qos)
        self.create_subscription(CameraInfo, args.info, self.info_cb, sensor_qos)
        if self.frame_mode == "trunk":
            self.create_subscription(JointState, args.joints, self.joint_cb, sensor_qos)

        precision = "FP16" if self.use_half else "FP32"
        dev_str = f"CUDA:{self.device} ({precision})" if self.use_cuda else "CPU (FP32)"
        self.get_logger().info(
            f"Ready | Inference={dev_str} | imgsz={self.imgsz} | "
            f"CPU cores={pinned} (Core 5 protected) | Frame={self.frame_mode}"
        )

    def info_cb(self, msg: CameraInfo):
        if not self.info_locked and msg.k[0] > 0.0:
            self.fx = float(msg.k[0])
            self.cx = float(msg.k[2])
            self.fy = float(msg.k[4])
            self.cy = float(msg.k[5])
            self.info_w = msg.width
            self.info_h = msg.height
            self.info_locked = True
            self.get_logger().info(
                f"CameraInfo confirmed ({self.info_w}x{self.info_h}): "
                f"fx={self.fx:.2f}, fy={self.fy:.2f}, cx={self.cx:.2f}, cy={self.cy:.2f}"
            )

    def joint_cb(self, msg: JointState):
        for name, pos in zip(msg.name, msg.position):
            if name == "aahead_yaw_joint":
                self.head_yaw = float(pos)
                self.got_joints = True
            elif name == "aahead_pitch_joint":
                self.head_pitch = float(pos)
                self.got_joints = True

    def depth_cb(self, msg: Image):
        try:
            enc = msg.encoding.lower()
            h, w = msg.height, msg.width
            if enc in ("mono16", "16uc1"):
                dtype = ">u2" if msg.is_bigendian else "<u2"
                expected_row = w * 2
                if msg.step == expected_row or msg.step == 0:
                    depth = np.frombuffer(msg.data, dtype=dtype, count=h * w).reshape((h, w))
                else:
                    raw = np.frombuffer(msg.data, dtype=np.uint8)
                    sliced = np.ascontiguousarray(raw[: h * msg.step].reshape((h, msg.step))[:, :expected_row])
                    depth = np.frombuffer(sliced, dtype=dtype).reshape((h, w))
            elif enc == "32fc1":
                dtype = ">f4" if msg.is_bigendian else "<f4"
                depth = np.frombuffer(msg.data, dtype=dtype, count=h * w).reshape((h, w))
            else:
                return

            self.depth_img = depth
            self.depth_stamp = stamp_to_sec(msg.header.stamp)
            if not self.got_first_depth:
                self.got_first_depth = True
                self.get_logger().info(
                    f"First depth frame: {w}x{h} ({msg.encoding})"
                )
        except Exception as exc:
            self.get_logger().warn(f"Depth decode error: {exc}")

    def decode_rgb(self, msg: Image) -> np.ndarray:
        enc = msg.encoding.lower()
        h, w = msg.height, msg.width
        raw = np.frombuffer(msg.data, dtype=np.uint8)

        if enc in ("nv12", "nv21"):
            rows = h * 3 // 2
            if msg.step > w and raw.size >= rows * msg.step:
                yuv = np.ascontiguousarray(raw[: rows * msg.step].reshape((rows, msg.step))[:, :w])
            else:
                yuv = raw[: rows * w].reshape((rows, w))
            code = cv2.COLOR_YUV2BGR_NV12 if enc == "nv12" else cv2.COLOR_YUV2BGR_NV21
            return cv2.cvtColor(yuv, code)

        if enc == "bgr8":
            return raw[: h * w * 3].reshape((h, w, 3)).copy()
        if enc == "rgb8":
            return cv2.cvtColor(raw[: h * w * 3].reshape((h, w, 3)), cv2.COLOR_RGB2BGR)

        raise ValueError(f"Unsupported RGB encoding: {msg.encoding}")

    def deproject_optical(self, u: int, v: int, rgb_w: int, rgb_h: int):
        if self.depth_img is None:
            return None

        dh, dw = self.depth_img.shape[:2]
        du = int(np.clip(u * dw / rgb_w, 0, dw - 1))
        dv = int(np.clip(v * dh / rgb_h, 0, dh - 1))

        # 5x5 median patch filters single-pixel stereo depth holes
        patch = self.depth_img[max(0, dv - 2):min(dh, dv + 3), max(0, du - 2):min(dw, du + 3)]
        if patch.size == 0:
            return None

        if self.depth_img.dtype == np.uint16:
            # mono16 depth from StereoNetNode is in millimeters
            valid = patch[(patch > 100) & (patch < 15000)].astype(np.float32) / 1000.0
        else:
            valid = patch[np.isfinite(patch) & (patch > 0.1) & (patch < 15.0)].astype(np.float32)

        if valid.size == 0:
            return None

        z_opt = float(np.median(valid))
        sx = self.info_w / float(rgb_w)
        sy = self.info_h / float(rgb_h)
        x_opt = ((u * sx) - self.cx) * z_opt / self.fx
        y_opt = ((v * sy) - self.cy) * z_opt / self.fy
        return x_opt, y_opt, z_opt

    def to_trunk_frame(self, x_opt: float, y_opt: float, z_opt: float):
        """
        Convert head_color_optical_frame (X right, Y down, Z forward)
        to robot trunk orientation (X forward, Y left, Z up) using
        URDF optical rotation rpy=(-pi/2, 0, -pi/2) + head pitch/yaw.
        """
        x_pitch = z_opt + CAM_OFFSET_X
        y_pitch = -x_opt + CAM_OFFSET_Y
        z_pitch = -y_opt + CAM_OFFSET_Z

        cp, sp = math.cos(self.head_pitch), math.sin(self.head_pitch)
        cy, sy = math.cos(self.head_yaw), math.sin(self.head_yaw)

        # Rotate by aahead_pitch_joint (around Y)
        x1 = cp * x_pitch + sp * z_pitch
        y1 = y_pitch
        z1 = -sp * x_pitch + cp * z_pitch

        # Rotate by aahead_yaw_joint (around Z)
        x_fwd = cy * x1 - sy * y1
        y_left = sy * x1 + cy * y1
        z_up = z1
        return x_fwd, y_left, z_up

    def estimate_motion(self, stamp: float, pos):
        if stamp - self.last_seen_stamp > 0.6 or stamp < self.last_seen_stamp:
            self.pos_history.clear()
            self.px_history.clear()

        self.last_seen_stamp = stamp
        self.pos_history.append((stamp, pos[0], pos[1], pos[2]))

        while self.pos_history and (stamp - self.pos_history[0][0]) > self.window:
            self.pos_history.popleft()

        if len(self.pos_history) < 3:
            return "TRACKING...", (0.0, 0.0, 0.0), 0.0

        data = np.array(self.pos_history, dtype=np.float64)
        t = data[:, 0]
        if (t[-1] - t[0]) < 0.10:
            return "TRACKING...", (0.0, 0.0, 0.0), 0.0

        tc = t - t.mean()
        denom = float(np.dot(tc, tc))
        if denom < 1e-6:
            return "STATIONARY", (0.0, 0.0, 0.0), 0.0

        v0 = float(np.dot(tc, data[:, 1]) / denom)
        v1 = float(np.dot(tc, data[:, 2]) / denom)
        v2 = float(np.dot(tc, data[:, 3]) / denom)
        speed = math.sqrt(v0 * v0 + v1 * v1 + v2 * v2)

        dirs = []
        th = self.speed_thresh
        if self.frame_mode == "trunk":
            # pos = (Forward, Left, Up)
            if v1 > th:
                dirs.append("LEFT")
            elif v1 < -th:
                dirs.append("RIGHT")
            if v2 > th:
                dirs.append("UP")
            elif v2 < -th:
                dirs.append("DOWN")
            if v0 > th:
                dirs.append("AWAY")
            elif v0 < -th:
                dirs.append("TOWARD")
        else:
            # pos = optical (Right, Down, Forward)
            if v0 > th:
                dirs.append("RIGHT")
            elif v0 < -th:
                dirs.append("LEFT")
            if v1 > th:
                dirs.append("DOWN")
            elif v1 < -th:
                dirs.append("UP")
            if v2 > th:
                dirs.append("AWAY")
            elif v2 < -th:
                dirs.append("TOWARD")

        direction = " + ".join(dirs) if dirs else "STATIONARY"
        return direction, (v0, v1, v2), speed

    def rgb_cb(self, msg: Image):
        mono_now = time.monotonic()
        self.fps_times.append(mono_now)
        fps = (
            (len(self.fps_times) - 1) / (self.fps_times[-1] - self.fps_times[0])
            if len(self.fps_times) >= 2 and self.fps_times[-1] > self.fps_times[0]
            else 0.0
        )

        frame = self.decode_rgb(msg)
        if not self.got_first_rgb:
            self.got_first_rgb = True
            self.get_logger().info(f"First RGB frame: {msg.width}x{msg.height} ({msg.encoding})")

        rgb_h, rgb_w = frame.shape[:2]
        stamp = stamp_to_sec(msg.header.stamp)

        results = self.model(
            frame,
            classes=[32],
            conf=self.conf,
            imgsz=self.imgsz,
            device=self.device,
            half=self.use_half,
            verbose=False,
        )
        boxes = results[0].boxes

        line1 = f"NO BALL DETECTED | {fps:.1f} FPS"
        line2 = (
            f"FRAME:{self.frame_mode} | head(yaw:{self.head_yaw:+.2f} pitch:{self.head_pitch:+.2f})"
            if self.frame_mode == "trunk"
            else "FRAME:camera_optical"
        )
        hud_color = (180, 180, 180)

        if len(boxes) > 0:
            best = max(boxes, key=lambda b: float(b.conf[0]))
            x1, y1, x2, y2 = map(int, best.xyxy[0].tolist())
            conf = float(best.conf[0])
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

            opt = self.deproject_optical(cx, cy, rgb_w, rgb_h)
            if opt is not None:
                pos = self.to_trunk_frame(*opt) if self.frame_mode == "trunk" else opt
                direction, vel, speed = self.estimate_motion(stamp, pos)
                self.px_history.append((cx, cy))

                line1 = f"DIR: {direction} ({speed:.2f} m/s) | {fps:.1f} FPS"
                if self.frame_mode == "trunk":
                    line2 = f"FWD:{pos[0]:.2f}m LEFT:{pos[1]:+.2f}m UP:{pos[2]:+.2f}m | conf:{conf:.2f}"
                else:
                    line2 = f"X:{pos[0]:+.2f}m Y:{pos[1]:+.2f}m Z:{pos[2]:.2f}m | conf:{conf:.2f}"

                hud_color = (0, 255, 255) if direction != "STATIONARY" else (0, 255, 0)

                if direction != self.last_dir or (mono_now - self.last_log_mono) >= 0.25:
                    if self.frame_mode == "trunk":
                        print(
                            f"[{direction:<22}] {speed:.2f} m/s | "
                            f"v(F,L,U)=({vel[0]:+.2f},{vel[1]:+.2f},{vel[2]:+.2f}) | "
                            f"pos=({pos[0]:.2f},{pos[1]:+.2f},{pos[2]:+.2f}m) | {fps:.1f}fps",
                            flush=True,
                        )
                    else:
                        print(
                            f"[{direction:<22}] {speed:.2f} m/s | "
                            f"v(X,Y,Z)=({vel[0]:+.2f},{vel[1]:+.2f},{vel[2]:+.2f}) | "
                            f"pos=({pos[0]:+.2f},{pos[1]:+.2f},{pos[2]:.2f}m) | {fps:.1f}fps",
                            flush=True,
                        )
                    self.last_dir = direction
                    self.last_log_mono = mono_now
            else:
                line1 = f"BALL {conf:.2f} (waiting depth) | {fps:.1f} FPS"

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)

            pts = list(self.px_history)
            for i in range(1, len(pts)):
                cv2.line(frame, pts[i - 1], pts[i], (0, 255, 255), 2)
            if len(pts) >= 4:
                dx = pts[-1][0] - pts[0][0]
                dy = pts[-1][1] - pts[0][1]
                if math.hypot(dx, dy) > 10:
                    tip = (int(cx + dx * 1.5), int(cy + dy * 1.5))
                    cv2.arrowedLine(frame, (cx, cy), tip, (0, 165, 255), 2, tipLength=0.3)

        elif (stamp - self.last_seen_stamp) > 0.6 and self.pos_history:
            self.pos_history.clear()
            self.px_history.clear()
            if self.last_dir != "LOST":
                print("[BALL LOST             ]", flush=True)
                self.last_dir = "LOST"

        # Compact 2-line banner sized specifically for 544px width
        cv2.rectangle(frame, (0, 0), (rgb_w, 46), (0, 0, 0), -1)
        cv2.putText(frame, line1, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, hud_color, 1, cv2.LINE_AA)
        cv2.putText(frame, line2, (8, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1, cv2.LINE_AA)

        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if ok:
            with self.frame_lock:
                self.latest_jpeg = buf.tobytes()


def start_mjpeg_server(node: K1BallViewer, port: int):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def do_GET(self):
            if self.path == "/":
                html = (
                    b'<html><body style="margin:0;background:#111;display:flex;justify-content:center;">'
                    b'<img src="/stream" style="width:100%;max-width:800px;"/>'
                    b"</body></html>"
                )
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return

            if self.path == "/stream":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    while True:
                        with node.frame_lock:
                            jpg = node.latest_jpeg
                        if jpg is None:
                            time.sleep(0.03)
                            continue
                        self.wfile.write(
                            b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                            + str(len(jpg)).encode()
                            + b"\r\n\r\n"
                            + jpg
                            + b"\r\n"
                        )
                        time.sleep(0.03)
                except (BrokenPipeError, ConnectionResetError):
                    return

            self.send_error(404)

    server = ReusableHTTPServer(("0.0.0.0", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rgb", default="/boostercamera/head/rgb")
    parser.add_argument("--depth", default="/boostercamera/head/depth")
    parser.add_argument("--info", default="/boostercamera/head/rgb/camera_info")
    parser.add_argument("--joints", default="/joint_states")
    parser.add_argument("--weights", default="/home/booster/yolov8n.pt")
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--native-size", action="store_true", default=True)
    parser.add_argument("--imgsz", type=int, default=544)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu"])
    parser.add_argument("--fp32", action="store_true", help="Disable FP16 on CUDA")
    parser.add_argument("--cores", default="", help="Override CPU affinity (Core 5 is always excluded)")
    parser.add_argument("--frame", default="trunk", choices=["trunk", "camera"], help="Coordinate frame for direction")
    parser.add_argument("--window", type=float, default=0.35, help="Velocity smoothing window (s)")
    parser.add_argument("--speed-thresh", type=float, default=0.15, help="Min axis speed (m/s)")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    rclpy.init()
    node = K1BallViewer(args)
    start_mjpeg_server(node, args.port)
    node.get_logger().info(f"Open in Windows browser: http://192.168.14.80:{args.port}")
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()