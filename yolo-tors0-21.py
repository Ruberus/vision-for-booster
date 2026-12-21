#!/usr/bin/env python3
"""
Booster K1 RoboCup Ball Perception & Tracking Node (k1_ball_tracker.py)

Pipeline:
  1. CPU core affinity isolation (leaving core 5 free for walking/balance)
  2. Timestamp-matched RGB (nv12/bgr8/rgb8) + Depth (mono16/16UC1/32FC1)
     + CameraInfo + JointStates + IMU + Odometry
  3. Decoupled inference worker (YOLO26 .pt or TensorRT FP16 .engine)
  4. Size-aware confidence + geometric sanity filters (aspect ratio, size/depth, height)
  5. Hybrid 3D localization: Stereo Depth + Ground-Plane Ray Intersection + Size Fallback
  6. IMU-stabilized base_footprint transform + Ego-Motion-Compensated 2D Friction Kalman Filter
  7. ROS 2 perception outputs (/ball_state, /ball_velocity, /ball_kick_target, /head_target_offset)
  8. Optional MJPEG debug web server (--no-stream to disable during matches)
"""

import argparse
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import math
import os
import threading
import time
from typing import Optional, Tuple

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from geometry_msgs.msg import PointStamped, PoseStamped, TwistStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import CameraInfo, Image, Imu, JointState
import torch
from ultralytics import YOLO

try:
    import message_filters
    HAS_MESSAGE_FILTERS = True
except ImportError:
    HAS_MESSAGE_FILTERS = False


# Optical frame (+X right, +Y down, +Z forward) -> ROS frame (+X forward, +Y left, +Z up)
R_OPT_TO_ROS = np.array(
    [
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
    ],
    dtype=np.float64,
)


# ---------------------------------------------------------------------------
# Geometry & Math Helpers
# ---------------------------------------------------------------------------

def stamp_to_sec(stamp) -> float:
    """Convert ROS 2 Time stamp to float seconds; fallback to wall clock if 0."""
    t = float(stamp.sec) + float(stamp.nanosec) * 1e-9
    return t if t > 0.0 else time.time()


def rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def quat_to_rpy(x: float, y: float, z: float, w: float) -> Tuple[float, float, float]:
    """Convert quaternion (x, y, z, w) to (roll, pitch, yaw) in radians (ZYX)."""
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.asin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


def foot_to_odom_2d(
    xf: float, yf: float, ox: float, oy: float, oyaw: float
) -> Tuple[float, float]:
    c, s = math.cos(oyaw), math.sin(oyaw)
    return ox + c * xf - s * yf, oy + s * xf + c * yf


def odom_to_foot_2d(
    xo: float, yo: float, ox: float, oy: float, oyaw: float
) -> Tuple[float, float]:
    c, s = math.cos(oyaw), math.sin(oyaw)
    dx, dy = xo - ox, yo - oy
    return c * dx + s * dy, -s * dx + c * dy


def odom_vel_to_foot_2d(vxo: float, vyo: float, oyaw: float) -> Tuple[float, float]:
    c, s = math.cos(oyaw), math.sin(oyaw)
    return c * vxo + s * vyo, -s * vxo + c * vyo


def configure_runtime_affinity(use_cuda: bool, cores_arg: Optional[str]) -> list:
    """
    Pin CPU cores so vision inference never interferes with Booster K1's
    walking/balancing control loop (core 5).
    """
    if cores_arg:
        cores = [int(c.strip()) for c in cores_arg.split(",") if c.strip()]
    else:
        cores = [4] if use_cuda else [0, 1, 2, 3]

    try:
        os.sched_setaffinity(0, set(cores))
    except (AttributeError, OSError) as exc:
        print(f"[WARN] Could not set CPU affinity to {cores}: {exc}")

    torch.set_num_threads(max(1, len(cores)))
    cv2.setNumThreads(max(1, min(2, len(cores))))
    return cores


# ---------------------------------------------------------------------------
# Ego-Motion-Compensated 2D Friction Kalman Filter (RoboCup Standard)
# ---------------------------------------------------------------------------

class RoboCupBallKalman2D:
    """
    Tracks [x, y, vx, vy]^T in a world/odom ground-plane frame with:
      - Rolling turf friction deceleration (mu * g)
      - Distance-dependent, camera-ray-aligned observation covariance R
      - Mahalanobis outlier gating (with 3-frame consecutive re-lock)
      - Joseph-form covariance update for numerical stability
      - Coasting through brief YOLO dropouts / motion blur
    """

    def __init__(
        self,
        friction_mu: float = 0.06,
        process_accel_std: float = 1.5,
        max_coast_sec: float = 1.0,
        gate_chi2: float = 16.0,
    ):
        self.mu_g = friction_mu * 9.81
        self.sigma_a = process_accel_std
        self.max_coast_sec = max_coast_sec
        self.gate_chi2 = gate_chi2

        self.x = np.zeros((4, 1), dtype=np.float64)
        self.P = np.eye(4, dtype=np.float64) * 1.0
        self.H = np.array(
            [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64
        )

        self.initialized = False
        self.last_predict_t: Optional[float] = None
        self.last_meas_t: Optional[float] = None
        self.consecutive_outliers = 0

    def reset(self):
        self.initialized = False
        self.last_predict_t = None
        self.last_meas_t = None
        self.consecutive_outliers = 0

    def is_active(self, now_t: float) -> bool:
        if not self.initialized or self.last_meas_t is None:
            return False
        return (now_t - self.last_meas_t) <= self.max_coast_sec

    def predict(self, now_t: float) -> bool:
        """Advance state to now_t using rolling turf-friction kinematics."""
        if not self.initialized:
            return False

        if self.last_predict_t is None:
            self.last_predict_t = now_t
            return True

        dt = now_t - self.last_predict_t
        if dt < 0.0 or dt > 1.5:
            self.reset()
            return False
        if dt < 1e-4:
            return True

        self.last_predict_t = now_t

        if self.last_meas_t is not None and (now_t - self.last_meas_t) > self.max_coast_sec:
            self.reset()
            return False

        vx = float(self.x[2, 0])
        vy = float(self.x[3, 0])
        speed = math.hypot(vx, vy)

        if speed > 1e-3 and self.mu_g > 0.0:
            t_stop = speed / self.mu_g
            tau = min(dt, t_stop)
            ux, uy = vx / speed, vy / speed
            disp = speed * tau - 0.5 * self.mu_g * (tau ** 2)
            new_speed = max(0.0, speed - self.mu_g * dt)
            self.x[0, 0] += ux * disp
            self.x[1, 0] += uy * disp
            self.x[2, 0] = ux * new_speed
            self.x[3, 0] = uy * new_speed
            decay = new_speed / speed
        else:
            self.x[0, 0] += vx * dt
            self.x[1, 0] += vy * dt
            self.x[2, 0] = 0.0
            self.x[3, 0] = 0.0
            decay = 1.0

        F = np.array(
            [
                [1.0, 0.0, dt, 0.0],
                [0.0, 1.0, 0.0, dt],
                [0.0, 0.0, decay, 0.0],
                [0.0, 0.0, 0.0, decay],
            ],
            dtype=np.float64,
        )
        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt2 * dt2
        q = self.sigma_a ** 2
        Q = q * np.array(
            [
                [0.25 * dt4, 0.0, 0.5 * dt3, 0.0],
                [0.0, 0.25 * dt4, 0.0, 0.5 * dt3],
                [0.5 * dt3, 0.0, dt2, 0.0],
                [0.0, 0.5 * dt3, 0.0, dt2],
            ],
            dtype=np.float64,
        )
        self.P = F @ self.P @ F.T + Q
        return True

    @staticmethod
    def build_measurement_R(
        range_m: float, bearing_odom: float, source: str
    ) -> np.ndarray:
        """
        Anisotropic observation covariance R aligned with the camera ray
        (tight laterally, wider radially with range), rotated into odom.
        """
        r = max(0.25, range_m)
        if source == "STEREO":
            sigma_rad = 0.025 + 0.025 * (r ** 2)
            sigma_lat = 0.015 + 0.015 * r
        elif source == "GROUND":
            sigma_rad = 0.03 + 0.045 * (r ** 2)
            sigma_lat = 0.015 + 0.02 * r
        else:
            sigma_rad = 0.08 + 0.08 * (r ** 2)
            sigma_lat = 0.03 + 0.03 * r

        R_local = np.diag([sigma_rad ** 2, sigma_lat ** 2])
        c, s = math.cos(bearing_odom), math.sin(bearing_odom)
        rot = np.array([[c, -s], [s, c]], dtype=np.float64)
        return rot @ R_local @ rot.T

    def update(
        self,
        now_t: float,
        meas_xy_odom: Tuple[float, float],
        range_m: float,
        bearing_odom: float,
        source: str,
    ) -> bool:
        """Assimilate a new 2D odom observation. Returns True if accepted."""
        z = np.array([[meas_xy_odom[0]], [meas_xy_odom[1]]], dtype=np.float64)
        R = self.build_measurement_R(range_m, bearing_odom, source)

        if not self.initialized:
            self.x = np.array([[z[0, 0]], [z[1, 0]], [0.0], [0.0]], dtype=np.float64)
            self.P = np.diag([R[0, 0] + 0.05, R[1, 1] + 0.05, 1.5, 1.5])
            self.initialized = True
            self.last_predict_t = now_t
            self.last_meas_t = now_t
            self.consecutive_outliers = 0
            return True

        y = z - (self.H @ self.x)
        S = self.H @ self.P @ self.H.T + R
        try:
            S_inv = np.linalg.inv(S)
        except np.linalg.LinAlgError:
            return False

        maha_sq = float((y.T @ S_inv @ y)[0, 0])
        if maha_sq > self.gate_chi2:
            self.consecutive_outliers += 1
            if self.consecutive_outliers >= 3:
                self.x = np.array([[z[0, 0]], [z[1, 0]], [0.0], [0.0]], dtype=np.float64)
                self.P = np.diag([R[0, 0] + 0.05, R[1, 1] + 0.05, 1.5, 1.5])
                self.last_meas_t = now_t
                self.consecutive_outliers = 0
                return True
            return False

        self.consecutive_outliers = 0
        K = self.P @ self.H.T @ S_inv
        self.x = self.x + (K @ y)

        I = np.eye(4, dtype=np.float64)
        IKH = I - (K @ self.H)
        self.P = IKH @ self.P @ IKH.T + K @ R @ K.T
        self.last_meas_t = now_t
        return True

    def get_state_odom(self) -> Tuple[float, float, float, float]:
        return (
            float(self.x[0, 0]),
            float(self.x[1, 0]),
            float(self.x[2, 0]),
            float(self.x[3, 0]),
        )

    def predict_kick_point_foot(
        self,
        ox: float,
        oy: float,
        oyaw: float,
        kick_delay_s: float,
    ) -> Tuple[float, float]:
        """Predict (x_kick, y_kick) in base_footprint after kick_delay_s."""
        xo, yo, vxo, vyo = self.get_state_odom()
        speed = math.hypot(vxo, vyo)
        if speed > 1e-3 and self.mu_g > 0.0 and kick_delay_s > 0.0:
            tau = min(kick_delay_s, speed / self.mu_g)
            disp = speed * tau - 0.5 * self.mu_g * (tau ** 2)
            xo_fut = xo + (vxo / speed) * disp
            yo_fut = yo + (vyo / speed) * disp
        else:
            xo_fut = xo + vxo * kick_delay_s
            yo_fut = yo + vyo * kick_delay_s
        return odom_to_foot_2d(xo_fut, yo_fut, ox, oy, oyaw)


# ---------------------------------------------------------------------------
# Background MJPEG Web Server
# ---------------------------------------------------------------------------

def start_mjpeg_server(node: "K1BallTracker", port: int) -> ThreadingHTTPServer:
    class MJPEGHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                html = (
                    "<html><body style='margin:0;background:#111;display:flex;"
                    "justify-content:center;align-items:center;height:100vh;'>"
                    "<img src='/stream.mjpg' style='max-width:100%;max-height:100%;'/>"
                    "</body></html>"
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return

            if self.path == "/stream.mjpg":
                self.send_response(200)
                self.send_header("Age", "0")
                self.send_header("Cache-Control", "no-cache, private")
                self.send_header("Pragma", "no-cache")
                self.send_header(
                    "Content-Type", "multipart/x-mixed-replace; boundary=FRAME"
                )
                self.end_headers()
                try:
                    while rclpy.ok():
                        jpg = node.get_latest_jpeg()
                        if jpg is None:
                            time.sleep(0.03)
                            continue
                        self.wfile.write(b"--FRAME\r\n")
                        self.send_header("Content-Type", "image/jpeg")
                        self.send_header("Content-Length", str(len(jpg)))
                        self.end_headers()
                        self.wfile.write(jpg)
                        self.wfile.write(b"\r\n")
                        time.sleep(0.02)
                except (BrokenPipeError, ConnectionResetError):
                    pass
                return

            self.send_error(404)

    server = ThreadingHTTPServer(("0.0.0.0", port), MJPEGHandler)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    return server


# ---------------------------------------------------------------------------
# Main ROS 2 Perception Node
# ---------------------------------------------------------------------------

class K1BallTracker(Node):
    def __init__(self, args: argparse.Namespace):
        super().__init__("k1_ball_tracker")
        self.args = args

        # Device & precision setup (safe for both .pt and TensorRT .engine)
        self.is_engine = str(args.weights).lower().endswith(".engine")
        cuda_available = torch.cuda.is_available()
        if args.device == "cpu":
            self.device = "cpu"
            self.use_cuda = False
        elif args.device == "auto":
            self.device = 0 if cuda_available else "cpu"
            self.use_cuda = cuda_available
        else:
            self.device = args.device
            self.use_cuda = cuda_available and str(args.device).lower() != "cpu"

        if self.is_engine and args.native_size:
            self.get_logger().warn(
                "--native-size ignored for TensorRT .engine; using --imgsz=%d"
                % args.imgsz
            )

        self.use_half = self.use_cuda and (not args.fp32) and (not self.is_engine)
        self.cores = configure_runtime_affinity(self.use_cuda, args.cores)
        self.get_logger().info(
            f"Loading {args.weights} | device={self.device} | "
            f"engine={self.is_engine} | half={self.use_half} | cores={self.cores}"
        )

        self.model = YOLO(args.weights, task="detect")
        if (not self.is_engine) and self.use_cuda:
            self.model.to("cuda")

        # Default Booster K1 stereo intrinsics (overwritten by first live CameraInfo)
        self._info_lock = threading.Lock()
        self.fx = 260.0
        self.fy = 260.0
        self.cx = 272.0
        self.cy = 224.0
        self.info_w = 544
        self.info_h = 448
        self.have_info = False

        # Physical geometry (calibrate in WALK stance with floor tape test)
        self.ball_diameter = float(args.ball_diameter)
        self.ball_radius = 0.5 * self.ball_diameter
        self.trunk_height = float(args.trunk_height)
        self.cam_pitch_cal = math.radians(float(args.cam_pitch_offset_deg))
        self.cam_offset = np.array(
            [float(v) for v in args.cam_offset.split(",")], dtype=np.float64
        )

        # Shared robot kinematic + odometry state
        self._state_lock = threading.Lock()
        self.head_yaw = 0.0
        self.head_pitch = 0.0
        self.torso_roll = 0.0
        self.torso_pitch = 0.0
        self.odom_x = 0.0
        self.odom_y = 0.0
        self.odom_yaw = 0.0

        # Timestamp-indexed depth ring buffer
        self._depth_lock = threading.Lock()
        self._depth_buf: deque = deque(maxlen=12)

        # Decoupled inference worker slot (holds only the newest RGB frame)
        self._frame_cond = threading.Condition()
        self._pending_item = None
        self._stop_worker = False

        # Latest MJPEG frame
        self._jpeg_lock = threading.Lock()
        self._latest_jpeg: Optional[bytes] = None

        # Kalman Filter + HUD history
        self.kf = RoboCupBallKalman2D(
            friction_mu=args.friction_mu,
            process_accel_std=args.process_noise,
            max_coast_sec=args.max_coast,
            gate_chi2=args.gate_chi2,
        )
        self.px_history: deque = deque(maxlen=12)
        self.fps_times: deque = deque(maxlen=30)
        self.last_dir_label = "NO_BALL"
        self.last_log_t = 0.0

        sensor_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
        )
        reliable_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
            reliability=ReliabilityPolicy.RELIABLE,
        )

        # Publishers (standard ROS 2 message types)
        self.pub_ball_state = self.create_publisher(PoseStamped, "/ball_state", 10)
        self.pub_ball_vel = self.create_publisher(TwistStamped, "/ball_velocity", 10)
        self.pub_kick_target = self.create_publisher(
            PointStamped, "/ball_kick_target", 10
        )
        self.pub_head_err = self.create_publisher(
            PointStamped, "/head_target_offset", 10
        )

        # Subscriptions
        self.create_subscription(CameraInfo, args.info, self.info_cb, sensor_qos)
        self.create_subscription(CameraInfo, args.info, self.info_cb, reliable_qos)
        self.create_subscription(JointState, args.joints, self.joint_cb, sensor_qos)
        self.create_subscription(Imu, args.imu, self.imu_cb, sensor_qos)
        self.create_subscription(Odometry, args.odom, self.odom_cb, sensor_qos)

        if args.use_sync and HAS_MESSAGE_FILTERS:
            self.get_logger().info("Using message_filters.ApproximateTimeSynchronizer")
            self._sub_rgb_mf = message_filters.Subscriber(
                self, Image, args.rgb, qos_profile=sensor_qos
            )
            self._sub_depth_mf = message_filters.Subscriber(
                self, Image, args.depth, qos_profile=sensor_qos
            )
            self._ats = message_filters.ApproximateTimeSynchronizer(
                [self._sub_rgb_mf, self._sub_depth_mf],
                queue_size=5,
                slop=args.max_depth_age,
            )
            self._ats.registerCallback(self.synced_rgbd_cb)
        else:
            if args.use_sync and not HAS_MESSAGE_FILTERS:
                self.get_logger().warn(
                    "message_filters not installed; using timestamp ring buffer."
                )
            self.create_subscription(Image, args.depth, self.depth_cb, sensor_qos)
            self.create_subscription(Image, args.rgb, self.rgb_cb, sensor_qos)

        self._worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker_thread.start()

        self._http_server = None
        if not args.no_stream:
            self._http_server = start_mjpeg_server(self, args.port)
            self.get_logger().info(f"MJPEG stream live at http://0.0.0.0:{args.port}/")

    def shutdown(self):
        with self._frame_cond:
            self._stop_worker = True
            self._frame_cond.notify_all()
        if self._http_server is not None:
            self._http_server.shutdown()

    def get_latest_jpeg(self) -> Optional[bytes]:
        with self._jpeg_lock:
            return self._latest_jpeg

    # -----------------------------------------------------------------------
    # ROS 2 Callbacks
    # -----------------------------------------------------------------------

    def info_cb(self, msg: CameraInfo):
        if len(msg.k) >= 9 and msg.k[0] > 0.0 and msg.k[4] > 0.0:
            with self._info_lock:
                self.fx = float(msg.k[0])
                self.fy = float(msg.k[4])
                self.cx = float(msg.k[2])
                self.cy = float(msg.k[5])
                if msg.width > 0 and msg.height > 0:
                    self.info_w = int(msg.width)
                    self.info_h = int(msg.height)
                if not self.have_info:
                    self.have_info = True
                    self.get_logger().info(
                        f"Camera intrinsics locked ({self.info_w}x{self.info_h}): "
                        f"fx={self.fx:.1f}, fy={self.fy:.1f}, cx={self.cx:.1f}, cy={self.cy:.1f}"
                    )

    def _get_scaled_intrinsics(
        self, rgb_w: int, rgb_h: int
    ) -> Tuple[float, float, float, float]:
        """Scale CameraInfo intrinsics automatically if RGB and info resolutions differ."""
        with self._info_lock:
            fx, fy, cx, cy = self.fx, self.fy, self.cx, self.cy
            iw, ih = self.info_w, self.info_h
        if iw > 0 and ih > 0 and (iw != rgb_w or ih != rgb_h):
            sx = float(rgb_w) / float(iw)
            sy = float(rgb_h) / float(ih)
            return fx * sx, fy * sy, cx * sx, cy * sy
        return fx, fy, cx, cy

    def joint_cb(self, msg: JointState):
        yaw, pitch = None, None
        for name, pos in zip(msg.name, msg.position):
            low = name.lower()
            if "head" in low and "yaw" in low:
                yaw = float(pos)
            elif "head" in low and "pitch" in low:
                pitch = float(pos)
            elif low in ("aahead_yaw", "neck_yaw", "yaw_joint"):
                yaw = float(pos)
            elif low in ("head_pitch", "neck_pitch", "pitch_joint"):
                pitch = float(pos)
        with self._state_lock:
            if yaw is not None:
                self.head_yaw = yaw
            if pitch is not None:
                self.head_pitch = pitch

    def imu_cb(self, msg: Imu):
        q = msg.orientation
        if (q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w) < 1e-6:
            return
        roll, pitch, _ = quat_to_rpy(q.x, q.y, q.z, q.w)
        with self._state_lock:
            self.torso_roll = roll
            self.torso_pitch = pitch

    def odom_cb(self, msg: Odometry):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        _, _, yaw = quat_to_rpy(q.x, q.y, q.z, q.w)
        with self._state_lock:
            self.odom_x = float(p.x)
            self.odom_y = float(p.y)
            self.odom_yaw = yaw

    def _decode_depth(self, msg: Image) -> Optional[np.ndarray]:
        try:
            h, w = int(msg.height), int(msg.width)
            enc = msg.encoding.lower()
            endian = ">" if msg.is_bigendian else "<"

            if "32fc1" in enc:
                dtype = np.dtype(f"{endian}f4")
                bpp = 4
            elif "16uc1" in enc or "mono16" in enc:
                dtype = np.dtype(f"{endian}u2")
                bpp = 2
            else:
                self.get_logger().warn(f"Unsupported depth encoding: {msg.encoding}")
                return None

            expected_row = w * bpp
            raw = np.frombuffer(msg.data, dtype=np.uint8)
            if msg.step == expected_row:
                arr = raw.view(dtype).reshape((h, w))
            elif msg.step > expected_row:
                arr = raw.reshape((h, msg.step))[:, :expected_row].copy()
                arr = arr.view(dtype).reshape((h, w))
            else:
                return None
            return arr
        except Exception as exc:
            self.get_logger().warn(f"Corrupted depth frame skipped: {exc}")
            return None

    def _decode_rgb(self, msg: Image) -> Optional[np.ndarray]:
        try:
            h, w = int(msg.height), int(msg.width)
            enc = msg.encoding.lower()
            raw = np.frombuffer(msg.data, dtype=np.uint8)

            if enc == "nv12":
                yuv = raw.reshape((int(h * 3 // 2), w))
                return cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_NV12)
            if enc == "bgr8":
                return raw.reshape((h, msg.step))[:, : w * 3].reshape((h, w, 3)).copy()
            if enc == "rgb8":
                rgb = raw.reshape((h, msg.step))[:, : w * 3].reshape((h, w, 3))
                return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            if enc == "bgra8":
                bgra = raw.reshape((h, msg.step))[:, : w * 4].reshape((h, w, 4))
                return cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)
            if enc == "rgba8":
                rgba = raw.reshape((h, msg.step))[:, : w * 4].reshape((h, w, 4))
                return cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)

            self.get_logger().warn(f"Unsupported RGB encoding: {msg.encoding}")
            return None
        except Exception as exc:
            self.get_logger().warn(f"Corrupted RGB frame skipped: {exc}")
            return None

    def depth_cb(self, msg: Image):
        arr = self._decode_depth(msg)
        if arr is None:
            return
        t_d = stamp_to_sec(msg.header.stamp)
        with self._depth_lock:
            self._depth_buf.append((t_d, arr))

    def _match_depth(self, t_rgb: float) -> Optional[np.ndarray]:
        with self._depth_lock:
            if not self._depth_buf:
                return None
            best_dt = float("inf")
            best_arr = None
            for t_d, arr in self._depth_buf:
                dt = abs(t_rgb - t_d)
                if dt < best_dt:
                    best_dt = dt
                    best_arr = arr
        return best_arr if best_dt <= self.args.max_depth_age else None

    def _enqueue_frame(self, msg_rgb: Image, depth_arr: Optional[np.ndarray]):
        bgr = self._decode_rgb(msg_rgb)
        if bgr is None:
            return
        t_rgb = stamp_to_sec(msg_rgb.header.stamp)
        if depth_arr is None:
            depth_arr = self._match_depth(t_rgb)

        with self._state_lock:
            robot_state = (
                self.head_yaw,
                self.head_pitch,
                self.torso_roll,
                self.torso_pitch,
                self.odom_x,
                self.odom_y,
                self.odom_yaw,
            )

        with self._frame_cond:
            self._pending_item = (t_rgb, msg_rgb.header.stamp, bgr, depth_arr, robot_state)
            self._frame_cond.notify()

    def rgb_cb(self, msg: Image):
        self._enqueue_frame(msg, None)

    def synced_rgbd_cb(self, msg_rgb: Image, msg_depth: Image):
        depth_arr = self._decode_depth(msg_depth)
        self._enqueue_frame(msg_rgb, depth_arr)

    # -----------------------------------------------------------------------
    # Geometry: Transforms, Dynamic Depth Patch, & 3-Tier Hybrid 3D Fusion
    # -----------------------------------------------------------------------

    def _camera_pose_in_footprint(
        self, head_yaw: float, head_pitch: float, torso_roll: float, torso_pitch: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        R_head = rot_z(head_yaw) @ rot_y(head_pitch)
        R_torso = rot_y(torso_pitch) @ rot_x(torso_roll)
        R_opt_to_foot = R_torso @ R_head @ rot_y(self.cam_pitch_cal) @ R_OPT_TO_ROS

        cam_in_trunk = R_head @ self.cam_offset
        p_cam_in_foot = np.array([0.0, 0.0, self.trunk_height], dtype=np.float64) + (
            R_torso @ cam_in_trunk
        )
        return R_opt_to_foot, p_cam_in_foot

    def _sample_stereo_depth(
        self,
        depth_map: Optional[np.ndarray],
        u: float,
        v: float,
        rgb_w: int,
        rgb_h: int,
        box_w: float,
    ) -> Optional[float]:
        if depth_map is None or rgb_w <= 0 or rgb_h <= 0:
            return None

        dh, dw = depth_map.shape[:2]
        du = max(0, min(dw - 1, int(round(u * (dw / float(rgb_w))))))
        dv = max(0, min(dh - 1, int(round(v * (dh / float(rgb_h))))))

        scaled_box_w = box_w * (dw / float(rgb_w))
        half_patch = max(1, min(5, int(round(scaled_box_w * 0.15))))

        patch = depth_map[
            max(0, dv - half_patch) : min(dh, dv + half_patch + 1),
            max(0, du - half_patch) : min(dw, du + half_patch + 1),
        ]

        if patch.dtype == np.uint16:
            valid = patch[(patch >= 100) & (patch <= 15000)]
            if valid.size == 0:
                return None
            return float(np.median(valid)) / 1000.0

        valid = patch[np.isfinite(patch) & (patch >= 0.1) & (patch <= 15.0)]
        if valid.size == 0:
            return None
        return float(np.median(valid))

    @staticmethod
    def _deproject_optical(
        u: float, v: float, z_opt: float, intr: Tuple[float, float, float, float]
    ) -> np.ndarray:
        fx, fy, cx, cy = intr
        return np.array(
            [(u - cx) * z_opt / fx, (v - cy) * z_opt / fy, z_opt], dtype=np.float64
        )

    def _ground_plane_intersect(
        self,
        u: float,
        v: float,
        intr: Tuple[float, float, float, float],
        R_opt_to_foot: np.ndarray,
        p_cam_in_foot: np.ndarray,
    ) -> Optional[np.ndarray]:
        fx, fy, cx, cy = intr
        ray_opt = np.array([(u - cx) / fx, (v - cy) / fy, 1.0], dtype=np.float64)
        ray_foot = R_opt_to_foot @ ray_opt
        if ray_foot[2] >= -1e-3:
            return None

        t = (self.ball_radius - p_cam_in_foot[2]) / ray_foot[2]
        if t <= 0.05 or t > 18.0:
            return None
        return p_cam_in_foot + t * ray_foot

    def _hybrid_localize_ball(
        self,
        u: float,
        v: float,
        box_w: float,
        rgb_w: int,
        rgb_h: int,
        intr: Tuple[float, float, float, float],
        depth_map: Optional[np.ndarray],
        R_opt_to_foot: np.ndarray,
        p_cam_in_foot: np.ndarray,
    ) -> Optional[Tuple[np.ndarray, str]]:
        fx = intr[0]
        z_size = (fx * self.ball_diameter) / max(1.0, box_w)
        z_stereo = self._sample_stereo_depth(depth_map, u, v, rgb_w, rgb_h, box_w)

        stereo_ok = False
        p_stereo_foot = None
        if z_stereo is not None:
            w_expected = (fx * self.ball_diameter) / max(0.1, z_stereo)
            rel_err = abs(box_w - w_expected) / max(1.0, w_expected)
            if rel_err <= 0.48:
                p_opt = self._deproject_optical(u, v, z_stereo, intr)
                p_stereo_foot = p_cam_in_foot + (R_opt_to_foot @ p_opt)
                if -0.15 <= p_stereo_foot[2] <= 0.45:
                    stereo_ok = True

        p_ground_foot = self._ground_plane_intersect(
            u, v, intr, R_opt_to_foot, p_cam_in_foot
        )
        ground_ok = False
        if p_ground_foot is not None:
            r_ground = float(np.linalg.norm(p_ground_foot - p_cam_in_foot))
            w_expected_g = (fx * self.ball_diameter) / max(0.1, r_ground)
            rel_err_g = abs(box_w - w_expected_g) / max(1.0, w_expected_g)
            if rel_err_g <= 0.55:
                ground_ok = True

        # 1. Stereo sweet spot (0.35 m - 2.5 m) or airborne ball
        if stereo_ok and p_stereo_foot is not None:
            if (0.35 <= z_stereo <= 2.5) or (p_stereo_foot[2] > self.ball_radius + 0.12):
                return p_stereo_foot, "STEREO"

        # 2. Long range (> 2.5 m) or close stereo blind zone (< 0.35 m)
        if ground_ok and p_ground_foot is not None:
            return p_ground_foot, "GROUND"

        # 3. Validated stereo outside sweet spot
        if stereo_ok and p_stereo_foot is not None:
            return p_stereo_foot, "STEREO"

        # 4. Pixel-diameter backup
        if 0.15 <= z_size <= 12.0:
            p_opt = self._deproject_optical(u, v, z_size, intr)
            p_size_foot = p_cam_in_foot + (R_opt_to_foot @ p_opt)
            if -0.25 <= p_size_foot[2] <= 0.60:
                return p_size_foot, "SIZE"

        return None

    # -----------------------------------------------------------------------
    # Candidate Selection & Direction Labeling
    # -----------------------------------------------------------------------

    def _select_best_candidate(
        self,
        boxes,
        rgb_w: int,
        rgb_h: int,
        intr: Tuple[float, float, float, float],
        depth_map: Optional[np.ndarray],
        R_opt_to_foot: np.ndarray,
        p_cam_in_foot: np.ndarray,
        odom_pose: Tuple[float, float, float],
    ):
        ox, oy, oyaw = odom_pose
        pred_foot = None
        if self.kf.initialized:
            xo, yo, _, _ = self.kf.get_state_odom()
            pred_foot = odom_to_foot_2d(xo, yo, ox, oy, oyaw)

        best = None
        best_score = -1e9

        for b in boxes:
            x1, y1, x2, y2 = [float(v) for v in b.xyxy[0].tolist()]
            conf = float(b.conf[0])
            box_w = max(1.0, x2 - x1)
            box_h = max(1.0, y2 - y1)

            min_conf = (
                self.args.conf_close if box_w >= self.args.close_box_px else self.args.conf_far
            )
            if conf < min_conf:
                continue

            aspect = box_w / box_h
            if aspect < 0.60 or aspect > 1.65:
                continue

            u = 0.5 * (x1 + x2)
            v = 0.5 * (y1 + y2)

            loc = self._hybrid_localize_ball(
                u, v, box_w, rgb_w, rgb_h, intr, depth_map, R_opt_to_foot, p_cam_in_foot
            )
            if loc is None:
                continue
            pos_foot, source = loc

            score = conf
            if pred_foot is not None:
                dist_to_pred = math.hypot(
                    pos_foot[0] - pred_foot[0], pos_foot[1] - pred_foot[1]
                )
                score -= 0.15 * min(dist_to_pred, 3.0)

            if score > best_score:
                best_score = score
                best = (conf, x1, y1, x2, y2, u, v, pos_foot, source)

        return best

    def _velocity_direction_label(self, vx: float, vy: float) -> str:
        speed = math.hypot(vx, vy)
        if speed < self.args.speed_thresh:
            return "STATIONARY"

        parts = []
        axis_cut = 0.45 * self.args.speed_thresh
        if vy > axis_cut:
            parts.append("LEFT")
        elif vy < -axis_cut:
            parts.append("RIGHT")

        if vx > axis_cut:
            parts.append("AWAY")
        elif vx < -axis_cut:
            parts.append("TOWARD")

        return "+".join(parts) if parts else "MOVING"

    # -----------------------------------------------------------------------
    # ROS 2 Publishing
    # -----------------------------------------------------------------------

    def _publish_outputs(
        self,
        stamp,
        intr: Tuple[float, float, float, float],
        pos_foot: Tuple[float, float, float],
        vel_foot: Tuple[float, float],
        kick_foot: Tuple[float, float],
        pixel_uv: Optional[Tuple[float, float]],
    ):
        fx, fy, cx, cy = intr
        frame_id = "base_footprint"

        pose_msg = PoseStamped()
        pose_msg.header.stamp = stamp
        pose_msg.header.frame_id = frame_id
        pose_msg.pose.position.x = float(pos_foot[0])
        pose_msg.pose.position.y = float(pos_foot[1])
        pose_msg.pose.position.z = float(pos_foot[2])
        vel_yaw = math.atan2(vel_foot[1], vel_foot[0])
        pose_msg.pose.orientation.z = math.sin(0.5 * vel_yaw)
        pose_msg.pose.orientation.w = math.cos(0.5 * vel_yaw)
        self.pub_ball_state.publish(pose_msg)

        vel_msg = TwistStamped()
        vel_msg.header.stamp = stamp
        vel_msg.header.frame_id = frame_id
        vel_msg.twist.linear.x = float(vel_foot[0])
        vel_msg.twist.linear.y = float(vel_foot[1])
        vel_msg.twist.linear.z = 0.0
        self.pub_ball_vel.publish(vel_msg)

        kick_msg = PointStamped()
        kick_msg.header.stamp = stamp
        kick_msg.header.frame_id = frame_id
        kick_msg.point.x = float(kick_foot[0])
        kick_msg.point.y = float(kick_foot[1])
        kick_msg.point.z = float(self.ball_radius)
        self.pub_kick_target.publish(kick_msg)

        if pixel_uv is not None:
            head_msg = PointStamped()
            head_msg.header.stamp = stamp
            head_msg.header.frame_id = "head_camera_optical"
            head_msg.point.x = -math.atan2(pixel_uv[0] - cx, fx)
            head_msg.point.y = math.atan2(pixel_uv[1] - cy, fy)
            head_msg.point.z = 1.0
            self.pub_head_err.publish(head_msg)

    # -----------------------------------------------------------------------
    # Decoupled Inference Worker Loop
    # -----------------------------------------------------------------------

    def _worker_loop(self):
        while True:
            with self._frame_cond:
                while self._pending_item is None and not self._stop_worker:
                    self._frame_cond.wait(timeout=0.1)
                if self._stop_worker:
                    return
                item = self._pending_item
                self._pending_item = None

            self._process_frame(*item)

    def _process_frame(
        self,
        t_rgb: float,
        ros_stamp,
        frame: np.ndarray,
        depth_map: Optional[np.ndarray],
        robot_state: Tuple[float, float, float, float, float, float, float],
    ):
        now_mono = time.monotonic()
        self.fps_times.append(now_mono)
        fps = (
            (len(self.fps_times) - 1) / (self.fps_times[-1] - self.fps_times[0])
            if len(self.fps_times) >= 2 and self.fps_times[-1] > self.fps_times[0]
            else 0.0
        )

        rgb_h, rgb_w = frame.shape[:2]
        intr = self._get_scaled_intrinsics(rgb_w, rgb_h)
        head_yaw, head_pitch, torso_roll, torso_pitch, ox, oy, oyaw = robot_state
        R_opt_to_foot, p_cam_in_foot = self._camera_pose_in_footprint(
            head_yaw, head_pitch, torso_roll, torso_pitch
        )

        # 1. Always predict KF forward
        self.kf.predict(t_rgb)

        # 2. Run YOLO inference
        imgsz = (
            (448, 544)
            if (self.args.native_size and not self.is_engine)
            else int(self.args.imgsz)
        )
        predict_kwargs = {
            "source": frame,
            "conf": self.args.conf_far,
            "imgsz": imgsz,
            "device": self.device,
            "verbose": False,
        }
        if self.args.class_id >= 0:
            predict_kwargs["classes"] = [self.args.class_id]
        if self.use_half:
            predict_kwargs["half"] = True

        results = self.model.predict(**predict_kwargs)
        boxes = results[0].boxes if (results and len(results) > 0) else []

        candidate = self._select_best_candidate(
            boxes,
            rgb_w,
            rgb_h,
            intr,
            depth_map,
            R_opt_to_foot,
            p_cam_in_foot,
            (ox, oy, oyaw),
        )

        source_tag = "COAST"
        raw_box = None
        pixel_uv = None
        z_height = self.ball_radius

        if candidate is not None:
            conf, x1, y1, x2, y2, u, v, pos_foot, source_tag = candidate
            raw_box = (conf, int(x1), int(y1), int(x2), int(y2), int(u), int(v))
            pixel_uv = (u, v)
            z_height = float(pos_foot[2])

            meas_odom = foot_to_odom_2d(pos_foot[0], pos_foot[1], ox, oy, oyaw)
            range_m = math.hypot(pos_foot[0], pos_foot[1])
            bearing_odom = oyaw + math.atan2(pos_foot[1], pos_foot[0])

            if self.kf.update(t_rgb, meas_odom, range_m, bearing_odom, source_tag):
                self.px_history.append((int(u), int(v)))
            else:
                source_tag = "GATED"

        # 3. Publish filtered state + kick target
        if self.kf.is_active(t_rgb):
            xo, yo, vxo, vyo = self.kf.get_state_odom()
            xf, yf = odom_to_foot_2d(xo, yo, ox, oy, oyaw)
            vxf, vyf = odom_vel_to_foot_2d(vxo, vyo, oyaw)
            kx, ky = self.kf.predict_kick_point_foot(ox, oy, oyaw, self.args.kick_delay)

            speed = math.hypot(vxf, vyf)
            dir_label = self._velocity_direction_label(vxf, vyf)

            self._publish_outputs(
                ros_stamp,
                intr,
                (xf, yf, z_height),
                (vxf, vyf),
                (kx, ky),
                pixel_uv,
            )

            if dir_label != self.last_dir_label or (now_mono - self.last_log_t) >= 0.25:
                self.get_logger().info(
                    f"[{source_tag:6s}] {dir_label:14s} | "
                    f"foot=({xf:+.2f}, {yf:+.2f})m | "
                    f"kick=({kx:+.2f}, {ky:+.2f})m | "
                    f"v=({vxf:+.2f}, {vyf:+.2f})m/s ({speed:.2f}m/s) | {fps:.1f} FPS"
                )
                self.last_dir_label = dir_label
                self.last_log_t = now_mono
        else:
            self.px_history.clear()
            dir_label = "NO_BALL"
            xf = yf = kx = ky = vxf = vyf = speed = 0.0
            if dir_label != self.last_dir_label or (now_mono - self.last_log_t) >= 1.0:
                self.get_logger().info(f"[NONE  ] NO_BALL | {fps:.1f} FPS")
                self.last_dir_label = dir_label
                self.last_log_t = now_mono

        # 4. Render debug HUD when streaming is active
        if not self.args.no_stream:
            self._render_hud(
                frame,
                fps,
                dir_label,
                source_tag,
                raw_box,
                self.kf.is_active(t_rgb),
                (xf, yf, kx, ky, vxf, vyf, speed),
                intr,
                R_opt_to_foot,
                p_cam_in_foot,
            )

    @staticmethod
    def _project_foot_to_pixel(
        pt_foot: np.ndarray,
        intr: Tuple[float, float, float, float],
        R_opt_to_foot: np.ndarray,
        p_cam_in_foot: np.ndarray,
    ) -> Optional[Tuple[int, int]]:
        fx, fy, cx, cy = intr
        p_opt = R_opt_to_foot.T @ (pt_foot - p_cam_in_foot)
        if p_opt[2] <= 0.05:
            return None
        u = int(round(fx * (p_opt[0] / p_opt[2]) + cx))
        v = int(round(fy * (p_opt[1] / p_opt[2]) + cy))
        return u, v

    def _render_hud(
        self,
        frame: np.ndarray,
        fps: float,
        dir_label: str,
        source_tag: str,
        raw_box,
        active: bool,
        metrics: Tuple[float, float, float, float, float, float, float],
        intr: Tuple[float, float, float, float],
        R_opt_to_foot: np.ndarray,
        p_cam_in_foot: np.ndarray,
    ):
        vis = frame.copy()
        xf, yf, kx, ky, vxf, vyf, speed = metrics

        if raw_box is not None:
            conf, x1, y1, x2, y2, u, v = raw_box
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.circle(vis, (u, v), 4, (0, 0, 255), -1)
            cv2.putText(
                vis,
                f"ball {conf:.2f} [{source_tag}]",
                (x1, max(18, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                1,
                cv2.LINE_AA,
            )

        pts = list(self.px_history)
        for i in range(1, len(pts)):
            cv2.line(vis, pts[i - 1], pts[i], (0, 255, 255), 2)

        if active:
            kf_px = self._project_foot_to_pixel(
                np.array([xf, yf, self.ball_radius]), intr, R_opt_to_foot, p_cam_in_foot
            )
            kick_px = self._project_foot_to_pixel(
                np.array([kx, ky, self.ball_radius]), intr, R_opt_to_foot, p_cam_in_foot
            )
            if kf_px is not None:
                cv2.circle(vis, kf_px, 6, (255, 255, 0), 2)
                if kick_px is not None and math.hypot(
                    kick_px[0] - kf_px[0], kick_px[1] - kf_px[1]
                ) > 6.0:
                    cv2.arrowedLine(vis, kf_px, kick_px, (0, 165, 255), 2, tipLength=0.3)

        hud_lines = [
            f"FPS: {fps:.1f} | {dir_label} [{source_tag if active else 'NONE'}]",
            f"Foot: ({xf:+.2f}, {yf:+.2f})m | Kick(+{self.args.kick_delay:.2f}s): ({kx:+.2f}, {ky:+.2f})m",
            f"Vel: ({vxf:+.2f}, {vyf:+.2f})m/s | Speed: {speed:.2f}m/s",
        ]
        cv2.rectangle(vis, (6, 6), (435, 76), (0, 0, 0), -1)
        for idx, line in enumerate(hud_lines):
            cv2.putText(
                vis,
                line,
                (12, 24 + idx * 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

        ok, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if ok:
            with self._jpeg_lock:
                self._latest_jpeg = buf.tobytes()


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Booster K1 RoboCup Ball Tracker (YOLO26 + Hybrid 3D + Friction KF)"
    )

    # ROS 2 topics (pre-configured for Booster K1 head camera)
    p.add_argument(
        "--rgb", default="/boostercamera/head/raw/combine/rgb", help="RGB image topic"
    )
    p.add_argument("--depth", default="/boostercamera/head/depth", help="Depth image topic")
    p.add_argument(
        "--info", default="/boostercamera/head/depth/camera_info", help="CameraInfo topic"
    )
    p.add_argument("--joints", default="/joint_states", help="JointState topic")
    p.add_argument("--imu", default="/imu/data", help="Torso IMU topic")
    p.add_argument("--odom", default="/odom", help="Robot odometry topic")
    p.add_argument(
        "--use-sync",
        action="store_true",
        help="Use message_filters.ApproximateTimeSynchronizer instead of ring buffer",
    )
    p.add_argument(
        "--max-depth-age",
        type=float,
        default=0.08,
        help="Max RGB-to-depth timestamp delta in seconds",
    )

    # Model & inference
    p.add_argument(
        "--weights",
        default="/home/booster/ball_yolo26s.engine",
        help="Path to YOLO .pt or TensorRT .engine weights",
    )
    p.add_argument(
        "--class-id",
        type=int,
        default=0,
        help="Target class ID (0 for TORSO-21 ball-only, 32 for COCO, -1 for all)",
    )
    p.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    p.add_argument(
        "--native-size",
        action="store_true",
        help="Force native 448x544 input instead of --imgsz (.pt models only)",
    )
    p.add_argument("--conf-far", type=float, default=0.15, help="Min conf for far/small boxes")
    p.add_argument("--conf-close", type=float, default=0.35, help="Min conf for close/large boxes")
    p.add_argument("--close-box-px", type=float, default=40.0, help="Width threshold (px) for close boxes")
    p.add_argument("--device", default="auto", help="auto, cpu, or CUDA index (e.g. 0)")
    p.add_argument("--fp32", action="store_true", help="Disable FP16 for .pt CUDA inference")
    p.add_argument("--cores", default=None, help="Comma-separated CPU cores (e.g. '4' or '0,1,2,3')")

    # Physical robot & ball calibration
    p.add_argument("--ball-diameter", type=float, default=0.22, help="Ball diameter in meters")
    p.add_argument(
        "--trunk-height",
        type=float,
        default=0.85,
        help="Neck base height above floor in meters (measure in WALK stance)",
    )
    p.add_argument(
        "--cam-offset",
        default="0.06,0.0,0.08",
        help="Camera offset from neck pivot (x,y,z) in meters",
    )
    p.add_argument(
        "--cam-pitch-offset-deg",
        type=float,
        default=0.0,
        help="Static camera pitch calibration offset in degrees (positive = tilted down)",
    )

    # Kalman Filter & kicking
    p.add_argument("--friction-mu", type=float, default=0.06, help="Turf rolling friction coefficient")
    p.add_argument("--process-noise", type=float, default=1.5, help="KF acceleration std (m/s^2)")
    p.add_argument("--max-coast", type=float, default=1.0, help="Seconds to coast without YOLO detection")
    p.add_argument("--gate-chi2", type=float, default=16.0, help="Mahalanobis chi^2 outlier threshold")
    p.add_argument("--speed-thresh", type=float, default=0.15, help="Stationary speed deadzone (m/s)")
    p.add_argument("--kick-delay", type=float, default=0.25, help="Lead time (s) for kick-point prediction")

    # Web debug stream
    p.add_argument("--port", type=int, default=8080, help="MJPEG HTTP port")
    p.add_argument("--no-stream", action="store_true", help="Disable MJPEG web stream for matches")
    return p.parse_args()


def main():
    args = parse_args()
    rclpy.init()
    node = K1BallTracker(args)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
