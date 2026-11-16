"""Pure conversions between ROS message contents and Wayfinder's `Observation`.

Kept free of ROS imports so they are unit-tested here; `ros2/wayfinder_bridge.py`
(the rclpy node) only wires them to topics. Conventions follow RosAria / ros2aria for
the Pioneer: sonar as a point cloud in the robot frame (metres, x forward, y left),
odometry as nav_msgs/Odometry, motion via geometry_msgs/Twist on cmd_vel.
"""
from __future__ import annotations

import numpy as np

from .sensors import SONAR_ANGLES_DEG
from .vision.render import H, W

AXLE_MM = 330.0
SONAR_MAX_MM = 5000.0


def pointcloud_to_sonar(points_xy_m, half_beam_deg=12.5, mount_mm=200.0):
    """(N, 2) sonar echo points in the robot frame (metres) -> 8 ranges in mm,
    measured from each transducer like the simulator's SonarRing (sonar 0 = left).
    Points are assigned to the sonar whose beam they fall in; no echo -> max range."""
    out = np.full(8, SONAR_MAX_MM)
    P = np.asarray(points_xy_m, float).reshape(-1, 2) * 1000.0
    if len(P) == 0:
        return out
    bearing = np.degrees(np.arctan2(P[:, 1], P[:, 0]))
    dist = np.hypot(P[:, 0], P[:, 1]) - mount_mm
    for i, a in enumerate(SONAR_ANGLES_DEG):
        m = np.abs((bearing - a + 180) % 360 - 180) <= half_beam_deg
        if m.any():
            out[i] = np.clip(dist[m].min(), 10.0, SONAR_MAX_MM)
    return out


def twist_to_wheels(v_mps, w_radps, axle_mm=AXLE_MM):
    """Odometry twist (m/s, rad/s) -> wheel speeds (mm/s), i.e. what the encoders say."""
    v = v_mps * 1000.0
    return v - w_radps * axle_mm / 2, v + w_radps * axle_mm / 2


def wheels_to_twist(vL_mmps, vR_mmps, axle_mm=AXLE_MM):
    """Wheel speeds (mm/s) -> cmd_vel linear.x (m/s), angular.z (rad/s)."""
    return (vL_mmps + vR_mmps) / 2000.0, (vR_mmps - vL_mmps) / axle_mm


def image_to_frame(data: bytes | np.ndarray, height: int, width: int, encoding: str = "rgb8"):
    """sensor_msgs/Image payload -> (48, 64, 3) float32 in [0, 1] by area averaging
    (crops the centre to 4:3 first). Supports rgb8 and bgr8."""
    img = np.frombuffer(bytes(data) if not isinstance(data, np.ndarray) else data.tobytes(),
                        np.uint8).reshape(height, width, 3).astype(np.float32) / 255.0
    if encoding == "bgr8":
        img = img[..., ::-1]
    elif encoding != "rgb8":
        raise ValueError(f"unsupported encoding {encoding}")
    # centre-crop to 4:3
    if width * 3 > height * 4:
        cw = height * 4 // 3
        x0 = (width - cw) // 2
        img = img[:, x0:x0 + cw]
    else:
        ch = width * 3 // 4
        y0 = (height - ch) // 2
        img = img[y0:y0 + ch]
    h, w = img.shape[:2]
    ys = (np.arange(H + 1) * h / H).astype(int)
    xs = (np.arange(W + 1) * w / W).astype(int)
    out = np.empty((H, W, 3), np.float32)
    for i in range(H):
        row = img[ys[i]:max(ys[i + 1], ys[i] + 1)].mean(0)
        c = np.add.reduceat(row, xs[:-1], axis=0)
        n = np.diff(xs).clip(min=1)[:, None]
        out[i] = c / n
    return np.clip(out, 0, 1)


def laserscan_to_lidar(ranges_m, angle_min, angle_increment, range_min=0.15, range_max=6.0,
                       mount_xy_m=(0.0, 0.0), mount_yaw=0.0, n_rays=360, max_mm=6000.0, min_mm=150.0):
    """sensor_msgs/LaserScan -> the (n_rays,) array of mm ranges Wayfinder's lidar SLAM
    and safety layer expect (rays at linspace(-pi, pi, n_rays), robot centre, x forward).

    Any scanner works: returns are moved from the scanner's mount to the robot centre,
    binned to 1-degree rays (nearest return per ray), and rays with no valid return
    (inf / nan / outside [range_min, range_max]) read max_mm, i.e. 'nothing seen'."""
    r = np.asarray(ranges_m, float)
    a = angle_min + angle_increment * np.arange(len(r)) + mount_yaw
    ok = np.isfinite(r) & (r >= range_min) & (r <= range_max)
    x = mount_xy_m[0] + r[ok] * np.cos(a[ok])
    y = mount_xy_m[1] + r[ok] * np.sin(a[ok])
    rng_mm = np.hypot(x, y) * 1000.0
    k = np.floor((np.arctan2(y, x) + np.pi) / (2 * np.pi) * n_rays + 0.5).astype(int) % n_rays
    out = np.full(n_rays, max_mm)
    np.minimum.at(out, k, rng_mm)
    return np.clip(out, min_mm, max_mm)
