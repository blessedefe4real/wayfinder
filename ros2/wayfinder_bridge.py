"""ROS 2 bridge: run the Wayfinder mission controller on a real Pioneer P3-DX.

UNTESTED ON HARDWARE. It is written against RosAria / ros2aria conventions, but has
not been run against ROS 2 or a real robot (no ROS 2 was available where it was
written). The conversions it relies on (wayfinder/ros_conversions.py) are unit
tested; this file only wires them to topics. Treat it as a starting point.

    # on the robot (ROS 2 Humble or newer, a P3-DX driver such as ros2aria running)
    pip install -e /path/to/wayfinder
    python3 ros2/wayfinder_bridge.py --ros-args \\
        -p sonar_topic:=/sonar_pointcloud2 -p odom_topic:=/pose \\
        -p image_topic:=/camera/image_raw -p cmd_topic:=/cmd_vel

    # with a 2-D lidar (e.g. an RPLIDAR on /scan) and NO map: the step 12 stack
    python3 ros2/wayfinder_bridge.py --ros-args -p stack:=v1.3 \\
        -p scan_topic:=/scan -p lidar_x:=0.1 -p lidar_yaw:=0.0

Stacks: "v0.7" (default) needs YOUR room's map and no lidar; "v1.3" (recommended with a
lidar) and "v1.2" need a lidar and no map (lidar SLAM + lidar safety, steps 11-12; v1.3
also tracks the person in the lidar, step 13). Set lidar_x / lidar_y (m) and
lidar_yaw (rad) to where the scanner sits relative to the robot's centre.

Before running it on a robot:
  * Measure your floor: run calibration drives with ground truth (e.g. motion
    capture) and refit models/odometry_*.npz (wayfinder/ml/odometry_learning.py).
  * Build the map of your room (walls + furniture as segments / circles) for MCL.
  * Fine-tune the CNN on real camera frames (step 5 roadmap: sim-to-real).
  * Start slowly, with the e-stop in reach. RosAria stops the robot if cmd_vel goes
    quiet for 600 ms, so a crashed node stops the robot.
"""
from __future__ import annotations

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import Image, LaserScan, PointCloud2
from sensor_msgs_py import point_cloud2

from wayfinder.interface import Observation
from wayfinder.mission import WAYFINDER_V7_RAW, WAYFINDER_V12, WAYFINDER_V13, MissionController
from wayfinder.robot import Pose
from wayfinder.ros_conversions import (image_to_frame, laserscan_to_lidar, pointcloud_to_sonar, twist_to_wheels,
                                      wheels_to_twist)
from wayfinder.world import report_map


class WayfinderBridge(Node):
    def __init__(self):
        super().__init__("wayfinder")
        p = self.declare_parameter
        sonar_t = p("sonar_topic", "/sonar_pointcloud2").value
        odom_t = p("odom_topic", "/pose").value
        image_t = p("image_topic", "/camera/image_raw").value
        cmd_t = p("cmd_topic", "/cmd_vel").value
        stack = p("stack", "v0.7").value
        scan_t = p("scan_topic", "/scan").value
        self.lidar_mount = (p("lidar_x", 0.0).value, p("lidar_y", 0.0).value)
        self.lidar_yaw = p("lidar_yaw", 0.0).value
        cfg = {"v0.7": WAYFINDER_V7_RAW, "v1.2": WAYFINDER_V12, "v1.3": WAYFINDER_V13}[stack]
        # v0.7 localises in a given map: replace report_map() with YOUR room's map.
        # v1.2 builds its own map with the lidar; the map argument is only its frame.
        self.ctrl = MissionController(cfg, report_map())
        self.ctrl.reset(Pose(0.0, 0.0, 0.0))
        self.sonar = np.full(8, 5000.0)
        self.enc = None
        self.image = None
        self.scan = None
        if cfg.slam_sensor == "lidar":
            self.create_subscription(LaserScan, scan_t, self.on_scan, 10)
        self.create_subscription(PointCloud2, sonar_t, self.on_sonar, 10)
        self.create_subscription(Odometry, odom_t, self.on_odom, 10)
        self.create_subscription(Image, image_t, self.on_image, 1)
        self.cmd = self.create_publisher(Twist, cmd_t, 10)
        self.t = 0.0
        self.create_timer(0.1, self.tick)                         # ARIA's 100 ms cycle

    def on_sonar(self, msg):
        pts = np.array([(x, y) for x, y, *_ in point_cloud2.read_points(msg, field_names=("x", "y", "z"))])
        self.sonar = pointcloud_to_sonar(pts)

    def on_scan(self, msg):
        self.scan = laserscan_to_lidar(msg.ranges, msg.angle_min, msg.angle_increment, msg.range_min,
                                       msg.range_max, mount_xy_m=self.lidar_mount, mount_yaw=self.lidar_yaw)

    def on_odom(self, msg):
        tw = msg.twist.twist
        self.enc = twist_to_wheels(tw.linear.x, tw.angular.z)

    def on_image(self, msg):
        self.image = image_to_frame(msg.data, msg.height, msg.width, msg.encoding)

    def tick(self):
        obs = Observation(self.t, self.sonar.copy(), self.enc, self.image,
                          None if self.scan is None else self.scan.copy())
        vL, vR = self.ctrl.step(obs)
        v, w = wheels_to_twist(vL, vR)
        msg = Twist()
        msg.linear.x, msg.angular.z = float(v), float(w)
        self.cmd.publish(msg)
        self.t += 0.1


def main():
    rclpy.init()
    node = WayfinderBridge()
    try:
        rclpy.spin(node)
    finally:
        node.cmd.publish(Twist())          # stop
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
