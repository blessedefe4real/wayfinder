"""Exercise ros2/wayfinder_bridge.py without ROS 2: fake rclpy / message modules,
then drive the node's callbacks and timer. Checks the wiring, not ROS itself."""
import importlib.util
import os
import sys
import types

import numpy as np


class _Msg:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class _Twist:
    def __init__(self):
        self.linear = _Msg(x=0.0)
        self.angular = _Msg(z=0.0)


class _Param:
    def __init__(self, v):
        self.value = v


class _Node:
    PARAMS = {}

    def __init__(self, name):
        self.subs, self.timers, self.published = {}, [], []

    def declare_parameter(self, name, default):
        return _Param(self.PARAMS.get(name, default))

    def create_subscription(self, typ, topic, cb, qos):
        self.subs[topic] = cb

    def create_publisher(self, typ, topic, qos):
        return types.SimpleNamespace(publish=self.published.append)

    def create_timer(self, dt, cb):
        self.timers.append(cb)


def _load_bridge(params):
    fake = {
        "rclpy": types.SimpleNamespace(init=lambda: None, spin=lambda n: None, shutdown=lambda: None),
        "rclpy.node": types.SimpleNamespace(Node=_Node),
        "geometry_msgs": types.ModuleType("geometry_msgs"),
        "geometry_msgs.msg": types.SimpleNamespace(Twist=_Twist),
        "nav_msgs": types.ModuleType("nav_msgs"),
        "nav_msgs.msg": types.SimpleNamespace(Odometry=object),
        "sensor_msgs": types.ModuleType("sensor_msgs"),
        "sensor_msgs.msg": types.SimpleNamespace(Image=object, LaserScan=object, PointCloud2=object),
        "sensor_msgs_py": types.SimpleNamespace(point_cloud2=types.SimpleNamespace(
            read_points=lambda msg, field_names: msg.points)),
    }
    saved = {k: sys.modules.get(k) for k in fake}
    sys.modules.update(fake)
    try:
        _Node.PARAMS = params
        path = os.path.join(os.path.dirname(__file__), "..", "ros2", "wayfinder_bridge.py")
        spec = importlib.util.spec_from_file_location("wayfinder_bridge_under_test", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.WayfinderBridge()
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def _feed(node, with_scan):
    node.subs["/sonar_pointcloud2"](_Msg(points=[(2.0, 0.0, 0.0), (0.5, 1.5, 0.0)]))
    node.subs["/pose"](_Msg(twist=_Msg(twist=_Msg(linear=_Msg(x=0.0), angular=_Msg(z=0.0)))))
    if with_scan:
        a = np.deg2rad(np.arange(360.0))
        node.subs["/scan"](_Msg(ranges=list(np.full(360, 3.0)), angle_min=0.0, angle_increment=float(a[1]),
                                range_min=0.15, range_max=12.0))
    for _ in range(5):
        node.timers[0]()


def test_bridge_default_stack_publishes_twists():
    node = _load_bridge({})
    assert "/scan" not in node.subs
    _feed(node, with_scan=False)
    assert len(node.published) == 5
    assert all(np.isfinite([m.linear.x, m.angular.z]).all() for m in node.published)


def test_bridge_lidar_stack_subscribes_to_scan_and_uses_it():
    node = _load_bridge({"stack": "v1.3", "lidar_x": 0.1})
    assert "/scan" in node.subs
    _feed(node, with_scan=True)
    assert node.scan.shape == (360,) and abs(node.scan[180] - 3100.0) < 60    # straight ahead, mount +0.1 m
    assert len(node.published) == 5
    assert (node.ctrl.est.L < 0).any()               # the scan reached the lidar SLAM
