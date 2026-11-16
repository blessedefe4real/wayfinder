import numpy as np

from wayfinder.interface import Observation
from wayfinder.lidar import Lidar2D
from wayfinder.mission import (ESCAPE_AFTER, STALE_TICKS, WAYFINDER_V12, MissionController, mission_world)
from wayfinder.robot import Pose


def make():
    c = MissionController(WAYFINDER_V12, mission_world())
    c.reset(Pose(0.0, 0.0, 0.0))
    return c


def scan_with(front=None, back=None):
    ang = Lidar2D().angles
    z = np.full(len(ang), 6000.0)
    if front is not None:
        z[np.abs(ang) < np.deg2rad(40)] = front
    if back is not None:
        z[np.abs(np.abs(ang) - np.pi) < np.deg2rad(40)] = back
    return z


def test_lidar_envelope_blocks_forward_and_backs_out_when_rear_clear():
    c = make()
    c.scan = scan_with(front=320.0)
    pose = Pose(0.0, 0.0, 0.0)
    assert c._path_blocked(pose)
    out = None
    for _ in range(ESCAPE_AFTER + 1):
        out = c._envelope(np.array([200.0, 200.0]), pose)
    assert np.allclose(out, [-150, -150]) and c.escapes == 1


def test_no_reversing_into_something_behind():
    c = make()
    c.scan = scan_with(front=320.0, back=330.0)
    for _ in range(ESCAPE_AFTER + 5):
        out = c._envelope(np.array([200.0, 200.0]), Pose(0.0, 0.0, 0.0))
        assert not (out < 0).all()
    assert c.escapes == 0


def test_unchanging_close_echo_becomes_furniture():
    c = make()
    sonar = np.full(8, 3000.0)
    sonar[3] = 400.0                                   # straight ahead, inside Y_A
    cand = np.zeros(8, bool); cand[3] = True
    pose = Pose(0.0, 0.0, 0.0)
    for _ in range(STALE_TICKS):
        assert c._stale_check(True, pose, sonar, cand)
    assert not c._stale_check(True, pose, sonar, cand)
    assert c.stale_marks == 1 and c._near_static(pose, 10.0, 400.0)


def test_a_moving_echo_is_not_marked():
    c = make()
    cand = np.zeros(8, bool); cand[3] = True
    for t in range(3 * STALE_TICKS):
        sonar = np.full(8, 3000.0); sonar[3] = 300.0 + 150.0 * (t % 2)
        assert c._stale_check(True, Pose(0.0, 0.0, 0.0), sonar, cand)
    assert c.stale_marks == 0
