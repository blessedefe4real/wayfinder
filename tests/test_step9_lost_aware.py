import numpy as np

from wayfinder.estimation import expected_sonar
from wayfinder.mission import WAYFINDER_V9, MissionController, mission_world, LOST_WINDOW
from wayfinder.robot import Pose


def make():
    c = MissionController(WAYFINDER_V9, mission_world())
    c.reset(Pose(0.0, 0.0, 0.0))
    return c


def test_posefree_guard_blocks_forward_but_allows_turning():
    c = make()
    near = np.full(8, 3000.0); near[3] = 200.0
    assert np.allclose(c._posefree_guard([200.0, 200.0], near), [0, 0])
    assert np.allclose(c._posefree_guard([-100.0, 100.0], near), [-100, 100])   # spin allowed
    assert np.allclose(c._posefree_guard([200.0, 200.0], np.full(8, 3000.0)), [200, 200])


def test_lost_detector_agrees_at_true_pose_and_flags_wrong_pose():
    c = make()
    pose = Pose(0.0, 0.0, 0.0)
    z = expected_sonar(c.map, [[0.0, 0.0, 0.0]])[0]
    for _ in range(LOST_WINDOW):
        c._update_lost(pose, z)
    assert not c.lost
    d = make()
    wrong = Pose(0.0, 0.0, np.pi / 2)                # believes it faces 90 degrees off
    for _ in range(LOST_WINDOW):
        d._update_lost(wrong, z)
    assert d.lost


def test_progress_watchdog_gives_up_a_stalled_waypoint():
    from dataclasses import replace
    from wayfinder.interface import Observation
    from wayfinder.mission import WAYFINDER_V8_WD, WATCHDOG_TICKS
    c = MissionController(replace(WAYFINDER_V8_WD, localisation="odometry"), mission_world())
    c.reset(Pose(0.0, 0.0, 0.0))
    node = c.nodes[0]
    stuck = Pose(node[0] - 800.0, node[1], 0.0)      # 0.8 m short, never getting closer
    obs = Observation(0.0, np.full(8, 3000.0), None, None)
    for _ in range(WATCHDOG_TICKS + 2):
        c._route(obs, stuck)
    assert c.k == 1 and c.blocked_nodes == [0]
