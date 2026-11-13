"""The behaviours must do exactly what the report's equations (1)-(8) say."""
import numpy as np
import pytest

from wayfinder.behaviours import (OdometryGoTo, Subsumption, angular_state, angular_transition,
                                   approach_vector, avoidance_vector, collision_vector, euclidean,
                                   linear_state, tracking_vector, turn_to_node_deg)
from wayfinder.robot import Pose

V, YA, W = 100.0, 500.0, 640
FAR = np.full(8, 5000.0)


def test_eq1_angular_transition():
    assert angular_transition(30.0, 75.0) == 45.0


def test_eq2_euclidean_matches_report_table():
    # Figure 4 node coordinates: n1 (2226, 0) -> n2 (2226, -2631)
    assert euclidean(2226, 0, 2226, -2631) == pytest.approx(2631)
    assert euclidean(0, 0, 3, 4) == 5


def test_eq3_linear_state_threshold():
    assert linear_state(99.9, 100) and linear_state(100, 100)
    assert not linear_state(100.1, 100)


def test_turn_angle_is_mapped_to_0_360():
    assert turn_to_node_deg(0, 0, 0, -1) == pytest.approx(270)
    assert turn_to_node_deg(0, 0, -1, 0) == pytest.approx(180)


def test_angular_state_wraps_through_zero():
    ok, err = angular_state(359.0, 1.0, 3.0)
    assert ok and err == pytest.approx(2.0)


def test_odometry_goto_rotates_then_drives_then_stops():
    g = OdometryGoTo(v=V, v_turn=50, y_theta=3, y_d=100)
    cmd, done, _ = g(Pose(0, 0, 0), (0, 1000))           # node straight to the left
    assert not done and cmd[0] < 0 < cmd[1]               # spin CCW
    cmd, done, _ = g(Pose(0, 0, np.pi / 2), (0, 1000))   # facing it
    assert not done and np.allclose(cmd, [V, V])
    cmd, done, _ = g(Pose(0, 950, np.pi / 2), (0, 1000))  # inside y_d
    assert done and np.allclose(cmd, 0)


def test_eq4_approach_stops_on_middle_sonars_only():
    assert np.allclose(approach_vector(FAR, V, YA), [V, V])
    s = FAR.copy(); s[3] = 400
    assert np.allclose(approach_vector(s, V, YA), [0, 0])
    s = FAR.copy(); s[0] = 100  # left side sonar does not stop the approach
    assert np.allclose(approach_vector(s, V, YA), [V, V])


@pytest.mark.parametrize("xc,expected", [(100, [-V, V]), (600, [V, -V]), (320, [V, V]), (None, [V, V])])
def test_eq5_tracking_thirds(xc, expected):
    assert np.allclose(tracking_vector(xc, W, FAR, V, YA), expected)


def test_eq6_collision_vector_random_spin_only_when_stopped():
    rng = np.random.default_rng(0)
    spins = {tuple(collision_vector(np.zeros(2), V, rng)) for _ in range(50)}
    assert spins == {(-V, V), (V, -V)}
    assert np.allclose(collision_vector(np.array([V, V]), V, rng), [V, V])


def test_eq7_avoid_turns_away_from_busier_side():
    assert avoidance_vector(FAR, V, YA) is None
    s = FAR.copy(); s[[1, 2]] = 300; s[5] = 300           # 2 left, 1 right
    assert np.allclose(avoidance_vector(s, V, YA), [V, -V])  # turn right
    s = FAR.copy(); s[2] = 300; s[[5, 6]] = 300           # 1 left, 2 right
    assert np.allclose(avoidance_vector(s, V, YA), [-V, V])  # turn left
    s = FAR.copy(); s[[3, 4]] = 300
    assert avoidance_vector(s, V, YA) == "tie"


def test_subsumption_avoid_suppresses_task():
    arb = Subsumption(v=V, y_a=YA, rng=np.random.default_rng(0))
    s = FAR.copy(); s[[0, 1]] = 200
    out = arb(s, Pose(), np.array([V, V]), np.array([V, V]))
    assert arb.active == "avoid" and np.allclose(out, [V, -V])


def test_subsumption_untrap_fires_when_stuck():
    arb = Subsumption(v=V, y_a=YA, stuck_window=10, rng=np.random.default_rng(0))
    for _ in range(9):
        arb(FAR, Pose(0, 0, 0), np.array([V, V]), np.array([V, V]))
    out = arb(FAR, Pose(0, 0, 0), np.array([V, V]), np.array([V, V]))
    assert arb.active == "untrap" and np.allclose(out, [-V, -V])


def test_spinning_on_the_spot_is_not_stuck():
    arb = Subsumption(v=V, y_a=YA, stuck_window=10, rng=np.random.default_rng(0))
    for _ in range(30):
        arb(FAR, Pose(0, 0, 0), np.array([-V, V]), np.array([-V, V]))
    assert arb.active == "task"
