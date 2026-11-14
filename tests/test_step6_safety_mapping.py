"""Step 6: safety envelope, blocked waypoints, map maintenance, robust MCL, scenarios."""
import numpy as np
import pytest

from wayfinder.estimation import MCL, OdometryEstimator, RawOdometry
from wayfinder.experiments import run_route_with_estimator
from wayfinder.interface import Observation
from wayfinder.mapping import EvidenceGrid, MapMaintainer
from wayfinder.mission import (BLOCKING_BIN, PERSON_ROUTE, STRESS_V6, WAYFINDER_V6, MissionController,
                               _seg_clearance, mission_world, move_furniture_feasibly, report_map_circles,
                               run_mission)
from wayfinder.robot import P3DX, Pose
from wayfinder.sensors import SonarRing
from wayfinder.world import REPORT_NODES, World, box_walls, report_map

BOX = World(box_walls(-3000, -3000, 3000, 3000))


# ------------------------------------------------------------- evidence grid
def _scan_around(world, grid_or_maint, pose_list, rng, **kw):
    sonar = SonarRing()
    for p in pose_list:
        s = sonar.read(p, world, rng)
        if isinstance(grid_or_maint, EvidenceGrid):
            grid_or_maint.update(p, s)
        else:
            grid_or_maint.update(p, s, confident=True, **kw)


def _spin(x, y, n=72):
    return [Pose(x, y, a) for a in np.linspace(-np.pi, np.pi, n, endpoint=False)]


def test_grid_marks_free_space_free_and_obstacles_occupied():
    world = World(BOX.segments, [[1200, 0, 250]])
    g = EvidenceGrid(-3000, -3000, 3000, 3000)
    _scan_around(world, g, _spin(0, 0) * 3, np.random.default_rng(0))
    i, j = int((600 + 3000) / 100), int((0 + 3000) / 100)          # between robot and chair
    assert g.L[i, j] < -1.0
    near = g.L[int((900 + 3000) / 100):int((1000 + 3000) / 100) + 1, 28:33]
    assert near.max() > 1.0                                         # the chair's near face


def test_maintainer_removes_moved_furniture_and_adds_it_where_it_is():
    old = World(BOX.segments, [[1200, 0, 250]])                     # what the map says
    new = World(BOX.segments, [[0, 1300, 250]])                     # where it really is
    m = MapMaintainer(old, every=10)
    rng = np.random.default_rng(1)
    for _ in range(4):
        _scan_around(new, m, _spin(0, 0, 40), rng, allow_add=True)
    C = m.world.circles
    assert not any(np.hypot(*(c[:2] - [1200, 0])) < 150 for c in C)            # stale one gone
    assert any(np.hypot(*(c[:2] - [0, 1300])) < 300 for c in C)                # real one found
    assert len(C) <= 2                                                          # no phantoms


def test_new_obstacle_is_placed_behind_its_visible_face():
    m = MapMaintainer(BOX, every=10)
    real = World(BOX.segments, [[1500, 0, 300]])
    rng = np.random.default_rng(2)
    for _ in range(4):
        _scan_around(real, m, _spin(0, 0, 40), rng, allow_add=True)
    added = m.world.circles
    assert len(added) >= 1
    c = added[np.argmin(np.hypot(*(added[:, :2] - [1500, 0]).T))]
    assert c[0] > 1200 - 1                                          # centre behind the face at 1200


def test_no_occupied_evidence_while_tracking():
    g = EvidenceGrid(-3000, -3000, 3000, 3000)
    world = World(BOX.segments, [[1200, 0, 250]])
    s = SonarRing().read(Pose(), world, np.random.default_rng(0))
    g.update(Pose(), s, occupied=False)
    assert g.L.max() <= 0


# ------------------------------------------------------------ safety envelope
def _controller(world=None):
    c = MissionController(WAYFINDER_V6, world or mission_world())
    c.reset(Pose())
    return c


def test_swept_path_ignores_obstacles_beside_the_robot():
    c = _controller()
    c.pilot.memory.reset()
    pose = Pose(0, 0, 0)
    # echo 320 mm to the left (beside the body), and one dead ahead at 350 mm
    c.pilot.memory._buf.append(np.array([[100.0, 320.0]]))
    assert not c._path_blocked(pose)
    c.pilot.memory._buf.append(np.array([[350.0, 50.0]]))
    blocked, side = c._path_blocked(pose, side=True)
    assert blocked and side > 0


def test_envelope_turns_away_instead_of_driving_into_an_obstacle():
    c = _controller()
    c.pilot.memory.reset()
    c.pilot.memory._buf.append(np.array([[350.0, 100.0]]))           # ahead, slightly left
    cmd = c._envelope(np.array([150.0, 150.0]), Pose(0, 0, 0))
    assert cmd[0] + cmd[1] == pytest.approx(0) and cmd[0] > 0         # spin right, no forward motion
    assert c.envelope_stops == 1


def test_feasible_moves_keep_the_scenario_passable():
    base = mission_world()
    for seed in range(20):
        C = move_furniture_feasibly(base, np.random.default_rng(seed))
        for c in C[len(report_map_circles()):]:
            assert _seg_clearance(c[:2], PERSON_ROUTE) - c[2] >= 450 - 1e-6
            assert (np.hypot(*(REPORT_NODES - c[:2]).T) - c[2]).min() >= 600 - 1e-6


def test_blocking_bin_really_blocks_n5():
    gap = np.hypot(*(BLOCKING_BIN[:2] - REPORT_NODES[4])) - BLOCKING_BIN[2]
    assert gap == pytest.approx(120, abs=1)
    assert gap + 0 < 260 - 100                     # the robot (r 260) cannot get within y_d


def test_blocked_waypoint_is_given_up_safely():
    r = run_mission(WAYFINDER_V6, seed=100, perturb=STRESS_V6["Blocked waypoint (bin 12 cm from n5)"])
    assert r.route_done and not r.collided and r.success
    assert 250 < r.true_error_at_n5 < 450           # stopped as close as the bin allows


# ------------------------------------------------------------- robust MCL
def test_augmented_mcl_defaults_reproduce_step3():
    m = MCL(RawOdometry(), report_map(), [1.0, 1.0, 0.002])
    assert m.rot_noise == 0 and m.trans_noise == 0 and not m.augment


def test_robust_mcl_survives_unseen_wheel_errors():
    """Wheels with 2.4x the scale error and 1.75x the scrub the model was calibrated
    for: plain MCL loses the robot, robust MCL keeps it."""
    from wayfinder.ml.odometry_learning import load_models
    from wayfinder.robot import realistic_floor
    from wayfinder.experiments import replay
    _, learned, noise = load_models("models/odometry_realistic.npz")
    params = realistic_floor(enc_scale_left=0.997, enc_scale_right=1.003, scrub_coeff=0.035)
    log = run_route_with_estimator(101, OdometryEstimator(RawOdometry()), params=params).log
    base = np.maximum(1.5 * noise["learned"], [1.0, 1.0, 0.002])
    plain = replay(log, MCL(learned, report_map(), base, seed=0))
    robust = replay(log, MCL(learned, report_map(), base, seed=0, rot_noise=0.05, trans_noise=0.02, augment=True))
    assert robust.max() < 200 and robust.max() < plain.max()
