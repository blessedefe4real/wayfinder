"""Step 7: online self-calibration of the motion model."""
import numpy as np
import pytest

from wayfinder.estimation import RawOdometry
from wayfinder.ml.online_calibration import OnlineCalibrator, SelfCalibratedOdometry
from wayfinder.mission import WAYFINDER_V6, WAYFINDER_V7, MissionController, mission_world
from wayfinder.robot import P3DX, Pose, realistic_floor


def test_prior_is_no_correction():
    c = OnlineCalibrator()
    inc = np.array([30.0, 0.5, 0.05])
    assert c.correct(inc) == pytest.approx(inc)
    assert c.params == {"k_w": 1.0, "k_s": 0.0, "k_b": 0.0, "k_v": 1.0}


def test_correction_formula():
    c = OnlineCalibrator()
    c.beta = np.array([1.01, -0.02, 1e-5]); c.kv = 0.99
    dx, dy, dth = 30.0, 0.0, 0.06
    out = c.correct(np.array([dx, dy, dth]))
    assert out[0] == pytest.approx(0.99 * dx)
    assert out[2] == pytest.approx(1.01 * dth - 0.02 * dth * abs(dth) / 0.1 + 1e-5 * dx)


def _drive_and_learn(params, n_ticks=6000, seed=0):
    """Feed the calibrator TRUE poses as its 'MCL' teacher while the robot drives
    random straights / spins / arcs at varied speeds."""
    rng = np.random.default_rng(seed)
    robot = P3DX(params=params, rng=rng)
    robot.reset()
    cal, raw = OnlineCalibrator(), RawOdometry()
    cmd = np.zeros(2)
    for t in range(n_ticks):
        if t % 25 == 0:
            mode = rng.integers(3)
            v = rng.uniform(80, 300)
            cmd = [np.array([v, v]), np.array([-v, v]) * rng.choice([-1, 1]),
                   rng.uniform(-300, 300, 2)][mode]
        cal.observe_pose(robot.pose, True)
        robot.step(*cmd, 0.1)
        cal.observe_motion(raw.increment(*robot.last_encoder, 0.1))
    return cal


def test_learns_unequal_wheels_and_scrub_from_a_perfect_teacher():
    p = realistic_floor(enc_scale_left=0.997, enc_scale_right=1.003, scrub_coeff=0.035)
    cal = _drive_and_learn(p)
    assert cal.updates_rot > 100
    assert cal.params["k_b"] == pytest.approx((0.997 - 1.003) / 330, rel=0.25)    # wheel-size drift
    assert cal.params["k_s"] == pytest.approx(-0.035, abs=0.008)                   # scrub


def test_self_calibrated_model_beats_raw_odometry_after_learning():
    p = realistic_floor(enc_scale_left=0.997, enc_scale_right=1.003, scrub_coeff=0.035)
    cal = _drive_and_learn(p, seed=1)
    model = SelfCalibratedOdometry(RawOdometry(), cal)
    rng = np.random.default_rng(7)
    robot = P3DX(params=p, rng=rng); robot.reset()
    from wayfinder.estimation import OdometryEstimator
    raw_e, cal_e = OdometryEstimator(RawOdometry()), OdometryEstimator(model)
    raw_e.reset(Pose()); cal_e.reset(Pose())
    for k in range(1500):
        cmd = (200, 200) if (k // 60) % 2 == 0 else (-150, 150)
        robot.step(*cmd, 0.1)
        raw_e.predict(*robot.last_encoder, 0.1); cal_e.predict(*robot.last_encoder, 0.1)
    err = lambda e: np.hypot(e.pose.x - robot.pose.x, e.pose.y - robot.pose.y)
    assert err(cal_e) < 0.4 * err(raw_e)


def test_unusable_ticks_discard_the_window():
    cal = OnlineCalibrator(window=5)
    for k in range(4):
        cal.observe_pose(Pose(k * 10.0, 0, 0), True)
        cal.observe_motion(np.array([10.0, 0, 0.1]))
    cal.observe_pose(Pose(40, 0, 0), False)          # localisation lost: window thrown away
    assert cal.updates_rot == 0 and cal.start is None


def test_v06_is_unchanged_and_v07_wires_the_calibrator():
    c6 = MissionController(WAYFINDER_V6, mission_world())
    c7 = MissionController(WAYFINDER_V7, mission_world())
    assert c6.calib is None
    assert c7.calib is not None and isinstance(c7.est.model, SelfCalibratedOdometry)
