"""Step 3: floor model, motion models, learned odometry and Monte Carlo Localisation."""
import numpy as np
import pytest

from wayfinder.estimation import (MCL, OdometryEstimator, RawOdometry, body_increment, compose)
from wayfinder.experiments import replay, run_route_with_estimator
from wayfinder.ml.mlp import MLPRegressor
from wayfinder.ml.odometry_learning import (calibration_drives, fit_learned, fit_linear,
                                            residual_std)
from wayfinder.robot import P3DX, P3DXParams, Pose, integrate, realistic_floor
from wayfinder.world import report_map


def test_body_increment_and_compose_are_inverse():
    p0, p1 = Pose(100, -50, 0.7), Pose(160, 20, 1.1)
    x, y, th = compose(p0.x, p0.y, p0.th, body_increment(p0, p1))
    assert (x, y, th) == pytest.approx((p1.x, p1.y, p1.th))


def test_raw_odometry_estimator_matches_arias_odometry():
    rng = np.random.default_rng(0)
    robot = P3DX(rng=rng); robot.reset(0, 0, 0)
    est = OdometryEstimator(RawOdometry()); est.reset(Pose())
    for k in range(200):
        robot.step(150 + 50 * np.sin(k / 10), 150 - 50 * np.sin(k / 7), 0.1)
        est.predict(*robot.last_encoder, 0.1)
    assert (est.pose.x, est.pose.y, est.pose.th) == pytest.approx(
        (robot.odom.x, robot.odom.y, robot.odom.th), abs=1e-6)


def test_default_floor_has_no_scrub_and_realistic_floor_under_rotates():
    for params, expect in [(P3DXParams(slip_std=0, enc_noise_std=0), 1.0),
                           (realistic_floor(slip_std=0, enc_noise_std=0), None)]:
        robot = P3DX(params=params); robot.reset()
        robot.step(-150, 150, 0.1)                        # spin at 0.91 rad/s
        w_wheels = 300 / 330
        ratio = robot.pose.th / (w_wheels * 0.1)
        if expect:
            assert ratio == pytest.approx(1.0)
        else:
            assert ratio == pytest.approx(1 - 0.02 * w_wheels)


def test_linear_calibration_recovers_wheel_scale_errors():
    p = P3DXParams()
    E, INC = calibration_drives(p, n_drives=80, seed=0)
    A = fit_linear(E, INC).A
    # v = (vL + vR) / 2 with encoders reading scale * true wheel speed
    assert A[0] == pytest.approx([0.5 / p.enc_scale_left, 0.5 / p.enc_scale_right], rel=2e-3)
    assert A[1] == pytest.approx([-1 / (330 * p.enc_scale_left), 1 / (330 * p.enc_scale_right)], rel=5e-3)


def test_learned_model_captures_scrub_that_linear_cannot():
    p = realistic_floor()
    E, INC = calibration_drives(p, n_drives=150, seed=0)
    Ev, INCv = calibration_drives(p, n_drives=30, seed=1)
    lin = fit_linear(E, INC)
    learned, _ = fit_learned(E, INC, lin, epochs=20)
    raw_err, lin_err, nn_err = (residual_std(m, Ev, INCv)[2] for m in (RawOdometry(), lin, learned))
    assert raw_err > lin_err > nn_err


def test_mlp_regressor_gradients_match_finite_differences():
    rng = np.random.default_rng(0)
    m = MLPRegressor(3, 2, hidden=(5, 4), seed=1)
    X, Y = rng.normal(size=(30, 3)), rng.normal(size=(30, 2))
    grads = m.gradients(X, Y)
    for P, G in zip(m.W + m.b, grads):
        idx = tuple(rng.integers(0, n) for n in P.shape)
        old = P[idx]
        P[idx] = old + 1e-5; lp = m.loss(X, Y)
        P[idx] = old - 1e-5; lm = m.loss(X, Y)
        P[idx] = old
        assert G[idx] == pytest.approx((lp - lm) / 2e-5, rel=1e-4, abs=1e-9)


def test_mlp_regressor_fits_a_smooth_function():
    rng = np.random.default_rng(0)
    X = rng.uniform(-2, 2, (3000, 1)); Y = np.sin(2 * X)
    m = MLPRegressor(1, 1, hidden=(32,))
    m.fit(X, Y, epochs=80, lr=1e-2)
    assert np.sqrt(np.mean((m.predict(X) - Y) ** 2)) < 0.05


def test_mcl_beats_dead_reckoning_on_the_report_route():
    run = run_route_with_estimator(0, OdometryEstimator(RawOdometry()))
    log = {k: v[:600] for k, v in run.log.items()}         # first 60 s
    dr = replay(log, OdometryEstimator(RawOdometry()))
    mcl = replay(log, MCL(RawOdometry(), report_map(), [1.0, 1.0, 0.002], n_particles=150, seed=0))
    assert mcl.mean() < 30 and mcl[-1] < dr[-1]


def test_estimator_in_control_still_completes_the_route():
    r = run_route_with_estimator(4, OdometryEstimator(RawOdometry()))
    assert r.reached and not r.collided and 120 < r.time < 160
