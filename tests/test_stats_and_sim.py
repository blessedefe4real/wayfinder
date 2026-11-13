import numpy as np
import pytest

from wayfinder import report_data as R
from wayfinder.experiments import run_odometry_phase, run_tracking_phase
from wayfinder.robot import Pose, integrate
from wayfinder.sensors import BlobCamera, SonarRing
from wayfinder.stats import correlation, covariance, mean, std, summarise
from wayfinder.world import World, box_walls


# ----------------------------------------------------- Section IV statistics
@pytest.mark.parametrize("phase", ["odometry", "tracking"])
def test_tables_reproduce_reported_means_sds_and_covariance(phase):
    d = getattr(R, f"{phase.upper()}_D")
    t = getattr(R, f"{phase.upper()}_T")
    rep = R.REPORTED[phase]
    assert mean(d) == pytest.approx(rep["mean_distance"], abs=0.01)
    assert mean(t) == pytest.approx(rep["mean_time"], abs=0.05)
    assert std(d) == pytest.approx(rep["std_distance"], abs=0.01)
    assert std(t) == pytest.approx(rep["std_time"], abs=0.01)
    assert covariance(d, t) == pytest.approx(rep["covariance"], abs=0.01)


def test_correlation_is_bounded_and_corrects_the_reported_value():
    rho_odo = correlation(R.ODOMETRY_D, R.ODOMETRY_T)
    rho_trk = correlation(R.TRACKING_D, R.TRACKING_T)
    assert -1 <= rho_odo <= 1 and -1 <= rho_trk <= 1
    assert rho_odo == pytest.approx(np.corrcoef(R.ODOMETRY_D, R.ODOMETRY_T)[0, 1])
    assert rho_trk == pytest.approx(np.corrcoef(R.TRACKING_D, R.TRACKING_T)[0, 1])
    assert rho_trk == pytest.approx(0.583, abs=1e-3)   # report printed 9.77


def test_table_euclidean_column_is_eq2_to_the_figure4_node():
    # d(x, y) in Figs. 5 and 8 is eq. (2) between the logged pose and n5 / n6
    from wayfinder.world import REPORT_NODES
    d5 = np.hypot(*(R.ODOMETRY_XY - REPORT_NODES[4]).T)
    assert np.allclose(d5, R.ODOMETRY_D, atol=1e-4)
    d6 = np.hypot(*(R.TRACKING_XY - REPORT_NODES[5]).T)
    print(np.c_[d6, R.TRACKING_D])
    assert np.allclose(d6, R.TRACKING_D, atol=1e-4)


# ----------------------------------------------------------- simulator
def test_integrate_straight_and_spin():
    p = integrate(Pose(0, 0, 0), 100, 100, 1.0, 330)
    assert (p.x, p.y, p.th) == pytest.approx((100, 0, 0))
    p = integrate(Pose(0, 0, 0), -100, 100, 1.0, 330)
    assert (p.x, p.y) == pytest.approx((0, 0), abs=1e-9) and p.th == pytest.approx(200 / 330)


def test_raycast_hits_wall_and_circle():
    w = World(box_walls(-1000, -1000, 1000, 1000), [[500, 0, 100]])
    d = w.raycast(0, 0, [0.0, np.pi / 2, np.pi], 5000)
    assert d == pytest.approx([400, 1000, 1000])


def test_sonar_sees_wall_ahead():
    w = World(box_walls(-1000, -3000, 1500, 3000))
    s = SonarRing(noise_std_frac=0).read(Pose(0, 0, 0), w, np.random.default_rng(0))
    assert s[3] == pytest.approx(1300, rel=0.02) and s[4] == pytest.approx(1300, rel=0.02)


def test_camera_puts_left_targets_in_left_third():
    cam = BlobCamera(p_detect_near=1.0, pixel_noise_std=0)
    w = World()
    xc, _ = cam.detect(Pose(0, 0, 0), (1000, 400, 100), w, np.random.default_rng(0))
    assert xc < cam.width / 3
    assert cam.detect(Pose(0, 0, 0), (-1000, 0, 100), w, np.random.default_rng(0)) is None


# ------------------------------------------- the report's two experiments
def test_odometry_phase_reaches_n5_like_the_report():
    r = run_odometry_phase(seed=3)
    assert not r.collided
    assert r.distance <= 100                    # eq. (3) with y_d = 100 mm
    assert 120 < r.time < 160                   # report: 141.2 s mean


def test_tracking_phase_stops_in_front_of_target():
    r = run_tracking_phase(seed=3)
    assert not r.collided and r.time < 200
