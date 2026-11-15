"""Step 8: occupancy grid map and RBPF SLAM."""
import numpy as np
import pytest

from wayfinder.estimation import MCL, OdometryEstimator, RawOdometry, expected_sonar
from wayfinder.experiments import replay, run_route_with_estimator
from wayfinder.mapping import EvidenceGrid
from wayfinder.mission import DR_MAPPING, WAYFINDER_V8, MissionController, mission_world
from wayfinder.robot import Pose, realistic_floor
from wayfinder.sensors import SonarRing
from wayfinder.slam import GridMap, GridSLAM, map_quality, true_occupancy
from wayfinder.world import REPORT_NODES, World, box_walls, report_map

BOX = World(box_walls(-2000, -2000, 2000, 2000), [[800, 0, 250]])


def _rasterised(world, res=100.0):
    g = EvidenceGrid(-3000, -3000, 3000, 3000, res=res)
    occ = true_occupancy(world, g, within=60.0)
    return GridMap(np.where(occ, 5.0, -5.0), g.x0, g.y0, res)


def test_gridmap_raycast_and_clearance_agree_with_the_vector_map():
    gm = _rasterised(BOX)
    angles = np.deg2rad([0, 90, 180, -90, 45])
    r_grid = gm.raycast(0, 0, angles, 5000)
    r_true = BOX.raycast(0, 0, angles, 5000)
    assert np.allclose(r_grid, r_true, atol=130)
    assert gm.clearance(0, 0) == pytest.approx(BOX.clearance(0, 0), abs=130)
    assert gm.collides(800, 300, 260) and not gm.collides(-500, -500, 260)


def test_expected_sonar_works_on_a_grid_map():
    gm = _rasterised(BOX)
    e_grid = expected_sonar(gm, [[0, 0, 0]])[0]
    e_true = expected_sonar(BOX, [[0, 0, 0]])[0]
    # 100 mm cells: a beam whose cone edge grazes an object (here the +/-30 deg sonars
    # pass 47 mm from the chair) can hit in the grid but not in the exact geometry
    assert (np.abs(e_grid - e_true) < 150).sum() >= 6


def test_map_quality_metric():
    t = np.zeros((20, 20), bool); t[10, :] = True
    perfect = map_quality(t, t, np.ones_like(t))
    assert perfect["precision"] == 1.0 and perfect["recall"] == 1.0
    junk = np.zeros_like(t); junk[0, 0] = True
    assert map_quality(junk, t, np.ones_like(t))["precision"] == 0.0


def test_slam_with_perfect_odometry_maps_the_room():
    """With a noise-free motion model the particles agree and the map is right."""
    class Perfect:
        def __init__(self): self.robot = None
        def increment(self, eL, eR, dt): return self._inc
    log = run_route_with_estimator(3, OdometryEstimator(RawOdometry())).log
    truth_poses = np.vstack([[0, 0, 0], log["true"][:-1]])
    from wayfinder.estimation import body_increment
    m = Perfect()
    slam = GridSLAM(m, [0.0, 0.0, 0.0], n_particles=3, rot_noise=0, trans_noise=0, seed=0)
    slam.reset(Pose())
    for k, s in enumerate(log["sonar"][:600]):
        slam.correct(s)
        m._inc = body_increment(Pose(*truth_poses[k]), Pose(*log["true"][k]))
        slam.predict(0, 0, 0.1)
    occ = slam.L[slam.best] > 1.0
    truth = true_occupancy(report_map(), slam.grid)
    q = map_quality(occ, truth, np.abs(slam.L[slam.best]) > 0.5)
    assert q["precision"] > 0.8 and q["occupied_cells"] > 50


def test_slam_beats_raw_dead_reckoning_on_a_loop():
    loop = np.vstack([REPORT_NODES[:6], [[0.0, 0.0]]])
    log = run_route_with_estimator(101, OdometryEstimator(RawOdometry()), params=realistic_floor(),
                                   nodes=loop, max_time=300).log
    dr = replay(log, OdometryEstimator(RawOdometry()))
    se = replay(log, GridSLAM(RawOdometry(), [1.0, 1.0, 0.002], seed=0))
    assert se.mean() < 0.7 * dr.mean()


def test_slam_maps_only_free_space_while_following_a_person():
    slam = GridSLAM(RawOdometry(), [1.0, 1.0, 0.002], n_particles=2)
    slam.reset(Pose())
    slam.map_occupied = False
    s = SonarRing().read(Pose(), BOX, np.random.default_rng(0))
    slam.correct(s)
    assert slam.L.max() <= 0


def test_mission_controller_uses_its_own_map_without_one_given():
    c = MissionController(WAYFINDER_V8, mission_world())
    assert isinstance(c.est, GridSLAM)
    d = MissionController(DR_MAPPING, mission_world())
    assert d.est.n == 1 and not d.est.weighting
