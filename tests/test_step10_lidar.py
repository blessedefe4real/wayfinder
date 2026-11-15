import numpy as np

from wayfinder.estimation import RawOdometry
from wayfinder.lidar import Lidar2D, LidarSLAM
from wayfinder.robot import Pose
from wayfinder.world import report_map


def test_lidar_matches_raycast_and_clips():
    w = report_map()
    lid = Lidar2D(noise_frac=0.0)
    z = lid.read(Pose(0, 0, 0), w, np.random.default_rng(0))
    assert z.shape == (360,)
    exp = np.clip(w.raycast(0, 0, lid.angles, lid.max_range), lid.min_range, lid.max_range)
    assert np.allclose(z, exp)


def test_lidar_mapping_marks_hits_occupied_and_path_free():
    w = report_map()
    lid = Lidar2D(noise_frac=0.0)
    m = LidarSLAM(RawOdometry(), [1, 1, 0.001], n_particles=2, lidar=lid)
    m.reset(Pose(0, 0, 0))
    z = lid.read(Pose(0, 0, 0), w, np.random.default_rng(0))
    m._integrate_all(z)
    g = m.grid
    i0, j0 = int((0 - g.x0) / g.res), int((0 - g.y0) / g.res)
    assert m.L[0, i0, j0] < 0                         # robot's own cell is free
    k = int(np.argmin(np.abs(lid.angles)))            # straight ahead
    if z[k] < lid.max_range:
        hi = int((z[k] - g.x0) / g.res)
        assert m.L[0, hi - 1:hi + 2, j0].max() > 0    # the hit is occupied
    assert np.allclose(m.L[0], m.L[1])                # identical particles, identical maps


def test_lidar_weighting_prefers_correct_pose():
    w = report_map()
    lid = Lidar2D(noise_frac=0.0)
    m = LidarSLAM(RawOdometry(), [1, 1, 0.001], n_particles=2, lidar=lid, temper=1.0)
    m.reset(Pose(0, 0, 0))
    z = lid.read(Pose(0, 0, 0), w, np.random.default_rng(0))
    for _ in range(3):
        m._integrate_all(z)
    m.P[1] = [400.0, 300.0, 0.3]                       # second particle is wrong
    m.w = np.array([0.5, 0.5])
    m._weight_lidar(z)
    assert m.P[0, 0] == 0.0 or m.w[0] > 0.5            # either resampled onto it or upweighted
    assert np.allclose(m.P[np.argmax(m.w)], [0, 0, 0])


def test_mission_stack_feeds_lidar_to_slam():
    from wayfinder.interface import SimRobot
    from wayfinder.lidar import LidarSLAM
    from wayfinder.mission import WAYFINDER_V11, MissionController, mission_world
    from wayfinder.vision.render import make_scene
    w = mission_world()
    sim = SimRobot(w, make_scene(w, np.random.default_rng(0)), camera=False, lidar=Lidar2D())
    sim.reset(0.0, 0.0, 0.0)
    obs = sim.observe()
    assert obs.lidar.shape == (360,)
    c = MissionController(WAYFINDER_V11, w)
    assert isinstance(c.est, LidarSLAM)
    c.reset(Pose(0.0, 0.0, 0.0))
    c.step(obs)
    assert (c.est.L < 0).any()                        # the lidar scan was mapped
