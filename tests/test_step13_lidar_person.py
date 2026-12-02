import numpy as np

from wayfinder.lidar import Lidar2D
from wayfinder.lidar_person import STILL_TICKS, LidarPersonTracker, clusters
from wayfinder.mission import WAYFINDER_V13, MissionController, mission_world
from wayfinder.planning import plan_path
from wayfinder.robot import Pose
from wayfinder.slam import GridMap

W = mission_world()
LID = Lidar2D(noise_frac=0.0)


def scan(pose, person):
    return LID.read(pose, W, np.random.default_rng(0), extra_circles=np.array([[*person, 150.0]]))


def test_person_cluster_found_at_the_right_place():
    pose, person = Pose(-3415.0, -4740.0, np.pi / 2), (-3415.0, -3740.0)
    c = [x for x in clusters(scan(pose, person)) if abs(x[0]) < np.deg2rad(5)]
    assert len(c) == 1 and abs(c[0][1] - 1000.0) < 60          # centre ~1 m ahead


def test_track_needs_camera_confirmation_then_follows_through_a_turn():
    pose, person = Pose(-3415.0, -4740.0, np.pi / 2), np.array([-3415.0, -3740.0])
    t = LidarPersonTracker()
    t.update(scan(pose, person), pose)                         # no camera: no track
    assert not t.valid
    for _ in range(3):                                         # three camera-backed sightings
        t.update(scan(pose, person), pose, camera_phi=np.pi / 2, camera_fresh=True)
    assert t.valid
    for k in range(30):                                        # person walks right; robot turns away
        person = person + [30.0, 0.0]
        pose = Pose(pose.x, pose.y, pose.th + np.deg2rad(4))
        t.update(scan(pose, person), pose)                     # no camera at all
    assert t.valid and np.hypot(*(np.array(t.position()) - person)) < 150


def test_a_still_track_beside_the_robot_is_dropped_as_furniture():
    pose, person = Pose(-3415.0, -4740.0, np.pi / 2), np.array([-3415.0, -3740.0])
    t = LidarPersonTracker()
    for _ in range(3):
        t.update(scan(pose, person), pose, camera_phi=np.pi / 2, camera_fresh=True)
    for _ in range(STILL_TICKS + 1):
        t.update(scan(pose, person), pose)
    assert not t.valid and t.drops["still"] == 1 and len(t.rejected) == 1


def test_planner_goes_round_a_wall():
    L = np.zeros((60, 60)); L[30, 0:55] = 5.0                   # a wall with a gap at the top
    g = GridMap(L, -3000.0, -3000.0, 100.0)
    p = plan_path(g, (-1000.0, -2000.0), (1000.0, -2000.0))
    assert p is not None and max(y for _, y in p) > 2400       # through the gap, not the wall


def test_v13_keeps_mapping_furniture_but_not_the_person():
    c = MissionController(WAYFINDER_V13, W)
    c.reset(Pose(0.0, 0.0, 0.0))
    c.phase = "track"
    c.ptrack._init(np.array([1000.0, 0.0]))
    from wayfinder.interface import Observation
    z = LID.read(Pose(0.0, 0.0, 0.0), W, np.random.default_rng(0), extra_circles=np.array([[1000.0, 0.0, 150.0]]))
    c.step(Observation(0.0, np.full(8, 3000.0), (0.0, 0.0), np.zeros((48, 64, 3)), z))
    assert c.est.map_occupied and c.est.skip_circle is not None
