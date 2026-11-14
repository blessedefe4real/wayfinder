"""Step 5: robot interface, mission controller, scenario layout, stress hooks, ROS
conversions."""
import numpy as np
import pytest

from wayfinder.interface import Observation, SimRobot
from wayfinder.mission import (MISSION_LOOKALIKES, MISSION_OBSTACLES, PERSON_ROUTE, PERTURBATIONS,
                               REPORT_STACK, WAYFINDER, MissionController, mission_world, run_mission)
from wayfinder.robot import Pose
from wayfinder.ros_conversions import image_to_frame, pointcloud_to_sonar, twist_to_wheels, wheels_to_twist
from wayfinder.sensors import SONAR_ANGLES_DEG, SonarRing
from wayfinder.vision.render import H, W, Lighting, make_scene, render
from wayfinder.world import REPORT_NODES, World, box_walls, report_map


def _seg_dist(c, a, b):
    ab = b - a
    t = np.clip(np.dot(c - a, ab) / np.dot(ab, ab), 0, 1)
    return np.linalg.norm(a + t * ab - c)


# ------------------------------------------------------------------ scenario
def test_person_route_keeps_clear_of_every_obstacle():
    w = mission_world()
    P = PERSON_ROUTE
    for c in w.circles:
        d = min(_seg_dist(c[:2], P[i], P[i + 1]) for i in range(len(P) - 1)) - c[2]
        assert d > 350, f"person passes {d:.0f} mm from {c}"
    assert all(w.clearance(*p) > 500 for p in P)


def test_lookalikes_are_off_the_route_and_the_route_obstacle_blocks_it():
    route = np.vstack([[0.0, 0.0], REPORT_NODES[:5]])
    for c in MISSION_LOOKALIKES:
        d = min(_seg_dist(c[:2], route[i], route[i + 1]) for i in range(len(route) - 1)) - c[2]
        assert d > 400
    blocker = MISSION_OBSTACLES[0]
    assert _seg_dist(blocker[:2], REPORT_NODES[3], REPORT_NODES[4]) < blocker[2]   # on the n4->n5 leg


# ------------------------------------------------------------------ interface
def test_sim_robot_observation_and_command():
    w = World(box_walls(-3000, -3000, 3000, 3000))
    sim = SimRobot(w, make_scene(w, np.random.default_rng(0)), seed=0)
    sim.reset(0, 0, 0)
    obs = sim.observe()
    assert obs.sonar_mm.shape == (8,) and obs.encoders is None and obs.image.shape == (H, W, 3)
    sim.command(200, 200)
    obs = sim.observe()
    assert obs.encoders is not None and sim.pose.x == pytest.approx(20, rel=0.1)


def test_stress_hooks_change_the_sensors():
    w = World(box_walls(-3000, -3000, 3000, 3000))
    sc = make_scene(w, np.random.default_rng(0))
    a, _, la = render(sc, Pose(), (2000, 300), Lighting(noise=0))
    b, _, lb = render(sc, Pose(), (2000, 300), Lighting(noise=0), yaw_deg=4.0)
    assert lb["xc"] > la["xc"]                        # camera turned left -> target moves right
    _, _, lc = render(sc, Pose(), (2000, 300), Lighting(noise=0), fov_deg=66.0)
    assert abs(lc["xc"] - W / 2) < abs(la["xc"] - W / 2)   # wider lens -> nearer the centre
    s = SonarRing(dropout_p=1.0).read(Pose(), w, np.random.default_rng(0))
    assert (s == 5000).all()
    assert set(PERTURBATIONS["All of the above"]) >= {"camera_fov_deg", "sonar_dropout", "moved_furniture"}


# ------------------------------------------------------------------ controller
def test_controller_never_needs_ground_truth():
    """MissionController.step only takes an Observation (no pose, no world truth)."""
    c = MissionController(REPORT_STACK, report_map())
    c.reset(Pose())
    cmd = c.step(Observation(0.0, np.full(8, 5000.0), None, np.zeros((H, W, 3), np.float32)))
    assert cmd.shape == (2,)


def test_search_point_is_never_inside_furniture():
    c = MissionController(REPORT_STACK, mission_world())
    pose = Pose(-3132, -3449, 0)
    p = c._free_point_along(pose, np.deg2rad(123), 1500)        # this ray ends inside a chair
    assert p is not None and c.map.clearance(*p) > 500


def test_wayfinder_completes_the_mission_in_report_conditions():
    r = run_mission(WAYFINDER, seed=100, floor="default", lighting_strength=0.0, distractors=False,
                    obstacles=False)
    assert r.route_done and r.success and not r.collided
    assert r.true_error_at_n5 < 150


# ------------------------------------------------------------------ ROS 2 conversions
def test_pointcloud_to_sonar_assigns_points_to_beams():
    pts = np.array([[1.2, 0.0],                     # straight ahead: sonars at +/-10 deg
                    [0.0, 0.8],                     # left: sonar 0 (90 deg)
                    [0.6 * np.cos(np.deg2rad(-50)), 0.6 * np.sin(np.deg2rad(-50))]])
    s = pointcloud_to_sonar(pts)
    left = list(SONAR_ANGLES_DEG).index(90)
    r50 = list(SONAR_ANGLES_DEG).index(-50)
    assert s[left] == pytest.approx(600) and s[r50] == pytest.approx(400)
    assert s[3] == pytest.approx(1000) and s[4] == pytest.approx(1000)
    assert pointcloud_to_sonar(np.zeros((0, 2))).min() == 5000


def test_twist_and_wheel_speeds_round_trip():
    vL, vR = twist_to_wheels(0.25, 0.6)
    assert wheels_to_twist(vL, vR) == pytest.approx((0.25, 0.6))
    assert wheels_to_twist(-100, 100) == pytest.approx((0.0, 200 / 330))


def test_image_to_frame_resizes_and_handles_bgr():
    img = np.zeros((480, 640, 3), np.uint8)
    img[:, :320] = (255, 0, 0)                      # left half red (RGB)
    f = image_to_frame(img, 480, 640, "rgb8")
    assert f.shape == (H, W, 3)
    assert f[:, : W // 2 - 1, 0].min() > 0.99 and f[:, W // 2 + 1:, 0].max() < 0.01
    fb = image_to_frame(img, 480, 640, "bgr8")
    assert fb[:, : W // 2 - 1, 2].min() > 0.99      # read as BGR, red becomes blue
    wide = np.zeros((720, 1280, 3), np.uint8)
    assert image_to_frame(wide, 720, 1280).shape == (H, W, 3)
