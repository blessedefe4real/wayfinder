"""Step 4: target tracking from camera frames.

Controllers
-----------
* `ThirdsController`: the report's eq. (5). Turn left/right if the blob is in the left/
  right third of the image, otherwise approach (eq. 4). Works with any detector.
* `KalmanController`: a Kalman filter on the target's bearing in the odometry frame
  (constant angular-velocity model). It predicts through missed detections, rejects
  detections that jump away from the prediction (a red chair is not the person),
  steers proportionally, and searches in the direction the target was last moving.
  With the CNN it uses all plausible detections and keeps the one that agrees with
  the prediction.

`run_vision_tracking` re-runs the report's tracking phase (a person carries the card
from n5 to n6) with rendered camera frames, optional look-alike furniture and
lighting changes.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..behaviours import approach_vector, tracking_vector
from ..robot import P3DX, wrap_pi
from ..sensors import MIDDLE, SonarRing
from ..world import REPORT_NODES, World, report_map
from .render import PERSON, Lighting, W, make_scene, pixel_to_bearing, render

DT = 0.1
V = 100.0                     # report's wheel speed for tracking
Y_A = 500.0                   # approach stop distance (eq. 4)
AXLE = 330.0


# --------------------------------------------------------------- controllers
class ThirdsController:
    """Eq. (5) with eq. (4): the report's tracking behaviour."""

    def __init__(self, detector):
        self.detector = detector
        self.name = f"{detector.name} + eq. 5"

    def reset(self, odom):
        self.last_detection = None

    def act(self, img, sonar, odom):
        xc = self.detector.detect(img)
        self.last_detection = xc
        return tracking_vector(xc, W, sonar, V, Y_A)


class BearingKalman:
    """State [phi, phi_dot]: target bearing in the odometry frame and its rate."""

    def __init__(self, q=0.05, r=np.deg2rad(3.0) ** 2, gate=3.0):
        self.q, self.r, self.gate = q, r, gate
        self.x = None

    def init(self, phi):
        self.x = np.array([phi, 0.0])
        self.P = np.diag([np.deg2rad(5) ** 2, 0.2 ** 2])

    def predict(self, dt):
        F = np.array([[1, dt], [0, 1]])
        Q = self.q * np.array([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]])
        self.x = F @ self.x
        self.x[0] = wrap_pi(self.x[0])
        self.P = F @ self.P @ F.T + Q

    def innovation(self, phi):
        nu = float(wrap_pi(phi - self.x[0]))
        S = self.P[0, 0] + self.r
        return nu, S

    def update(self, phi):
        nu, S = self.innovation(phi)
        K = self.P[:, 0] / S
        self.x = self.x + K * nu
        self.x[0] = wrap_pi(self.x[0])
        self.P = self.P - np.outer(K, self.P[0])


class KalmanController:
    def __init__(self, detector, k_turn=2.0, w_max=200.0 / AXLE, spin_above=np.deg2rad(25),
                 reacquire_after=30, candidate_p=0.15, confirm_frames=1, lose_after=None):
        """confirm_frames: consecutive consistent detections (within 6 deg) needed to
        start a track; lose_after: ticks without an accepted detection before the track
        is dropped and the robot searches again. The step-4 benchmark uses the defaults
        (1, never); the step-5 mission, which starts by searching a cluttered room,
        uses 3 and 30."""
        self.detector = detector
        self.k, self.w_max, self.spin_above = k_turn, w_max, spin_above
        self.reacquire_after = reacquire_after
        self.candidate_p = candidate_p
        self.confirm_frames, self.lose_after = confirm_frames, lose_after
        self.name = f"{detector.name} + Kalman tracker"

    def reset(self, odom):
        self.kf = BearingKalman()
        self.misses = 0
        self.pending = []
        self.search_dir = 1.0
        self.last_detection = None

    def _candidates(self, img):
        """All plausible target columns (pixels). The CNN gives a probability per column
        bin, so every bin above `candidate_p` is a candidate; other detectors give one."""
        if hasattr(self.detector, "bin_probs"):
            p = self.detector.bin_probs(img)
            if p[-1] >= self.detector.threshold:
                return []
            bins = np.nonzero(p[:-1] >= self.candidate_p)[0]
            if len(bins) == 0:
                bins = [int(p[:-1].argmax())]
            return [(b + 0.5) * W / (len(p) - 1) for b in bins]
        xc = self.detector.detect(img)
        return [] if xc is None else [xc]

    def act(self, img, sonar, odom):
        cands = [wrap_pi(odom.th + pixel_to_bearing(xc)) for xc in self._candidates(img)]
        self.last_detection = None
        if self.kf.x is not None and self.lose_after and self.misses >= self.lose_after:
            self.search_dir = 1.0 if self.kf.x[1] >= 0 else -1.0     # search the way it went
            self.kf.x, self.misses, self.pending = None, 0, []
        if self.kf.x is None:
            if cands:
                c = cands[0]
                if self.pending and abs(wrap_pi(c - self.pending[-1])) > np.deg2rad(6):
                    self.pending = []
                self.pending.append(c)
                if len(self.pending) >= self.confirm_frames:
                    self.kf.init(c)
                    self.pending = []
                    self.last_detection = c
                else:
                    return np.zeros(2)               # hold still while confirming
            else:                                   # nothing seen: search on the spot
                self.pending = []
                return np.array([-0.5 * V, 0.5 * V]) * self.search_dir
        else:
            self.kf.predict(DT)
            if cands:
                scored = [(abs(self.kf.innovation(c)[0]) / np.sqrt(self.kf.innovation(c)[1]), c) for c in cands]
                z, c = min(scored)
                if z <= self.kf.gate:
                    self.kf.update(c)
                    self.misses = 0
                    self.last_detection = c
                elif self.misses >= self.reacquire_after:   # lost for 3 s: trust the camera again
                    self.kf.init(c)
                    self.misses = 0
                    self.last_detection = c
                else:
                    self.misses += 1
            else:
                self.misses += 1
        err = float(wrap_pi(self.kf.x[0] - odom.th))
        w = float(np.clip(self.k * err, -self.w_max, self.w_max)) if abs(err) > np.deg2rad(3) else 0.0
        if abs(err) > self.spin_above:
            v = 0.0
        else:
            v = approach_vector(sonar, V, Y_A)[0]
        return np.array([v - w * AXLE / 2, v + w * AXLE / 2])


# ----------------------------------------------------------------- scenarios
ROUTES = {
    # the report's phase 2: straight from n5 to n6
    "report": [REPORT_NODES[4], REPORT_NODES[5]],
    # same start and end, but the person walks a dog-leg: sharper bearing changes
    "turning": [REPORT_NODES[4], np.array([-2300.0, -1900.0]), np.array([-3500.0, -900.0]), REPORT_NODES[5]],
}
#: red/pink look-alike furniture placed beside the routes (x, y, r)
DISTRACTORS = np.array([[-1050.0, -2500.0, 220.0], [-2950.0, -3100.0, 220.0], [-2650.0, -250.0, 220.0]])


def scenario_world(distractors: bool) -> World:
    w = report_map()
    if distractors:
        w = World(w.segments, np.vstack([w.circles, DISTRACTORS]))
    return w


@dataclass
class TrackingResult:
    success: bool
    collided: bool
    time: float
    final_gap_mm: float
    detected_frac: float           # ticks where the controller had a detection
    wrong_frac: float              # ticks where that detection was not the card (> 8 deg off)
    path: np.ndarray
    person_path: np.ndarray


def run_vision_tracking(controller, seed: int, route="report", distractors=True, lighting_strength=1.0,
                        person_speed=60.0, max_time=300.0) -> TrackingResult:
    rng = np.random.default_rng(seed)
    world = scenario_world(distractors)
    scene = make_scene(world, rng, distractor_p=0.0)
    if distractors:            # the look-alikes are the last circles: make them red/pink
        from .render import CARD_HSV, hsv
        k = len(DISTRACTORS)
        scene.furniture_rgb[-k:] = [hsv(CARD_HSV[0] + rng.uniform(-0.02, 0.02), rng.uniform(0.7, 0.9),
                                        rng.uniform(0.7, 0.9)) for _ in range(k)]
        scene.furniture_h[-k:] = rng.uniform(800, 1100, k)
    light = Lighting.random(rng, lighting_strength)
    wp = ROUTES[route]
    robot = P3DX(rng=rng)
    start_dir = wp[1] - wp[0]
    robot.reset(*wp[0], np.arctan2(start_dir[1], start_dir[0]) + rng.normal(0, np.deg2rad(5)))
    person = wp[0] + 1200 * start_dir / np.linalg.norm(start_dir)
    leg = 1
    sonar = SonarRing()
    controller.reset(robot.odom)
    t, still, n_det, n_wrong = 0.0, 0, 0, 0
    path, ppath, collided, success = [], [], False, False
    while t < max_time:
        # the person walks the route, waiting when the robot falls > 2.5 m behind
        gap = np.hypot(*(person - (robot.pose.x, robot.pose.y)))
        if leg < len(wp) and gap < 2500:
            d = wp[leg] - person
            n = np.linalg.norm(d)
            step = min(person_speed * DT, n)
            person = person + (d / n * step if n > 1e-9 else 0)
            if np.linalg.norm(wp[leg] - person) < 1e-6:
                leg += 1
        blob = np.array([[*person, PERSON["radius"]]])
        img, _, label = render(scene, robot.pose, tuple(person), light, rng)
        s = sonar.read(robot.pose, world, rng, extra_circles=blob)
        cmd = controller.act(img, s, robot.odom)
        det = controller.last_detection
        if det is not None:
            n_det += 1
            true_b = np.arctan2(person[1] - robot.pose.y, person[0] - robot.pose.x)
            # Thirds controller reports pixels; Kalman reports a world bearing
            b = det if isinstance(controller, KalmanController) else robot.odom.th + pixel_to_bearing(det)
            if abs(wrap_pi(b - true_b)) > np.deg2rad(8):
                n_wrong += 1
        robot.step(*cmd, DT)
        t += DT
        path.append((robot.pose.x, robot.pose.y)); ppath.append(tuple(person))
        if world.collides(robot.pose.x, robot.pose.y, robot.params.radius, blob):
            collided = True
            break
        gap = np.hypot(*(person - (robot.pose.x, robot.pose.y)))
        arrived = leg >= len(wp)
        # success: the person has arrived at the end of the route and the robot has
        # stopped (no forward motion) in front of them, within 1.1 m (normal stand-off
        # is ~0.85 m: y_a plus sonar mount plus the person's radius)
        stopped = abs(cmd[0] + cmd[1]) < 1e-6
        still = still + 1 if (arrived and stopped and gap < 1100 and s[MIDDLE].min() < Y_A) else 0
        if still >= 10:
            success = True
            break
    ticks = max(len(path), 1)
    return TrackingResult(success, collided, round(t, 1), float(gap), n_det / ticks, n_wrong / ticks,
                          np.array(path), np.array(ppath))
