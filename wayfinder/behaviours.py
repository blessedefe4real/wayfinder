"""The report's three behaviours, written as its equations (1)-(8), plus the
subsumption arbiter of Figure 3.

Wheel-velocity vectors are [vL, vR] in mm/s. Positive rotation is counter-clockwise
(left), so [-v, +v] turns left and [+v, -v] turns right.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .robot import Pose
from .sensors import LEFT, MIDDLE, RIGHT


# ---------------------------------------------------------------- odometry
def angular_transition(theta_i, theta_f):
    """Eq. (1): delta-theta = theta_f - theta_i."""
    return theta_f - theta_i


def euclidean(xr, yr, xn, yn):
    """Eq. (2): d_n = sqrt((x_r - x_n)^2 + (y_r - y_n)^2)."""
    return float(np.hypot(xr - xn, yr - yn))


def turn_to_node_deg(xr, yr, xn, yn):
    """theta_n in degrees, mapped to 0-360 (theta_n^360 in the report)."""
    return float(np.degrees(np.arctan2(yn - yr, xn - xr)) % 360.0)


def linear_state(d_n, y_d):
    """Eq. (3): delta-d is true once d_n <= y_d."""
    return d_n <= y_d


def angular_state(robot_th_deg, node_th_deg, y_theta):
    """delta-theta is true once the heading is within y_theta degrees of theta_n."""
    err = (node_th_deg - robot_th_deg + 180.0) % 360.0 - 180.0
    return abs(err) <= y_theta, err


@dataclass
class OdometryGoTo:
    """Waypoint following from odometry (x, y, theta), as in the report's first phase."""

    v: float = 100.0          # forward wheel speed
    v_turn: float = 100.0     # wheel speed when rotating on the spot
    y_theta: float = 3.0      # angle threshold (deg)
    y_d: float = 100.0        # distance threshold (mm)

    def __call__(self, odom: Pose, node):
        xn, yn = node
        d_n = euclidean(odom.x, odom.y, xn, yn)
        if linear_state(d_n, self.y_d):
            return np.array([0.0, 0.0]), True, d_n
        ok, err = angular_state(np.degrees(odom.th) % 360, turn_to_node_deg(odom.x, odom.y, xn, yn),
                                self.y_theta)
        if not ok:
            s = np.sign(err)
            return np.array([-s * self.v_turn, s * self.v_turn]), False, d_n
        return np.array([self.v, self.v]), False, d_n


# ---------------------------------------------------------------- tracking
def approach_vector(sonar, v, y_a):
    """Eq. (4): stop when the middle sonars u_M see something closer than y_a."""
    if sonar[MIDDLE].min() < y_a:
        return np.array([0.0, 0.0])
    return np.array([v, v])


def tracking_vector(blob_xc, image_width, sonar, v, y_a):
    """Eq. (5): turn towards the blob if it is in the left or right third of the image,
    otherwise use the approach vector."""
    W = image_width
    if blob_xc is not None:
        if 0 < blob_xc < W / 3:
            return np.array([-v, v])
        if 2 * W / 3 < blob_xc < W:
            return np.array([v, -v])
    return approach_vector(sonar, v, y_a)


# ---------------------------------------------------------------- avoidance
def collision_vector(v_current, v, rng):
    """Eq. (6): when the robot has stopped (vL = vR = 0) pick one of the two spin
    directions from ~U{[-v, +v], [+v, -v]} at random; otherwise drive forward."""
    if np.allclose(v_current, 0.0):
        return np.array([-v, v]) if rng.random() < 0.5 else np.array([v, -v])
    return np.array([v, v])


def avoidance_vector(sonar, v, y_a):
    """Eq. (7): compare how many left and right sonars are inside the range threshold
    and turn away from the busier side. Returns None when nothing is close
    (the behaviour is inactive) and 'tie' when both sides are equally blocked."""
    nL = int((sonar[LEFT] < y_a).sum())
    nR = int((sonar[RIGHT] < y_a).sum())
    if nL == 0 and nR == 0:
        return None
    if nL > nR:
        return np.array([v, -v])    # obstacle on the left -> turn right
    if nR > nL:
        return np.array([-v, v])    # obstacle on the right -> turn left
    return "tie"


@dataclass
class Subsumption:
    """Figure 3: Avoid suppresses the task layer (GoTo or Track). An untrap layer
    (eq. 8's escape vector v_u) sits on top and fires when the robot stops making
    progress.

    `hold_steps` keeps a chosen spin direction for a few control ticks; without it the
    controller dithers left/right in front of a flat wall. This is an implementation
    detail the report does not specify.
    """

    v: float = 100.0
    y_a: float = 500.0
    hold_steps: int = 8
    stuck_window: int = 50          # ticks (5 s at 10 Hz)
    stuck_dist: float = 150.0       # mm moved within the window
    escape_steps: int = 25
    bypass_steps: int = 0           # >0: after an avoid turn, drive forward this many
                                    # ticks if the front is clear (not in the report)
    rng: np.random.Generator = field(default_factory=np.random.default_rng)

    def __post_init__(self):
        self.reset()

    def reset(self):
        self._hold = 0
        self._held = None
        self._escape = 0
        self._escape_dir = 1.0
        self._bypass = 0
        self._history = []
        self.active = "task"

    def __call__(self, sonar, odom: Pose, task_cmd, v_current):
        v = self.v
        # only forward-driving ticks count towards "stuck"; spinning on the spot is
        # what the odometry behaviour is supposed to do at a waypoint
        if np.sum(task_cmd) <= 0:
            self._history.clear()
        self._history.append((odom.x, odom.y))
        if len(self._history) > self.stuck_window:
            self._history.pop(0)

        # --- untrap layer (eq. 8): reverse, then spin in a random direction
        if self._escape > 0:
            self._escape -= 1
            self.active = "untrap"
            if self._escape > self.escape_steps // 2:
                return np.array([-v, -v])
            return np.array([-self._escape_dir * v, self._escape_dir * v])
        if len(self._history) == self.stuck_window:
            (x0, y0), (x1, y1) = self._history[0], self._history[-1]
            if np.hypot(x1 - x0, y1 - y0) < self.stuck_dist:
                self._escape = self.escape_steps
                self._escape_dir = 1.0 if self.rng.random() < 0.5 else -1.0
                self._history.clear()
                self.active = "untrap"
                return np.array([-v, -v])

        # --- avoid layer (eqs. 6-7)
        if self._hold > 0:
            self._hold -= 1
            self.active = "avoid"
            if self._hold == 0:
                self._bypass = self.bypass_steps
            return self._held
        cmd = avoidance_vector(sonar, v, self.y_a)
        if cmd is None and self._bypass > 0:
            self._bypass -= 1
            self.active = "bypass"
            return np.array([v, v])
        if cmd is not None:
            if isinstance(cmd, str):  # both sides blocked: eq. (6) random spin
                cmd = collision_vector(np.zeros(2), v, self.rng)
            self._held, self._hold = cmd, self.hold_steps
            self.active = "avoid"
            return cmd

        self.active = "task"
        return np.asarray(task_cmd, float)
