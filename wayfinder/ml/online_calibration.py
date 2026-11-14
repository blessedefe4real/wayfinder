"""Step 7: the robot learns its own wheel errors while it drives.

Steps 3-6 learned the motion model from calibration drives with ground truth (a
motion-capture lab on a real robot), and step 6's robust MCL only *tolerates* wheel
errors it was not calibrated for. Here the robot calibrates itself, self-supervised:
MCL (sonar against the map) tells it how far it really moved and turned over the last
few seconds; odometry tells it what the encoders claimed; the difference trains a small
correction model on top of whatever motion model it started with.

Correction model (on the base model's body-frame increment dx, dy, dtheta per tick):

    dtheta' = k_w * dtheta  +  k_s * dtheta * |dtheta / dt|  +  k_b * dx
    dx', dy' = k_v * (dx, dy)

  k_w  turn scale             (wrong axle length / wheel radius ratio)
  k_s  turn-rate scrub        (castor scrub: the body under-rotates more at speed;
                               for the simulator's floor model k_s = -scrub_coeff)
  k_b  drift when driving     (unequal wheel diameters: heading creeps while going
                               straight; rad per mm)
  k_v  forward scale

The parameters are estimated by a Kalman filter over the parameters (recursive least
squares with a prior and slow forgetting), one update per window of WINDOW ticks in
which MCL stayed confident and injected no particles.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..robot import wrap_pi

WINDOW = 30            # ticks per calibration window (3 s at 10 Hz)


@dataclass
class OnlineCalibrator:
    dt: float = 0.1
    window: int = WINDOW
    # prior: no correction, with these standard deviations
    prior_rot: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0]))
    prior_rot_sd: np.ndarray = field(default_factory=lambda: np.array([0.05, 0.05, 2e-5]))
    prior_v_sd: float = 0.03
    meas_sd_rot: float = 0.012          # MCL heading change over a window (rad)
    meas_sd_dist: float = 25.0          # MCL distance over a window (mm)
    forget: float = 0.998               # slow forgetting: floors and loads change
    bounds_rot: tuple = ((0.9, 1.1), (-0.1, 0.1), (-1e-4, 1e-4))
    bounds_v: tuple = (0.9, 1.1)

    def __post_init__(self):
        self.beta = self.prior_rot.astype(float).copy()          # [k_w, k_s, k_b]
        self.P = np.diag(self.prior_rot_sd ** 2)
        self.kv, self.Pv = 1.0, self.prior_v_sd ** 2
        self.updates_rot = self.updates_v = 0
        self.residuals = []
        self._reset_window()

    # --------------------------------------------------------------- model
    def correct(self, inc):
        """Apply the learned correction to a base body-frame increment."""
        dx, dy, dth = inc
        k_w, k_s, k_b = self.beta
        dth2 = k_w * dth + k_s * dth * abs(dth) / self.dt + k_b * dx
        return np.array([self.kv * dx, self.kv * dy, dth2])

    @property
    def params(self) -> dict:
        return {"k_w": float(self.beta[0]), "k_s": float(self.beta[1]), "k_b": float(self.beta[2]),
                "k_v": float(self.kv)}

    # ------------------------------------------------------------ learning
    def _reset_window(self):
        self.n = 0
        self.S = np.zeros(3)          # sums of the rotation regressors
        self.sum_dx = 0.0
        self.disp = np.zeros(2)       # base-model displacement, in the window's start frame
        self.th_rel = 0.0             # base-model heading relative to the window start
        self.start = None

    def observe_motion(self, base_inc):
        """Called once per tick with the BASE model's increment (before correction)."""
        if self.start is None:
            return
        dx, dy, dth = base_inc
        self.S += [dth, dth * abs(dth) / self.dt, dx]
        self.sum_dx += dx
        c, s = np.cos(self.th_rel), np.sin(self.th_rel)
        self.disp += [c * dx - s * dy, s * dx + c * dy]
        self.th_rel += dth
        self.n += 1

    def observe_pose(self, pose, usable: bool):
        """Called once per tick with the MCL pose. `usable`: localisation confident and
        no particles injected this tick. A window ends (and is used) after `window`
        usable ticks; any unusable tick discards it."""
        if not usable:
            self._reset_window()
            return
        if self.start is None:
            self.start = (pose.x, pose.y, pose.th)
            return
        if self.n < self.window:
            return
        x0, y0, th0 = self.start
        d_th = float(wrap_pi(pose.th - th0))
        self._update_rot(d_th)
        if abs(self.th_rel) < 0.15 and self.sum_dx > 150:          # nearly straight: distance
            self._update_v(np.hypot(pose.x - x0, pose.y - y0), np.hypot(*self.disp))
        self._reset_window()
        self.start = (pose.x, pose.y, pose.th)

    def _update_rot(self, z):
        H = self.S.copy()
        if abs(H[0]) < 0.05 and abs(H[2]) < 200:                    # nothing to learn from
            return
        self.P /= self.forget
        S = H @ self.P @ H + self.meas_sd_rot ** 2
        K = self.P @ H / S
        # z is a WRAPPED heading change (in [-pi, pi)) but a 3 s window can turn more
        # than half a revolution: compare on the circle, i.e. take the 2*pi branch of
        # the measurement nearest the prediction
        r = float(wrap_pi(z - H @ self.beta))
        self.residuals.append((float(r), float(abs(H[0]))))
        self.beta = self.beta + K * r
        self.P = self.P - np.outer(K, H @ self.P)
        for i, (lo, hi) in enumerate(self.bounds_rot):
            self.beta[i] = np.clip(self.beta[i], lo, hi)
        self.updates_rot += 1

    def _update_v(self, z, h):
        self.Pv /= self.forget
        S = h * self.Pv * h + self.meas_sd_dist ** 2
        K = self.Pv * h / S
        self.kv = float(np.clip(self.kv + K * (z - h * self.kv), *self.bounds_v))
        self.Pv = self.Pv - K * h * self.Pv
        self.updates_v += 1

    def rotation_error_fraction(self, last=20) -> float | None:
        """RMS rotation residual per radian turned over recent windows: how wrong the
        corrected model still is (used to shrink MCL's extra motion noise)."""
        R = self.residuals[-last:]
        if len(R) < 5:
            return None
        res = np.array([r for r, _ in R])
        turn = np.array([t for _, t in R])
        return float(np.sqrt(np.mean(res ** 2)) / max(np.mean(turn), 1e-3))


@dataclass
class SelfCalibratedOdometry:
    """A motion model = base model + the calibrator's current correction."""

    base: object
    calibrator: OnlineCalibrator
    name: str = "Self-calibrated odometry"

    def increment(self, eL, eR, dt):
        return self.calibrator.correct(self.base.increment(eL, eR, dt))
