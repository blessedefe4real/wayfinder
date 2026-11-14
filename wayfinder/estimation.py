"""Pose estimation for step 3: odometry motion models and Monte Carlo Localisation.

A motion model turns one control tick of wheel-encoder readings (eL, eR in mm/s) into
a body-frame pose increment (dx, dy, dtheta): forward, sideways, rotation.

* `RawOdometry`       what ARIA does: nominal wheel geometry, trust the encoders.
* `LinearOdometry`    classical calibration: [v, w] = A @ [eL, eR], A fitted by least
                      squares from calibration drives (UMBmark-style, but from any data).
* `LearnedOdometry`   linear calibration + a neural network that learns the residual
                      (what a linear model cannot express, e.g. turn-rate dependent scrub).

`OdometryEstimator` integrates one model on its own. `MCL` is a particle filter that
uses a motion model to predict and the sonar ring against a known map to correct.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .robot import Pose, integrate, wrap_pi
from .sensors import SONAR_ANGLES_DEG, SonarRing
from .world import World

AXLE = 330.0


# ------------------------------------------------------------ pose algebra
def body_increment(p0: Pose, p1: Pose):
    """Increment from p0 to p1 expressed in p0's body frame."""
    dx, dy = p1.x - p0.x, p1.y - p0.y
    c, s = np.cos(p0.th), np.sin(p0.th)
    return np.array([c * dx + s * dy, -s * dx + c * dy, float(wrap_pi(p1.th - p0.th))])


def compose(x, y, th, inc):
    """Apply body-frame increment(s) (expressed in the starting pose's frame, as
    `body_increment` returns them) to pose(s). Works on scalars or particle arrays."""
    dx, dy, dth = inc[..., 0], inc[..., 1], inc[..., 2]
    c, s = np.cos(th), np.sin(th)
    return x + c * dx - s * dy, y + s * dx + c * dy, wrap_pi(th + dth)


# ----------------------------------------------------------- motion models
class RawOdometry:
    name = "Raw odometry"

    def increment(self, eL, eR, dt):
        return body_increment(Pose(), integrate(Pose(), eL, eR, dt, AXLE))


@dataclass
class LinearOdometry:
    A: np.ndarray            # (2, 2): [v, w] = A @ [eL, eR]
    name: str = "Linear calibration"

    def increment(self, eL, eR, dt):
        v, w = self.A @ np.array([eL, eR])
        vL, vR = v - w * AXLE / 2, v + w * AXLE / 2
        return body_increment(Pose(), integrate(Pose(), vL, vR, dt, AXLE))


@dataclass
class LearnedOdometry:
    linear: LinearOdometry
    residual: object          # MLPRegressor: [eL, eR] -> increment residual
    name: str = "Learned (linear + NN residual)"

    def increment(self, eL, eR, dt):
        return self.linear.increment(eL, eR, dt) + self.residual.predict([[eL, eR]])[0]


class OdometryEstimator:
    """Dead reckoning with one motion model."""

    def __init__(self, model):
        self.model = model
        self.name = model.name

    def reset(self, pose: Pose):
        self.pose = Pose(pose.x, pose.y, pose.th)

    def predict(self, eL, eR, dt):
        x, y, th = compose(self.pose.x, self.pose.y, self.pose.th, self.model.increment(eL, eR, dt))
        self.pose = Pose(float(x), float(y), float(th))

    def correct(self, sonar_mm):
        pass


# ------------------------------------------------------------ sonar model
def expected_sonar(world: World, P, sonar: SonarRing | None = None):
    """Noise-free sonar ranges the map predicts for pose(s) P (n, 3) -> (n, 8)."""
    s = sonar or SonarRing()
    P = np.atleast_2d(P)
    beam = P[:, 2:3] + np.deg2rad(SONAR_ANGLES_DEG)[None, :]                 # (n, 8)
    sx = P[:, 0:1] + s.mount_radius * np.cos(beam)
    sy = P[:, 1:2] + s.mount_radius * np.sin(beam)
    k = s.rays_per_beam
    ang = (beam[..., None] + s._offsets[None, None, :]).ravel()
    r = world.raycast(np.repeat(sx.ravel(), k), np.repeat(sy.ravel(), k), ang, s.max_range)
    return np.clip(r.reshape(len(P), 8, k).min(axis=2), s.min_range, s.max_range)


# ------------------------------------------------------------ particle filter
class MCL:
    """Monte Carlo Localisation (Thrun, Burgard & Fox, *Probabilistic Robotics*).

    Predict: every particle applies the motion model's increment plus Gaussian noise
    whose size was measured on calibration data (`noise_std`, per tick, body frame).
    Correct: each particle's expected sonar ranges are ray-cast in the known map and
    compared with the real readings through a Gaussian + uniform-outlier model.
    Resample (systematic) when the effective sample size falls below half.
    """

    def __init__(self, model, world: World, noise_std, n_particles=300, update_every=5,
                 range_sigma=(40.0, 0.03), outlier=0.1, temper=0.5, seed=0, name=None):
        self.model = model
        self.world = world
        self.noise_std = np.asarray(noise_std, float)
        self.n = n_particles
        self.update_every = update_every
        self.sig0, self.sig_frac = range_sigma
        self.outlier = outlier
        self.temper = temper
        self.rng = np.random.default_rng(seed)
        self.sonar = SonarRing()
        self.name = name or f"MCL + {model.name.split(' (')[0].lower()}"

    def reset(self, pose: Pose, spread=(20.0, 20.0, np.deg2rad(1.0))):
        n = self.n
        self.P = np.column_stack([pose.x + self.rng.normal(0, spread[0], n),
                                  pose.y + self.rng.normal(0, spread[1], n),
                                  pose.th + self.rng.normal(0, spread[2], n)])
        self.w = np.full(n, 1.0 / n)
        self.ticks = 0
        self.ess_history = []

    def predict(self, eL, eR, dt):
        inc = self.model.increment(eL, eR, dt)
        noise = self.rng.normal(0, 1, (self.n, 3)) * self.noise_std
        x, y, th = compose(self.P[:, 0], self.P[:, 1], self.P[:, 2], inc[None, :] + noise)
        self.P = np.column_stack([x, y, th])
        self.ticks += 1

    def expected_ranges(self, P):
        return expected_sonar(self.world, P, self.sonar)

    def correct(self, sonar_mm):
        if self.ticks % self.update_every:
            return
        zhat = self.expected_ranges(self.P)
        sig = self.sig0 + self.sig_frac * zhat
        g = np.exp(-0.5 * ((sonar_mm[None, :] - zhat) / sig) ** 2) / (np.sqrt(2 * np.pi) * sig)
        lik = (1 - self.outlier) * g + self.outlier / self.sonar.max_range
        logw = np.log(self.w + 1e-300) + self.temper * np.log(lik).sum(axis=1)
        logw -= logw.max()
        w = np.exp(logw)
        self.w = w / w.sum()
        ess = 1.0 / np.sum(self.w ** 2)
        self.ess_history.append(float(ess))
        if ess < self.n / 2:
            self._resample()

    def _resample(self):
        u = (self.rng.random() + np.arange(self.n)) / self.n
        idx = np.minimum(np.searchsorted(np.cumsum(self.w), u), self.n - 1)
        self.P = self.P[idx]
        self.w = np.full(self.n, 1.0 / self.n)

    @property
    def pose(self) -> Pose:
        x, y = np.average(self.P[:, 0], weights=self.w), np.average(self.P[:, 1], weights=self.w)
        th = np.arctan2(np.average(np.sin(self.P[:, 2]), weights=self.w),
                        np.average(np.cos(self.P[:, 2]), weights=self.w))
        return Pose(float(x), float(y), float(th))
