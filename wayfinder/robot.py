"""Pioneer P3-DX differential-drive model with noisy wheel encoders (odometry)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def wrap_pi(a):
    """Wrap an angle (rad) to [-pi, pi)."""
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


@dataclass
class P3DXParams:
    axle_track: float = 330.0      # mm, distance between the drive wheels
    radius: float = 260.0          # mm, body swing radius used for collisions
    max_wheel_speed: float = 1200.0  # mm/s
    # actuation: true wheel speed = command * (1 + N(0, slip_std))
    slip_std: float = 0.01
    # encoders: systematic scale error per wheel (unequal wheel diameters) + noise
    enc_scale_left: float = 1.0015
    enc_scale_right: float = 0.9990
    enc_noise_std: float = 0.01
    # floor contact (step 3): when the robot turns, castor scrub and tyre deformation
    # make the body rotate less than the wheels imply. The body's turn rate is
    #   w_body = w_wheels * (1 - scrub_coeff * |w_wheels|)   (w in rad/s)
    # so the error grows with turn rate and is not a constant scale factor.
    # 0 (default) keeps steps 1-2 unchanged; `realistic_floor()` turns it on.
    scrub_coeff: float = 0.0


def realistic_floor(**overrides) -> "P3DXParams":
    """P3-DX on a carpet-like floor: ~1.2% under-rotation at the report's 0.6 rad/s
    turn rate and ~3.6% at 1.8 rad/s. All other parameters as default."""
    return P3DXParams(**{"scrub_coeff": 0.02, **overrides})


@dataclass
class Pose:
    x: float = 0.0
    y: float = 0.0
    th: float = 0.0  # rad

    def as_array(self):
        return np.array([self.x, self.y, self.th])


def integrate(pose: Pose, vL: float, vR: float, dt: float, axle: float) -> Pose:
    """Exact unicycle integration of differential-drive wheel speeds (mm/s)."""
    v = 0.5 * (vL + vR)
    w = (vR - vL) / axle
    if abs(w) < 1e-9:
        x = pose.x + v * dt * np.cos(pose.th)
        y = pose.y + v * dt * np.sin(pose.th)
    else:
        R = v / w
        x = pose.x + R * (np.sin(pose.th + w * dt) - np.sin(pose.th))
        y = pose.y - R * (np.cos(pose.th + w * dt) - np.cos(pose.th))
    return Pose(x, y, float(wrap_pi(pose.th + w * dt)))


@dataclass
class P3DX:
    """Holds the true pose (simulator ground truth) and the odometry estimate (what
    the robot believes, as reported by ARIA's `getX/getY/getTh`)."""

    params: P3DXParams = field(default_factory=P3DXParams)
    pose: Pose = field(default_factory=Pose)
    odom: Pose = field(default_factory=Pose)
    rng: np.random.Generator = field(default_factory=np.random.default_rng)

    def reset(self, x=0.0, y=0.0, th=0.0):
        self.pose = Pose(x, y, th)
        self.odom = Pose(x, y, th)

    def step(self, vL_cmd: float, vR_cmd: float, dt: float):
        p = self.params
        vmax = p.max_wheel_speed
        vL_cmd, vR_cmd = np.clip(vL_cmd, -vmax, vmax), np.clip(vR_cmd, -vmax, vmax)
        vL = vL_cmd * (1 + self.rng.normal(0, p.slip_std))
        vR = vR_cmd * (1 + self.rng.normal(0, p.slip_std))
        bL, bR = vL, vR
        if p.scrub_coeff:
            v, w = 0.5 * (vL + vR), (vR - vL) / p.axle_track
            w_body = w * (1 - p.scrub_coeff * abs(w))
            bL, bR = v - w_body * p.axle_track / 2, v + w_body * p.axle_track / 2
        self.pose = integrate(self.pose, bL, bR, dt, p.axle_track)
        # encoders measure wheel rotation (not body motion), with scale error and noise
        eL = vL * p.enc_scale_left * (1 + self.rng.normal(0, p.enc_noise_std))
        eR = vR * p.enc_scale_right * (1 + self.rng.normal(0, p.enc_noise_std))
        self.last_encoder = (eL, eR)      # mm/s, what ARIA reports for each wheel
        self.odom = integrate(self.odom, eL, eR, dt, p.axle_track)
        return vL, vR
