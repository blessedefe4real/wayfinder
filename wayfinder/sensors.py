"""Sensors from the report: the P3-DX front sonar ring (8 sonars, 10-5000 mm) and a
camera that reports the centre (xc, yc) of a coloured blob in the image matrix I."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .robot import Pose, wrap_pi
from .world import World

#: P3-DX front sonar ring, sonar 0 (left) .. sonar 7 (right), degrees from heading.
SONAR_ANGLES_DEG = np.array([90, 50, 30, 10, -10, -30, -50, -90], dtype=float)
LEFT = slice(0, 4)    # u_L: sonars 0-3
RIGHT = slice(4, 8)   # u_R: sonars 4-7
MIDDLE = slice(3, 5)  # u_M: the two front-centre sonars


@dataclass
class SonarRing:
    min_range: float = 10.0
    max_range: float = 5000.0
    mount_radius: float = 200.0    # sonars sit on the body perimeter
    half_beam_deg: float = 12.5    # each transducer sees a cone; we sample it with rays
    rays_per_beam: int = 3
    noise_std_frac: float = 0.01
    dropout_p: float = 0.0          # chance a sonar misses its echo (reads max range)

    def __post_init__(self):
        self._offsets = np.deg2rad(np.linspace(-self.half_beam_deg, self.half_beam_deg,
                                               self.rays_per_beam))

    def read(self, pose: Pose, world: World, rng: np.random.Generator, extra_circles=None):
        """All 8 x rays_per_beam rays in one vectorised ray cast; each sonar returns
        the nearest echo in its cone."""
        beam = pose.th + np.deg2rad(SONAR_ANGLES_DEG)                      # (8,)
        sx = pose.x + self.mount_radius * np.cos(beam)
        sy = pose.y + self.mount_radius * np.sin(beam)
        k = self.rays_per_beam
        ang = (beam[:, None] + self._offsets[None, :]).ravel()            # (8k,)
        r = world.raycast(np.repeat(sx, k), np.repeat(sy, k), ang, self.max_range,
                          extra_circles).reshape(8, k).min(axis=1)
        hit = r < self.max_range
        r = np.where(hit, r * (1 + rng.normal(0, self.noise_std_frac, 8)), r)
        if self.dropout_p:
            r = np.where(rng.random(8) < self.dropout_p, self.max_range, r)
        return np.clip(r, self.min_range, self.max_range)


@dataclass
class BlobCamera:
    """A pinhole camera returning the blob centre column xc in an image of width W_I.

    Detection gets less reliable with range, which models the "sensor and recognition
    limits" the report blames for the weaker tracking phase."""

    width: int = 640
    height: int = 480
    fov_deg: float = 60.0
    max_range: float = 6000.0
    p_detect_near: float = 0.98   # detection probability inside 2 m
    p_detect_far: float = 0.55    # at max_range
    pixel_noise_std: float = 6.0

    def detect(self, pose: Pose, target_xyr, world: World, rng: np.random.Generator):
        """Return (xc, yc) in pixels, or None when the blob is not detected."""
        tx, ty, tr = target_xyr
        dist = np.hypot(tx - pose.x, ty - pose.y)
        bearing = float(wrap_pi(np.arctan2(ty - pose.y, tx - pose.x) - pose.th))
        half = np.deg2rad(self.fov_deg) / 2
        if abs(bearing) > half or dist > self.max_range:
            return None
        # occluded by the static map?
        if world.raycast(pose.x, pose.y, [pose.th + bearing], dist)[0] < dist - tr:
            return None
        frac = np.clip((dist - 2000) / (self.max_range - 2000), 0, 1)
        if rng.random() > self.p_detect_near + frac * (self.p_detect_far - self.p_detect_near):
            return None
        xc = self.width / 2 * (1 - bearing / half) + rng.normal(0, self.pixel_noise_std)
        return float(np.clip(xc, 0, self.width - 1)), self.height / 2
