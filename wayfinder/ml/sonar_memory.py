"""Short-term sonar memory: a cheap local map built from recent echoes.

The P3-DX front ring has 8 sonars at 0, +/-10, +/-30, +/-50 and +/-90 degrees with
~12.5 degree half-beams. Between the 50 and 90 degree beams (about 62-78 degrees) each
side is blind, and nothing behind the robot is seen at all. Step 1 showed every crash
of the learned policy was the robot's flank clipping an obstacle at 50-80 degrees.

`SonarMemory` stores the echo points of the last N control ticks in the odometry frame.
(Over ~2 s odometry drift is a few millimetres.) It reports the closest remembered
obstacle in 12 x 30-degree sectors all round the robot, measured from the body surface,
so an obstacle seen by the 50 degree sonar a moment ago is still "there" when it
slides into the blind gap.
"""
from __future__ import annotations

from collections import deque

import numpy as np

from ..robot import Pose
from ..sensors import SONAR_ANGLES_DEG

N_SECTORS = 12
_SONAR_RAD = np.deg2rad(SONAR_ANGLES_DEG)


class SonarMemory:
    def __init__(self, horizon_steps: int = 20, max_echo: float = 2500.0, clip: float = 1000.0,
                 body_radius: float = 260.0, mount_radius: float = 200.0):
        self.horizon = horizon_steps
        self.max_echo = max_echo
        self.clip = clip
        self.body_radius = body_radius
        self.mount_radius = mount_radius
        self.reset()

    def reset(self):
        self._buf = deque(maxlen=self.horizon)

    def update(self, odom: Pose, sonar_mm: np.ndarray):
        hit = sonar_mm < self.max_echo
        if not hit.any():
            self._buf.append(np.zeros((0, 2)))
            return
        a = odom.th + _SONAR_RAD[hit]
        r = sonar_mm[hit] + self.mount_radius
        self._buf.append(np.column_stack([odom.x + r * np.cos(a), odom.y + r * np.sin(a)]))

    def points(self):
        return np.vstack(self._buf) if self._buf else np.zeros((0, 2))

    def sectors(self, odom: Pose) -> np.ndarray:
        """Clearance (mm, body surface to nearest remembered echo) per 30-degree sector,
        sector 0 centred straight ahead, counting anticlockwise."""
        out = np.full(N_SECTORS, self.clip)
        P = self.points()
        if len(P) == 0:
            return out
        dx, dy = P[:, 0] - odom.x, P[:, 1] - odom.y
        dist = np.hypot(dx, dy) - self.body_radius
        bearing = (np.arctan2(dy, dx) - odom.th + np.pi / N_SECTORS) % (2 * np.pi)
        idx = (bearing // (2 * np.pi / N_SECTORS)).astype(int) % N_SECTORS
        np.minimum.at(out, idx, np.clip(dist, 0, self.clip))
        return out

    def features(self, odom: Pose) -> np.ndarray:
        """Sectors scaled to [-1, 1] for a neural network."""
        return self.sectors(odom) / self.clip * 2 - 1
