"""2D world geometry: wall segments, round obstacles, ray casting and collision checks.

Units throughout the package follow ARIA / MobileSim: millimetres, seconds, radians.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def _cross(ax, ay, bx, by):
    return ax * by - ay * bx


@dataclass
class World:
    """A static map of line-segment walls and circular obstacles."""

    segments: np.ndarray = field(default_factory=lambda: np.zeros((0, 4)))  # (M, 4): x1 y1 x2 y2
    circles: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))   # (K, 3): x y r

    def __post_init__(self):
        self.segments = np.asarray(self.segments, dtype=float).reshape(-1, 4)
        self.circles = np.asarray(self.circles, dtype=float).reshape(-1, 3)

    # ------------------------------------------------------------------ rays
    def raycast(self, ox, oy, angles, max_range, extra_circles=None):
        """Distance from (ox, oy) (scalars or one per ray) along each world-frame angle to the nearest surface.

        Returns `max_range` where nothing is hit. `extra_circles` adds moving objects
        (e.g. the tracked target) for this one query.
        """
        angles = np.atleast_1d(np.asarray(angles, dtype=float))
        dx, dy = np.cos(angles)[:, None], np.sin(angles)[:, None]  # (A, 1)
        # origins may be one point or one point per ray
        ox = np.broadcast_to(np.asarray(ox, float), angles.shape)[:, None]
        oy = np.broadcast_to(np.asarray(oy, float), angles.shape)[:, None]
        best = np.full(angles.shape, float(max_range))

        if len(self.segments):
            x1, y1, x2, y2 = (self.segments[:, i][None, :] for i in range(4))
            sx, sy = x2 - x1, y2 - y1
            px, py = x1 - ox, y1 - oy
            denom = _cross(dx, dy, sx, sy)
            with np.errstate(divide="ignore", invalid="ignore"):
                t = _cross(px, py, sx, sy) / denom
                u = _cross(px, py, dx, dy) / denom
            hit = (np.abs(denom) > 1e-12) & (t > 0) & (u >= 0) & (u <= 1)
            t = np.where(hit, t, np.inf)
            best = np.minimum(best, t.min(axis=1))

        circles = self.circles
        if extra_circles is not None and len(extra_circles):
            circles = np.vstack([circles, np.asarray(extra_circles, float).reshape(-1, 3)])
        if len(circles):
            cx, cy, r = circles[:, 0][None, :], circles[:, 1][None, :], circles[:, 2][None, :]
            ocx, ocy = ox - cx, oy - cy
            b = ocx * dx + ocy * dy
            c = ocx**2 + ocy**2 - r**2
            disc = b**2 - c
            sq = np.sqrt(np.maximum(disc, 0.0))
            t_near, t_far = -b - sq, -b + sq
            t = np.where(t_near > 0, t_near, t_far)
            t = np.where((disc >= 0) & (t > 0), t, np.inf)
            best = np.minimum(best, t.min(axis=1))

        return np.minimum(best, max_range)

    # ------------------------------------------------------------- collision
    def clearance(self, x, y, extra_circles=None):
        """Distance from point (x, y) to the nearest obstacle surface."""
        d = np.inf
        if len(self.segments):
            x1, y1, x2, y2 = self.segments.T
            sx, sy = x2 - x1, y2 - y1
            L2 = np.maximum(sx**2 + sy**2, 1e-12)
            u = np.clip(((x - x1) * sx + (y - y1) * sy) / L2, 0, 1)
            d = min(d, np.hypot(x1 + u * sx - x, y1 + u * sy - y).min())
        circles = self.circles
        if extra_circles is not None and len(extra_circles):
            circles = np.vstack([circles, np.asarray(extra_circles, float).reshape(-1, 3)])
        if len(circles):
            d = min(d, (np.hypot(circles[:, 0] - x, circles[:, 1] - y) - circles[:, 2]).min())
        return d

    def collides(self, x, y, radius, extra_circles=None):
        return self.clearance(x, y, extra_circles) < radius


def box_walls(xmin, ymin, xmax, ymax):
    return np.array([
        [xmin, ymin, xmax, ymin],
        [xmax, ymin, xmax, ymax],
        [xmax, ymax, xmin, ymax],
        [xmin, ymax, xmin, ymin],
    ], dtype=float)


# --------------------------------------------------------------------- maps
#: Waypoint nodes n1..n6 read from Figure 4 of the report (odometry frame, mm).
REPORT_NODES = np.array([
    [2226.0, 0.0],
    [2226.0, -2631.0],
    [3836.0, -2631.0],
    [3836.0, -3740.0],
    [-1915.0, -3740.0],
    [-3358.0, 123.0],
])


def report_map() -> World:
    """An arena laid out around the report's node route, with furniture-like obstacles
    placed off the route (the report's runs had no obstacles on the path)."""
    walls = box_walls(-4800, -5200, 5200, 1600)
    # interior wall separating the start corridor from the lower room
    walls = np.vstack([walls, [[-800, -1600, 1300, -1600]]])
    circles = np.array([
        [1000, 1100, 250],
        [3400, -1000, 300],
        [4600, -4600, 250],
        [800, -4950, 220],
        [-3900, -2200, 350],
        [-4100, -4500, 250],
    ])
    return World(walls, circles)
