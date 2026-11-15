"""Step 8: SLAM - the robot builds its own map while it drives.

`GridMap` is an occupancy grid with the same interface as the hand-made `World`
(`raycast`, `clearance`), so MCL's sonar model, the person-vs-furniture test and the
search planner work on a map the robot built itself.

`GridSLAM` is a Rao-Blackwellised particle filter (the FastSLAM / GMapping family,
Montemerlo et al. 2002; Grisetti et al. 2007). Each particle is one hypothesis of the
robot's path AND its own occupancy grid built along that path:
  predict  - move every particle with the motion model plus noise
  weight   - how well does this particle's OWN map predict the new sonar scan?
  resample - keep particles whose path made a consistent map (their grids are copied)
  map      - add the scan to each particle's grid at that particle's pose
A wrong path smears the map and predicts later scans badly, so it dies out. With
8 wide sonar beams (lidar SLAM sees hundreds of rays) the map is coarse and the
evidence per scan is weak, which is why the evaluation compares it honestly with dead
reckoning and with localisation on the true map.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt

from .estimation import compose
from .mapping import EvidenceGrid
from .robot import Pose, wrap_pi
from .sensors import SONAR_ANGLES_DEG, SonarRing
from .world import World


class GridMap:
    """Occupancy grid (log-odds) with the `World` interface."""

    def __init__(self, L, x0, y0, res, occ=1.0):
        self.L, self.x0, self.y0, self.res, self.occ = L, x0, y0, res, occ
        self.nx, self.ny = L.shape
        self.occupied = L > occ
        self._edt = None
        self.segments = np.zeros((0, 4))       # no vector geometry: callers must not rely on it
        self.circles = np.zeros((0, 3))

    def _cells(self, x, y):
        i = np.floor((np.asarray(x) - self.x0) / self.res).astype(int)
        j = np.floor((np.asarray(y) - self.y0) / self.res).astype(int)
        return i, j

    def is_occupied(self, x, y):
        i, j = self._cells(x, y)
        ok = (i >= 0) & (i < self.nx) & (j >= 0) & (j < self.ny)
        out = np.zeros(np.shape(i), bool)
        out[ok] = self.occupied[i[ok], j[ok]]
        return out

    def raycast(self, ox, oy, angles, max_range, extra_circles=None):
        """Ray-march (half-cell steps) to the first occupied cell; max_range if none."""
        angles = np.atleast_1d(np.asarray(angles, float))
        ox = np.broadcast_to(np.asarray(ox, float), angles.shape)
        oy = np.broadcast_to(np.asarray(oy, float), angles.shape)
        d = np.arange(self.res / 2, max_range, self.res / 2)
        X = ox[:, None] + d[None, :] * np.cos(angles)[:, None]
        Y = oy[:, None] + d[None, :] * np.sin(angles)[:, None]
        hit = self.is_occupied(X, Y)
        first = np.where(hit.any(1), d[np.argmax(hit, axis=1)], max_range)
        if extra_circles is not None and len(extra_circles):
            first = np.minimum(first, World(circles=extra_circles).raycast(ox, oy, angles, max_range))
        return first

    def clearance(self, x, y, extra_circles=None):
        """Distance (mm) from (x, y) to the nearest occupied cell's edge."""
        if self._edt is None:
            self._edt = distance_transform_edt(~self.occupied) * self.res
        i, j = self._cells(x, y)
        if not (0 <= i < self.nx and 0 <= j < self.ny):
            return 0.0
        return float(max(self._edt[i, j] - self.res / 2, 0.0))

    def collides(self, x, y, radius, extra_circles=None):
        return self.clearance(x, y) < radius


class GridSLAM:
    def __init__(self, model, noise_std, n_particles=30, extent=(-7000.0, -7000.0, 7000.0, 7000.0),
                 res=100.0, update_every=5, rot_noise=0.05, trans_noise=0.02, range_sigma=(60.0, 0.05),
                 outlier=0.2, temper=0.1, warmup=20, seed=0, name="SLAM"):
        self.model, self.noise_std = model, np.asarray(noise_std, float)
        self.n, self.res, self.update_every = n_particles, res, update_every
        self.rot_noise, self.trans_noise = rot_noise, trans_noise
        self.sig0, self.sig_frac = range_sigma
        self.outlier, self.temper, self.warmup = outlier, temper, warmup
        self.rng = np.random.default_rng(seed)
        self.name = name
        x0, y0, x1, y1 = extent
        self.grid = EvidenceGrid(x0, y0, x1, y1, res=res)          # geometry + inverse sensor model
        self.sonar = SonarRing()
        self.injected = 0                                          # interface parity with MCL
        self.map_occupied = True     # False while following a person: they never become 'furniture'
        self.weighting = True        # False (with 1 particle): plain dead reckoning + mapping

    # ----------------------------------------------------------- interface
    def reset(self, pose: Pose):
        self.P = np.tile([pose.x, pose.y, pose.th], (self.n, 1)).astype(float)
        self.w = np.full(self.n, 1.0 / self.n)
        self.L = np.zeros((self.n, self.grid.nx, self.grid.ny), np.float32)
        self.ticks, self.updates = 0, 0
        self._map_cache = None

    def predict(self, eL, eR, dt):
        inc = self.model.increment(eL, eR, dt)
        std = self.noise_std + np.array([self.trans_noise * abs(inc[0]), self.trans_noise * abs(inc[0]),
                                         self.rot_noise * abs(inc[2])])
        x, y, th = compose(self.P[:, 0], self.P[:, 1], self.P[:, 2],
                           inc[None, :] + self.rng.normal(0, 1, (self.n, 3)) * std)
        self.P = np.column_stack([x, y, th])
        self.ticks += 1

    def correct(self, sonar_mm):
        if self.ticks % self.update_every:
            return
        if self.weighting and self.updates >= self.warmup:
            self._weight(sonar_mm)
        for p in range(self.n):                                    # each particle maps on its own path
            self.grid.L = self.L[p]
            self.grid.update(Pose(*self.P[p]), sonar_mm, occupied=self.map_occupied)
        self.updates += 1
        self._map_cache = None

    @property
    def pose(self) -> Pose:
        w = self.w
        th = np.arctan2(np.average(np.sin(self.P[:, 2]), weights=w), np.average(np.cos(self.P[:, 2]), weights=w))
        return Pose(float(np.average(self.P[:, 0], weights=w)), float(np.average(self.P[:, 1], weights=w)), float(th))

    @property
    def best(self) -> int:
        return int(np.argmax(self.w))

    @property
    def map(self) -> GridMap:
        if self._map_cache is None:
            g = self.grid
            self._map_cache = GridMap(self.L[self.best], g.x0, g.y0, g.res)
        return self._map_cache

    # ------------------------------------------------------------ weighting
    def _expected(self, max_range=3000.0):
        """Each particle's sonar prediction in ITS OWN map: (n, 8)."""
        g, s = self.grid, self.sonar
        beam = self.P[:, 2:3] + np.deg2rad(SONAR_ANGLES_DEG)[None, :]
        sx = self.P[:, 0:1] + s.mount_radius * np.cos(beam)
        sy = self.P[:, 1:2] + s.mount_radius * np.sin(beam)
        k = s.rays_per_beam
        ang = beam[..., None] + s._offsets[None, None, :]                       # (n, 8, k)
        d = np.arange(g.res / 2, max_range, g.res / 2)
        X = sx[..., None, None] + d * np.cos(ang)[..., None]                    # (n, 8, k, D)
        Y = sy[..., None, None] + d * np.sin(ang)[..., None]
        i = np.floor((X - g.x0) / g.res).astype(int)
        j = np.floor((Y - g.y0) / g.res).astype(int)
        ok = (i >= 0) & (i < g.nx) & (j >= 0) & (j < g.ny)
        pidx = np.broadcast_to(np.arange(self.n)[:, None, None, None], i.shape)
        hit = np.zeros(i.shape, bool)
        hit[ok] = self.L[pidx[ok], i[ok], j[ok]] > 1.0
        r = np.where(hit.any(-1), d[np.argmax(hit, axis=-1)], max_range)
        return r.min(-1)

    def _weight(self, z, max_range=3000.0):
        zhat = self._expected(max_range)
        zc = np.minimum(z, max_range)[None, :]
        sig = self.sig0 + self.sig_frac * zhat
        g = np.exp(-0.5 * ((zc - zhat) / sig) ** 2) / (np.sqrt(2 * np.pi) * sig)
        lik = (1 - self.outlier) * g + self.outlier / max_range
        # beams where neither the reading nor the particle's map sees anything are
        # uninformative (unexplored space), so they don't count
        info = (zc < max_range) | (zhat < max_range)
        logw = np.log(self.w + 1e-300) + self.temper * (np.log(lik) * info).sum(1)
        logw -= logw.max()
        w = np.exp(logw)
        self.w = w / w.sum()
        if 1.0 / np.sum(self.w ** 2) < self.n / 2:
            u = (self.rng.random() + np.arange(self.n)) / self.n
            idx = np.minimum(np.searchsorted(np.cumsum(self.w), u), self.n - 1)
            self.P = self.P[idx]
            self.L = self.L[idx].copy()
            self.w = np.full(self.n, 1.0 / self.n)


# ---------------------------------------------------------------- evaluation
def true_occupancy(world: World, like: GridMap | EvidenceGrid, within=100.0):
    """Cells whose centre is within `within` mm of a real surface."""
    nx, ny = like.L.shape
    xs = like.x0 + (np.arange(nx) + 0.5) * like.res
    ys = like.y0 + (np.arange(ny) + 0.5) * like.res
    occ = np.zeros((nx, ny), bool)
    for a, x in enumerate(xs):
        for b, y in enumerate(ys):
            occ[a, b] = world.clearance(x, y) < within
    return occ


def map_quality(est_occupied, truth, observed, tol_cells=2):
    """Precision: occupied map cells within tol of a real surface. Recall: real surface
    cells (in the observed region) within tol of an occupied map cell."""
    d_truth = distance_transform_edt(~truth)
    d_est = distance_transform_edt(~est_occupied)
    n_est = est_occupied.sum()
    prec = float((d_truth[est_occupied] <= tol_cells).mean()) if n_est else 0.0
    t = truth & observed
    rec = float((d_est[t] <= tol_cells).mean()) if t.any() else 0.0
    return {"precision": prec, "recall": rec, "occupied_cells": int(n_est)}
