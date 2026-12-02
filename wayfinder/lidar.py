"""Step 10: what would a cheap 2-D lidar buy?

Step 8 found sonar SLAM limited by its sensor: 8 wide cones carry little information per
scan. This module adds a simulated 360-degree 2-D lidar (RPLIDAR-A1 class: 1 degree
resolution, 0.15-6 m, ~1% range noise) and a lidar variant of the step-8 SLAM, so the
same drives can be mapped with each sensor.

Lidar beams are narrow, so the inverse sensor model is the textbook one: the cells
along each ray before the hit are free, the hit cell is occupied - no cone ambiguity.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .robot import Pose
from .slam import GridSLAM
from .world import World


@dataclass
class Lidar2D:
    n_rays: int = 360
    min_range: float = 150.0
    max_range: float = 6000.0
    noise_frac: float = 0.01

    @property
    def angles(self):
        return np.linspace(-np.pi, np.pi, self.n_rays, endpoint=False)

    def read(self, pose: Pose, world: World, rng, extra_circles=None):
        r = world.raycast(pose.x, pose.y, pose.th + self.angles, self.max_range, extra_circles)
        hit = r < self.max_range
        r = np.where(hit, r * (1 + rng.normal(0, self.noise_frac, len(r))), r)
        return np.clip(r, self.min_range, self.max_range)


def lidar_scans_for_log(log, world: World, seed=0, lidar: Lidar2D | None = None):
    """Scans a lidar would have taken at the same moments the logged sonar readings
    were taken (pose before each tick's motion)."""
    lidar = lidar or Lidar2D()
    rng = np.random.default_rng(seed)
    poses = np.vstack([[0.0, 0.0, 0.0], np.asarray(log["true"])[:-1]])
    return np.array([lidar.read(Pose(*p), world, rng) for p in poses])


class LidarSLAM(GridSLAM):
    """GridSLAM with a lidar: same particles / per-particle grids / resampling; the scan
    model and the map update use narrow lidar rays (weighting on a subsample)."""

    def __init__(self, model, noise_std, lidar: Lidar2D | None = None, weight_rays=60, map_rays=180,
                 range_sigma=(40.0, 0.02), outlier=0.1, temper=0.02, l_free=-0.4, l_occ=1.2, **kw):
        super().__init__(model, noise_std, range_sigma=range_sigma, outlier=outlier, temper=temper, **kw)
        self.lidar = lidar or Lidar2D()
        self.w_idx = np.linspace(0, self.lidar.n_rays, weight_rays, endpoint=False).astype(int)
        self.m_idx = np.linspace(0, self.lidar.n_rays, map_rays, endpoint=False).astype(int)
        self.l_free, self.l_occ = l_free, l_occ
        self.skip_circle = None      # step 13: (x, y, r) whose hits are not mapped (the tracked person)

    def correct(self, scan):
        if self.ticks % self.update_every:
            return
        if self.weighting and self.updates >= self.warmup:
            self._weight_lidar(scan)
        self._integrate_all(scan)
        self.updates += 1
        self._map_cache = None

    # ---------------------------------------------------------------- mapping
    def _cells(self, X, Y, pidx):
        """Unique flat (particle, i, j) indices of points, via a boolean mask (fast)."""
        g = self.grid
        i = np.floor((X - g.x0) / g.res).astype(int)
        j = np.floor((Y - g.y0) / g.res).astype(int)
        ok = (i >= 0) & (i < g.nx) & (j >= 0) & (j < g.ny)
        mask = np.zeros(self.L.size, bool)
        mask[(pidx[ok] * g.nx + i[ok]) * g.ny + j[ok]] = True
        return mask

    def _integrate_all(self, scan):
        g = self.grid
        ang = self.P[:, 2:3] + self.lidar.angles[self.m_idx][None, :]                # (n, R)
        r = scan[self.m_idx]
        free_to = np.minimum(r, self.lidar.max_range) - g.res
        d = np.arange(0.0, self.lidar.max_range, g.res / 2)
        m = np.broadcast_to(d[None, :] < free_to[:, None], (self.n, len(r), len(d)))
        X = self.P[:, 0:1, None] + d * np.cos(ang)[..., None]
        Y = self.P[:, 1:2, None] + d * np.sin(ang)[..., None]
        pidx = np.broadcast_to(np.arange(self.n)[:, None, None], X.shape)
        flat = self.L.reshape(-1)
        flat[self._cells(X[m], Y[m], pidx[m])] += self.l_free
        if self.map_occupied:
            hit = r < self.lidar.max_range
            a = ang[:, hit]
            hx = self.P[:, 0:1] + r[hit] * np.cos(a)
            hy = self.P[:, 1:2] + r[hit] * np.sin(a)
            hp = np.broadcast_to(np.arange(self.n)[:, None], hx.shape)
            keep = np.ones(hx.shape, bool)
            if self.skip_circle is not None:
                cx, cy, cr = self.skip_circle
                keep = np.hypot(hx - cx, hy - cy) > cr
            flat[self._cells(hx[keep], hy[keep], hp[keep])] += self.l_occ
        np.clip(self.L, -5, 5, out=self.L)

    # -------------------------------------------------------------- weighting
    def _expected_lidar(self):
        g = self.grid
        ang = self.P[:, 2:3] + self.lidar.angles[self.w_idx][None, :]               # (n, R)
        d = np.arange(g.res / 2, self.lidar.max_range, g.res / 2)
        X = self.P[:, 0:1, None] + d * np.cos(ang)[..., None]                      # (n, R, D)
        Y = self.P[:, 1:2, None] + d * np.sin(ang)[..., None]
        i = np.floor((X - g.x0) / g.res).astype(int)
        j = np.floor((Y - g.y0) / g.res).astype(int)
        ok = (i >= 0) & (i < g.nx) & (j >= 0) & (j < g.ny)
        pidx = np.broadcast_to(np.arange(self.n)[:, None, None], i.shape)
        hit = np.zeros(i.shape, bool)
        hit[ok] = self.L[pidx[ok], i[ok], j[ok]] > 1.0
        return np.where(hit.any(-1), d[np.argmax(hit, axis=-1)], self.lidar.max_range)

    def _weight_lidar(self, scan):
        z = scan[self.w_idx][None, :]
        zhat = self._expected_lidar()
        sig = self.sig0 + self.sig_frac * zhat
        g = np.exp(-0.5 * ((z - zhat) / sig) ** 2) / (np.sqrt(2 * np.pi) * sig)
        lik = (1 - self.outlier) * g + self.outlier / self.lidar.max_range
        info = (z < self.lidar.max_range) & (zhat < self.lidar.max_range)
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
