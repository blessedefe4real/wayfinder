"""Step 6: keeping the map up to date while driving.

Step 5's stress test showed the stack depends on its map: MCL localises against it,
and "is that echo the person?" asks it. When furniture moves, both go wrong.

`EvidenceGrid` is a Bayesian occupancy grid (log-odds, 100 mm cells) built from the
sonar ring with the standard inverse sensor model. Along each beam's centre line the
space before the echo is evidence of FREE; the echo's arc (the beam is ~25 degrees wide,
so the echo could have come from anywhere across it) is evidence of OCCUPIED. Evidence
accumulates over many readings from many viewpoints, so wrong arc cells are cleared by
other beams.

`MapMaintainer` compares the grid with the map every couple of seconds:
* a piece of furniture whose footprint the grid has seen to be FREE is removed;
* a cluster of OCCUPIED cells that no map object explains becomes a new obstacle.
Walls are trusted and never changed. Updates are only made while localisation is
confident (otherwise a wrong pose would write the room in the wrong place), and new
obstacles are not added while following the person (they are a moving obstacle,
not furniture).
"""
from __future__ import annotations

import numpy as np

from .robot import Pose
from .sensors import SONAR_ANGLES_DEG, SonarRing
from .world import World


class EvidenceGrid:
    def __init__(self, xmin, ymin, xmax, ymax, res=100.0, l_free=-0.4, l_occ=0.9, l_clip=5.0,
                 max_echo=3000.0):
        self.x0, self.y0, self.res = xmin, ymin, res
        self.nx = int(np.ceil((xmax - xmin) / res))
        self.ny = int(np.ceil((ymax - ymin) / res))
        self.L = np.zeros((self.nx, self.ny))
        self.l_free, self.l_occ, self.l_clip, self.max_echo = l_free, l_occ, l_clip, max_echo
        self.sonar = SonarRing()
        # sample offsets across the beam and along it (fractions), precomputed
        self._arc = np.deg2rad(np.linspace(-self.sonar.half_beam_deg, self.sonar.half_beam_deg, 5))

    def _idx(self, x, y):
        i = ((np.asarray(x) - self.x0) / self.res).astype(int)
        j = ((np.asarray(y) - self.y0) / self.res).astype(int)
        ok = (i >= 0) & (i < self.nx) & (j >= 0) & (j < self.ny)
        return i[ok], j[ok]

    def cell_centres(self, i, j):
        return self.x0 + (i + 0.5) * self.res, self.y0 + (j + 0.5) * self.res

    def update(self, pose: Pose, sonar_mm, occupied=True):
        """occupied=False adds only free-space evidence (used while following the
        person, so a person standing still never becomes 'furniture')."""
        s = self.sonar
        for a_deg, r in zip(SONAR_ANGLES_DEG, sonar_mm):
            a = pose.th + np.deg2rad(a_deg)
            ox, oy = pose.x + s.mount_radius * np.cos(a), pose.y + s.mount_radius * np.sin(a)
            # the echo is the NEAREST thing anywhere in the cone, so the whole cone is
            # free up to it (not just the centre line)
            free_to = min(r, self.max_echo) - 1.5 * self.res
            arc = a + self._arc
            if free_to > 0:
                d = np.arange(0.0, free_to, self.res / 2)
                xs = (ox + d[:, None] * np.cos(arc)[None, :]).ravel()
                ys = (oy + d[:, None] * np.sin(arc)[None, :]).ravel()
                i, j = self._idx(xs, ys)
                cells = np.unique(np.stack([i, j]), axis=1)
                self.L[cells[0], cells[1]] += self.l_free
            if occupied and r < self.max_echo:
                # ...but we don't know where on the arc it came from: spread the
                # evidence thinly, so only cells confirmed from several viewpoints build up
                i, j = self._idx(ox + r * np.cos(arc), oy + r * np.sin(arc))
                cells = np.unique(np.stack([i, j]), axis=1)
                self.L[cells[0], cells[1]] += self.l_occ / max(cells.shape[1], 1)
        np.clip(self.L, -self.l_clip, self.l_clip, out=self.L)


def _components(mask):
    """8-connected components of a boolean 2-D array -> list of (i, j) index arrays."""
    seen = np.zeros_like(mask, bool)
    out = []
    for i0, j0 in zip(*np.nonzero(mask)):
        if seen[i0, j0]:
            continue
        stack, comp = [(i0, j0)], []
        seen[i0, j0] = True
        while stack:
            i, j = stack.pop()
            comp.append((i, j))
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    a, b = i + di, j + dj
                    if 0 <= a < mask.shape[0] and 0 <= b < mask.shape[1] and mask[a, b] and not seen[a, b]:
                        seen[a, b] = True
                        stack.append((a, b))
        out.append(np.array(comp).T)
    return out


class MapMaintainer:
    def __init__(self, world: World, every=20, free_thresh=-2.0, occ_thresh=2.5, explain_mm=300.0,
                 min_new_cells=3):
        self.world = world
        segs = world.segments
        xs, ys = np.r_[segs[:, 0], segs[:, 2]], np.r_[segs[:, 1], segs[:, 3]]
        self.grid = EvidenceGrid(xs.min() - 200, ys.min() - 200, xs.max() + 200, ys.max() + 200)
        self.every, self.free_thresh, self.occ_thresh = every, free_thresh, occ_thresh
        self.explain_mm, self.min_new_cells = explain_mm, min_new_cells
        self.ticks = 0
        self.removed, self.added = [], []

    def update(self, pose: Pose, sonar_mm, confident: bool, allow_add: bool) -> bool:
        """Feed one sonar scan; returns True if the map changed."""
        if not confident:
            return False
        self.grid.update(pose, sonar_mm, occupied=allow_add)
        self.ticks += 1
        if self.ticks % self.every:
            return False
        return self._detect(allow_add, pose)

    def explains(self, pose: Pose, beam_deg: float, r: float, near_mm=200.0, occ=1.5) -> bool:
        """Was this echo (sonar at beam_deg reading r) already seen as occupied space,
        anywhere across the beam's arc? Used to tell furniture from the person."""
        g, s = self.grid, self.grid.sonar
        a = pose.th + np.deg2rad(beam_deg)
        ox, oy = pose.x + s.mount_radius * np.cos(a), pose.y + s.mount_radius * np.sin(a)
        arc = a + g._arc
        px, py = ox + r * np.cos(arc), oy + r * np.sin(arc)
        k = int(np.ceil(near_mm / g.res))
        for x, y in zip(px, py):
            i, j = int((x - g.x0) / g.res), int((y - g.y0) / g.res)
            win = g.L[max(i - k, 0):i + k + 1, max(j - k, 0):j + k + 1]
            if win.size and win.max() > occ:
                return True
        return False

    def _detect(self, allow_add, pose) -> bool:
        g, C = self.grid, self.world.circles
        changed = False
        # 1. furniture the grid now sees as free -> remove
        keep = np.ones(len(C), bool)
        I, J = np.meshgrid(np.arange(g.nx), np.arange(g.ny), indexing="ij")
        cx, cy = g.cell_centres(I, J)
        for k, (x, y, r) in enumerate(C):
            inside = np.hypot(cx - x, cy - y) < r - 30
            Lk = g.L[inside]
            seen = Lk[np.abs(Lk) > 0.5]
            if len(seen) >= 5 and Lk.mean() < self.free_thresh * 0.5 and np.median(seen) < self.free_thresh:
                keep[k] = False
                self.removed.append((float(x), float(y), float(r)))
                changed = True
        C = C[keep]
        world = World(self.world.segments, C)
        # 2. occupied cells nothing in the map explains -> new obstacle
        if allow_add:
            occ = g.L > self.occ_thresh
            if occ.any():
                oi, oj = np.nonzero(occ)
                ox, oy = g.cell_centres(oi, oj)
                unexplained = np.array([world.clearance(x, y) > self.explain_mm for x, y in zip(ox, oy)])
                mask = np.zeros_like(occ)
                mask[oi[unexplained], oj[unexplained]] = True
                for comp in _components(mask):
                    if comp.shape[1] < self.min_new_cells:
                        continue
                    px, py = g.cell_centres(comp[0], comp[1])
                    mx, my = px.mean(), py.mean()
                    dist = np.hypot(mx - pose.x, my - pose.y)
                    if dist < 300:
                        continue
                    # sonar only sees the near face: the object extends BEHIND it, so put
                    # the centre one radius further from the viewpoint than the echoes
                    r = max(200.0, float(np.hypot(px - mx, py - my).max()) + 70.0)
                    ux, uy = (mx - pose.x) / dist, (my - pose.y) / dist
                    cx_, cy_ = mx + (r - 50.0) * ux, my + (r - 50.0) * uy
                    C = np.vstack([C, [[cx_, cy_, r]]])
                    world = World(self.world.segments, C)
                    self.added.append((float(cx_), float(cy_), r))
                    changed = True
        if changed:
            self.world = world
        return changed
