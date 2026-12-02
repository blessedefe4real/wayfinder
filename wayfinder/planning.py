"""Step 13: a global path planner over the robot's own occupancy grid.

The learned pilot (steps 1-2) steers locally and cannot tell that a gap between two
obstacles is narrower than the robot: in the stress tests it tried the same 515 mm
gap for minutes. A* on the grid, inflated by the body radius, finds the way round.
Step 12 tried this and dropped it, because going round meant turning the camera away
from the person; with the person tracked in the lidar (step 13) that no longer loses
them.
"""
from __future__ import annotations

import heapq

import numpy as np
from scipy.ndimage import distance_transform_edt

_MOVES = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
          (1, 1, 1.4142), (1, -1, 1.4142), (-1, 1, 1.4142), (-1, -1, 1.4142)]


def inflate(occupied: np.ndarray, res: float, radius_mm: float) -> np.ndarray:
    """Cells whose centre is within radius_mm of an occupied cell."""
    if not occupied.any():
        return np.zeros_like(occupied)
    return distance_transform_edt(~occupied) * res < radius_mm


def astar(blocked: np.ndarray, start, goal):
    """8-connected A* on a boolean grid; a list of (i, j) cells, or None."""
    nx, ny = blocked.shape
    si, sj = start
    gi, gj = goal
    g = np.full(blocked.shape, np.inf)
    parent = -np.ones(blocked.shape + (2,), int)
    g[si, sj] = 0.0
    heap = [(np.hypot(gi - si, gj - sj), 0.0, si, sj)]
    while heap:
        _, gc, i, j = heapq.heappop(heap)
        if (i, j) == (gi, gj):
            path = [(i, j)]
            while (i, j) != (si, sj):
                i, j = parent[i, j]
                path.append((int(i), int(j)))
            return path[::-1]
        if gc > g[i, j]:
            continue
        for di, dj, c in _MOVES:
            a, b = i + di, j + dj
            if 0 <= a < nx and 0 <= b < ny and not blocked[a, b]:
                ng = gc + c
                if ng < g[a, b]:
                    g[a, b] = ng
                    parent[a, b] = (i, j)
                    heapq.heappush(heap, (ng + np.hypot(gi - a, gj - b), ng, a, b))
    return None


def plan_path(grid, start_xy, goal_xy, radius_mm=300.0, snap_mm=1000.0):
    """World-frame path [(x, y), ...] from start to goal on `grid` (a slam.GridMap),
    keeping radius_mm clear of obstacles; unknown space counts as free. The start may
    lie inside the inflation (the robot is beside something); a goal inside it moves
    to the nearest free cell within snap_mm. None if there is no path."""
    blocked = inflate(grid.occupied, grid.res, radius_mm)

    def cell(p):
        return (int(np.clip((p[0] - grid.x0) // grid.res, 0, grid.nx - 1)),
                int(np.clip((p[1] - grid.y0) // grid.res, 0, grid.ny - 1)))

    s, gl = cell(start_xy), cell(goal_xy)
    ii, jj = np.meshgrid(np.arange(grid.nx), np.arange(grid.ny), indexing="ij")
    near_start = np.hypot(ii - s[0], jj - s[1]) * grid.res < radius_mm + grid.res
    blocked = blocked & ~(near_start & ~grid.occupied)
    if blocked[gl]:
        free = ~blocked & (np.hypot(ii - gl[0], jj - gl[1]) * grid.res <= snap_mm)
        if not free.any():
            return None
        k = np.argmin(np.where(free, np.hypot(ii - gl[0], jj - gl[1]), np.inf))
        gl = tuple(int(v) for v in np.unravel_index(k, blocked.shape))
    path = astar(blocked, s, gl)
    if path is None:
        return None
    return [(grid.x0 + (i + 0.5) * grid.res, grid.y0 + (j + 0.5) * grid.res) for i, j in path]


def path_length(path, start_xy):
    p = np.vstack([start_xy, np.asarray(path)])
    return float(np.hypot(*np.diff(p, axis=0).T).sum())


def lookahead(path, pose_xy, dist_mm=700.0):
    """The first path point at least dist_mm from the robot (or the path's end)."""
    for p in path:
        if np.hypot(p[0] - pose_xy[0], p[1] - pose_xy[1]) >= dist_mm:
            return p
    return path[-1]
