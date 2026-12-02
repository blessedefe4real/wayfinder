"""Step 13: find and follow the person in the lidar scan.

The camera (step 4) is what tells the person from a look-alike bin, but it only sees
+/-30 degrees, so the robot loses the person whenever it turns away to get round
something. A 360-degree lidar sees them all round. This module:

1. splits each scan into clusters at range jumps and keeps person-sized ones
   (the simulated person is a 150 mm-radius cylinder; a real robot would look for a
   pair of legs instead, which is the classic leg detector);
2. starts a track only on a cluster the camera has confirmed (the camera's bearing
   picks it), so identity comes from the CNN;
3. follows that cluster with a constant-velocity Kalman filter on (x, y), in the
   robot's map frame, through turns and short occlusions.
"""
from __future__ import annotations

import numpy as np

from .robot import wrap_pi

ANGLES = np.linspace(-np.pi, np.pi, 360, endpoint=False)
MAX_R = 5500.0                    # beyond this, clusters are too sparse to judge
JUMP_MM, JUMP_FRAC = 150.0, 0.05  # a range jump this big starts a new cluster
WIDTH_MM = (120.0, 420.0)         # person-sized: a 300 mm body, partly hidden at worst
STILL_MM, STILL_TICKS, NEAR_MM = 150.0, 50, 1500.0   # a track that sits still this long this close is not the person
CENTRE_BACK = 100.0               # a cluster is the near face: the centre lies behind it


def clusters(scan, max_r=MAX_R):
    """Person-sized clusters in a 360-ray scan: list of (bearing_rel, range_to_centre, width)."""
    r = np.asarray(scan, float)
    ok = r < max_r
    n = len(r)
    brk = np.ones(n, bool)
    brk[1:] = np.abs(np.diff(r)) > np.maximum(JUMP_MM, JUMP_FRAC * r[1:])
    brk[0] = abs(r[0] - r[-1]) > max(JUMP_MM, JUMP_FRAC * r[0])
    brk |= ~ok | np.roll(~ok, 1)
    starts = np.nonzero(brk)[0]
    if len(starts) == 0:
        return []
    out = []
    for k, s in enumerate(starts):
        e = starts[k + 1] if k + 1 < len(starts) else starts[0] + n     # wraps round
        idx = np.arange(s, e) % n
        idx = idx[ok[idx]]
        if len(idx) == 0:
            continue
        a, rr = ANGLES[idx], r[idx]
        # a person stands in front of what is behind them, on both sides; a wall seen
        # at a grazing angle breaks into fragments whose neighbours continue the wall
        before, after = r[(s - 1) % n], r[e % n]
        if min(before, after) < rr.max() + JUMP_MM:
            continue
        x, y = rr * np.cos(a), rr * np.sin(a)
        width = np.hypot(x[-1] - x[0], y[-1] - y[0]) + 2 * rr.mean() * np.deg2rad(0.5)
        if not WIDTH_MM[0] <= width <= WIDTH_MM[1]:
            continue
        cx, cy = x.mean(), y.mean()
        b = np.arctan2(cy, cx)
        out.append((float(b), float(np.hypot(cx, cy) + CENTRE_BACK), float(width)))
    return out


class LidarPersonTracker:
    """Constant-velocity Kalman filter on the person's (x, y) in the map frame."""

    def __init__(self, dt=0.1, q=400.0 ** 2, r_mm=80.0, gate_mm=500.0, gate_max=700.0, init_deg=10.0,
                 confirm=3, lose_after=50, disagree_after=10):
        self.dt, self.q, self.R = dt, q, r_mm ** 2
        self.gate, self.gate_max, self.init_rad, self.confirm = gate_mm, gate_max, np.deg2rad(init_deg), confirm
        self.lose_after, self.disagree_after = lose_after, disagree_after
        self.reset()

    def reset(self):
        self.x = None              # [x, y, vx, vy]
        self.misses = 0
        self.disagree = 0
        self.inits = 0
        self.pending = []          # camera-picked positions awaiting confirmation
        self.still_ref, self.still = None, 0
        self.rejected = []         # positions found to be furniture (sat still beside the robot)
        self.drops = {"still": 0, "lost": 0}

    @property
    def valid(self):
        return self.x is not None

    def position(self):
        return None if self.x is None else (float(self.x[0]), float(self.x[1]))

    def _to_map(self, pose, b, rng):
        a = pose.th + b
        return np.array([pose.x + rng * np.cos(a), pose.y + rng * np.sin(a)])

    def _init(self, p):
        self.x = np.array([p[0], p[1], 0.0, 0.0])
        self.P = np.diag([150.0 ** 2, 150.0 ** 2, 500.0 ** 2, 500.0 ** 2])
        self.misses, self.disagree = 0, 0
        self.inits += 1
        self.pending, self.still_ref, self.still = [], np.array(p, float), 0

    def _allowed(self, p, is_static):
        if any(np.hypot(*(p - q)) < 400 for q in self.rejected):
            return False
        return not (is_static is not None and is_static(p))

    def _pick_by_bearing(self, pose, cands, phi, is_static=None):
        """The camera's candidate: the person-sized cluster closest in bearing to it."""
        best = None
        for b, rng, _ in cands:
            d = abs(float(wrap_pi(pose.th + b - phi)))
            p = self._to_map(pose, b, rng)
            if d <= self.init_rad and self._allowed(p, is_static) and (best is None or d < best[0]):
                best = (d, p)
        return None if best is None else best[1]

    def update(self, scan, pose, camera_phi=None, camera_fresh=False, is_static=None):
        """One tick. camera_phi: the camera tracker's bearing (map frame) if it has a
        track; camera_fresh: it saw the person this tick; is_static(p): True where the
        robot's map already holds furniture. Returns True if tracking."""
        if scan is None:
            return self.valid
        cands = clusters(scan)
        if self.x is None:
            if camera_phi is not None and camera_fresh:
                p = self._pick_by_bearing(pose, cands, camera_phi, is_static)
                if p is None:
                    self.pending = []
                else:                                 # confirm over a few sightings
                    if self.pending and np.hypot(*(p - self.pending[-1])) > 300:
                        self.pending = []
                    self.pending.append(p)
                    if len(self.pending) >= self.confirm:
                        self._init(p)
            return self.valid
        # predict
        dt = self.dt
        F = np.eye(4); F[0, 2] = F[1, 3] = dt
        G = np.array([[dt ** 2 / 2, 0], [0, dt ** 2 / 2], [dt, 0], [0, dt]])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + self.q * G @ G.T
        # associate: nearest candidate within the gate (grown by the uncertainty)
        gate = min(self.gate + 2 * np.sqrt(max(self.P[0, 0], self.P[1, 1])), self.gate_max)
        best, bd = None, np.inf
        for b, rng, _ in cands:
            p = self._to_map(pose, b, rng)
            if not self._allowed(p, is_static):
                continue
            d = np.hypot(*(p - self.x[:2]))
            if d < bd:
                best, bd = p, d
        if best is not None and bd <= gate:
            H = np.zeros((2, 4)); H[0, 0] = H[1, 1] = 1
            S = H @ self.P @ H.T + self.R * np.eye(2)
            K = self.P @ H.T @ np.linalg.inv(S)
            self.x = self.x + K @ (best - self.x[:2])
            self.P = (np.eye(4) - K @ H) @ self.P
            self.misses = 0
        else:
            self.misses += 1
        # the camera has the final word on identity
        if camera_fresh and camera_phi is not None:
            own = np.arctan2(self.x[1] - pose.y, self.x[0] - pose.x)
            if abs(float(wrap_pi(own - camera_phi))) > np.deg2rad(15):
                self.disagree += 1
            else:
                self.disagree = 0
            if self.disagree >= self.disagree_after:
                p = self._pick_by_bearing(pose, cands, camera_phi, is_static)
                if p is not None:
                    self._init(p)
        # the person walks on whenever the robot is close: a track that sits still
        # beside the robot is furniture -> remember it and drop the track
        if self.x is not None:
            if np.hypot(*(self.x[:2] - self.still_ref)) > STILL_MM:
                self.still_ref, self.still = self.x[:2].copy(), 0
            elif np.hypot(self.x[0] - pose.x, self.x[1] - pose.y) < NEAR_MM:
                self.still += 1
                if self.still >= STILL_TICKS:
                    self.rejected.append(self.x[:2].copy())
                    self.drops["still"] += 1
                    self.x = None
                    return False
            else:
                self.still = 0
        if self.misses >= self.lose_after:
            self.drops["lost"] += 1
            self.x = None
        return self.valid
