"""Controllers that drive `NavEnv`: the report's subsumption architecture (baseline) and
a small neural-network policy (pure NumPy, so it runs anywhere ARIA does)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..behaviours import OdometryGoTo, Subsumption
from .nav_env import V_MAX, NavEnv


@dataclass
class SubsumptionPilot:
    """The report's controller: odometry go-to-goal, suppressed by sonar avoidance
    (eqs. 6-7) and an untrap layer (eq. 8)."""

    y_a: float = 500.0
    y_theta: float = 3.0
    bypass_steps: int = 0      # 0 = exactly the report's architecture
    seed: int = 0
    _cmd: np.ndarray = field(default_factory=lambda: np.zeros(2))

    def reset(self, env: NavEnv):
        rng = np.random.default_rng(self.seed)
        self.goto = OdometryGoTo(v=V_MAX, v_turn=V_MAX / 2, y_theta=self.y_theta, y_d=100.0)
        self.arb = Subsumption(v=V_MAX, y_a=self.y_a, bypass_steps=self.bypass_steps, rng=rng)
        self._cmd = np.zeros(2)

    def act(self, env: NavEnv, obs):
        task, _, _ = self.goto(env.robot.odom, env.goal)
        self._cmd = self.arb(env.sonar_mm, env.robot.odom, task, self._cmd)
        return self._cmd / V_MAX


class MLPPolicy:
    """obs -> tanh MLP -> [vL, vR] in [-1, 1]."""

    def __init__(self, obs_dim: int, hidden=(32, 32), act_dim: int = 2):
        self.sizes = [obs_dim, *hidden, act_dim]
        self.shapes = []
        for a, b in zip(self.sizes[:-1], self.sizes[1:]):
            self.shapes += [(a, b), (b,)]
        self.n_params = int(sum(np.prod(s) for s in self.shapes))
        self.theta = np.zeros(self.n_params)

    def init(self, rng: np.random.Generator):
        parts = []
        for s in self.shapes:
            if len(s) == 2:
                parts.append(rng.normal(0, 1, s).ravel() / np.sqrt(s[0]))
            else:
                parts.append(np.zeros(s))
        self.theta = np.concatenate(parts)
        return self

    def _unflat(self, theta):
        out, i = [], 0
        for s in self.shapes:
            n = int(np.prod(s))
            out.append(theta[i:i + n].reshape(s))
            i += n
        return out

    def forward(self, obs, theta=None):
        p = self._unflat(self.theta if theta is None else theta)
        h = np.asarray(obs, float)
        for k in range(0, len(p), 2):
            h = np.tanh(h @ p[k] + p[k + 1])
        return h

    def reset(self, env):
        pass

    def act(self, env, obs):
        return self.forward(obs)

    def save(self, path):
        np.savez(path, theta=self.theta, sizes=np.array(self.sizes))

    @classmethod
    def load(cls, path):
        z = np.load(path)
        sizes = [int(s) for s in z["sizes"]]
        pol = cls(sizes[0], tuple(sizes[1:-1]), sizes[-1])
        pol.theta = z["theta"]
        return pol


def run_episode(env: NavEnv, controller, seed: int):
    obs, _ = env.reset(seed=seed)
    controller.reset(env)
    total, info, min_clear = 0.0, {}, np.inf
    while True:
        obs, r, term, trunc, info = env.step(controller.act(env, obs))
        total += r
        min_clear = min(min_clear, info["clearance"])
        if term or trunc:
            break
    path = np.array(env.path)
    return {
        "seed": seed,
        "return": total,
        "success": bool(info["success"]),
        "collision": bool(info["collision"]),
        "timeout": bool(not info["success"] and not info["collision"]),
        "time": info["time"],
        "min_clearance": float(min_clear),
        "path_length": float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum()),
        "straight_line": float(np.linalg.norm(env.goal - env.start)),
    }
