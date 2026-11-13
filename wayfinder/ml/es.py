"""OpenAI-style evolution strategies (Salimans et al., 2017) for the navigation policy.

Each generation perturbs the policy weights with antithetic Gaussian noise, scores
every perturbation on the same set of random rooms (common random numbers), and steps
the weights along the rank-weighted noise with Adam. No backprop and no GPU, so it
trains on a laptop CPU and parallelises across cores.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from multiprocessing import Pool

import numpy as np

from .nav_env import OBS_DIM, NavEnv
from .policies import MLPPolicy, run_episode

_ENV = None
_POL = None


def _init_worker(hidden):
    global _ENV, _POL
    _ENV = NavEnv()
    _POL = MLPPolicy(OBS_DIM, hidden)


def _evaluate(args):
    theta, seeds = args
    _POL.theta = theta
    rs = [run_episode(_ENV, _POL, int(s)) for s in seeds]
    return float(np.mean([r["return"] for r in rs])), float(np.mean([r["success"] for r in rs]))


def centered_ranks(x):
    r = np.empty(len(x))
    r[np.argsort(x)] = np.arange(len(x))
    return r / (len(x) - 1) - 0.5


class Adam:
    def __init__(self, n, lr, b1=0.9, b2=0.999, eps=1e-8):
        self.m, self.v, self.t = np.zeros(n), np.zeros(n), 0
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps

    def step(self, grad):
        self.t += 1
        self.m = self.b1 * self.m + (1 - self.b1) * grad
        self.v = self.b2 * self.v + (1 - self.b2) * grad**2
        mh = self.m / (1 - self.b1**self.t)
        vh = self.v / (1 - self.b2**self.t)
        return self.lr * mh / (np.sqrt(vh) + self.eps)


@dataclass
class ESConfig:
    hidden: tuple = (32, 32)
    generations: int = 120
    pairs: int = 24                 # population = 2 * pairs
    episodes_per_eval: int = 5
    sigma: float = 0.06
    lr: float = 0.03
    weight_decay: float = 0.005
    val_every: int = 5
    val_seeds: tuple = tuple(range(1000, 1040))
    workers: int = 2
    seed: int = 0


def train(cfg: ESConfig, out_path: str, log_path: str | None = None):
    rng = np.random.default_rng(cfg.seed)
    pol = MLPPolicy(OBS_DIM, cfg.hidden).init(rng)
    theta = pol.theta.copy()
    opt = Adam(len(theta), cfg.lr)
    best_val, history = -np.inf, []
    t0 = time.time()
    with Pool(cfg.workers, initializer=_init_worker, initargs=(cfg.hidden,)) as pool:
        for gen in range(1, cfg.generations + 1):
            seeds = rng.integers(100_000, 10_000_000, cfg.episodes_per_eval)
            eps = rng.normal(0, 1, (cfg.pairs, len(theta)))
            jobs = [(theta + cfg.sigma * e, seeds) for e in eps] + \
                   [(theta - cfg.sigma * e, seeds) for e in eps]
            res = pool.map(_evaluate, jobs)
            R = np.array([r[0] for r in res])
            w = centered_ranks(R)
            w = w[:cfg.pairs] - w[cfg.pairs:]
            grad = -(w @ eps) / (2 * cfg.pairs * cfg.sigma) + cfg.weight_decay * theta
            theta = theta - opt.step(grad)

            row = {"gen": gen, "mean_return": float(R.mean()), "max_return": float(R.max()),
                   "train_success": float(np.mean([r[1] for r in res])),
                   "elapsed_s": round(time.time() - t0, 1)}
            if gen % cfg.val_every == 0 or gen == cfg.generations:
                chunks = np.array_split(np.array(cfg.val_seeds), cfg.workers * 2)
                v = pool.map(_evaluate, [(theta, c) for c in chunks])
                n = [len(c) for c in chunks]
                row["val_return"] = float(np.average([x[0] for x in v], weights=n))
                row["val_success"] = float(np.average([x[1] for x in v], weights=n))
                if row["val_success"] + 1e-3 * row["val_return"] > best_val:
                    best_val = row["val_success"] + 1e-3 * row["val_return"]
                    pol.theta = theta.copy()
                    pol.save(out_path)
                    row["saved"] = True
            history.append(row)
            print(json.dumps(row), flush=True)
            if log_path:
                with open(log_path, "w") as f:
                    json.dump({"config": asdict(cfg), "history": history}, f, indent=1)
    return history
