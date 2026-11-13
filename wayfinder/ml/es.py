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

from .nav_env import NavEnv
from .policies import MLPPolicy, run_episode

_ENV = None
_POL = None


def _init_worker(hidden, env_kwargs):
    global _ENV, _POL
    _ENV = NavEnv(**env_kwargs)
    _POL = MLPPolicy(_ENV.obs_dim, hidden)


def _evaluate(args):
    theta, seeds = args
    _POL.theta = theta
    rs = [run_episode(_ENV, _POL, int(s)) for s in seeds]
    return (float(np.mean([r["return"] for r in rs])), float(np.mean([r["success"] for r in rs])),
            float(np.mean([r["collision"] for r in rs])))


def warm_start(old: MLPPolicy, new_obs_dim: int) -> MLPPolicy:
    """Copy a trained policy into a network with extra inputs appended at the end.
    The new input weights start at zero, so the network initially behaves exactly
    like the old one and ES only has to learn what the new inputs add."""
    sizes = old.sizes
    new = MLPPolicy(new_obs_dim, tuple(sizes[1:-1]), sizes[-1])
    W = old._unflat(old.theta)
    W[0] = np.vstack([W[0], np.zeros((new_obs_dim - sizes[0], sizes[1]))])
    new.theta = np.concatenate([w.ravel() for w in W])
    return new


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
    memory: bool = False            # step 2: sonar-memory observation
    reward: str = "v1"              # step 2: "safe"
    init_from: str | None = None    # warm start from a saved policy
    collision_weight: float = 0.0   # checkpoint score = success - w * collision rate


def train(cfg: ESConfig, out_path: str, log_path: str | None = None):
    rng = np.random.default_rng(cfg.seed)
    env_kwargs = {"memory": cfg.memory, "reward": cfg.reward}
    obs_dim = NavEnv(**env_kwargs).obs_dim
    if cfg.init_from:
        pol = warm_start(MLPPolicy.load(cfg.init_from), obs_dim)
        cfg.hidden = tuple(pol.sizes[1:-1])
    else:
        pol = MLPPolicy(obs_dim, cfg.hidden).init(rng)
    theta = pol.theta.copy()
    opt = Adam(len(theta), cfg.lr)
    best_val, history = -np.inf, []
    t0 = time.time()
    with Pool(cfg.workers, initializer=_init_worker, initargs=(cfg.hidden, env_kwargs)) as pool:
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
                   "train_collision": float(np.mean([r[2] for r in res])),
                   "elapsed_s": round(time.time() - t0, 1)}
            if gen % cfg.val_every == 0 or gen == cfg.generations:
                chunks = np.array_split(np.array(cfg.val_seeds), cfg.workers * 2)
                v = pool.map(_evaluate, [(theta, c) for c in chunks])
                n = [len(c) for c in chunks]
                row["val_return"] = float(np.average([x[0] for x in v], weights=n))
                row["val_success"] = float(np.average([x[1] for x in v], weights=n))
                row["val_collision"] = float(np.average([x[2] for x in v], weights=n))
                score = (row["val_success"] - cfg.collision_weight * row["val_collision"]
                         + 1e-3 * row["val_return"])
                if score > best_val:
                    best_val = score
                    pol.theta = theta.copy()
                    pol.save(out_path)
                    row["saved"] = True
            history.append(row)
            print(json.dumps(row), flush=True)
            if log_path:
                with open(log_path, "w") as f:
                    json.dump({"config": asdict(cfg), "history": history}, f, indent=1)
    return history
