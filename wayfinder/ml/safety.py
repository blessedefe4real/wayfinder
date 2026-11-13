"""Learned safety critic and action shield (step 2).

The critic is a small neural network that estimates

    P(collision within the next `horizon` ticks | observation, action)

for the policy that is driving. It is trained by supervised learning on the policy's
own rollouts. Exploration noise makes it see risky actions as well as the ones the
policy would choose, and each tick is labelled by whether the episode ended in a
collision within the horizon.

The shield wraps any controller. If the critic rates the controller's action as risky
(p > threshold), the shield tries a fixed menu of alternatives (slow down, arc away,
spin, back off) and takes the least risky one, preferring the alternative closest to
what the controller wanted. This is the subsumption idea from the report, with the
hand-written avoid layer replaced by a learned one.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from .nav_env import NavEnv
from .policies import MLPPolicy

# alternative actions the shield may substitute ([vL, vR] as fractions of V_MAX)
CANDIDATES = np.array([
    [0.5, 0.5], [0.2, 0.2], [0.0, 0.0],
    [0.2, 0.7], [0.7, 0.2],          # arc left / right
    [0.0, 0.6], [0.6, 0.0],          # pivot on one wheel
    [-0.5, 0.5], [0.5, -0.5],        # spin on the spot
    [-0.4, -0.4], [-0.5, -0.2], [-0.2, -0.5],  # back off
])


# ----------------------------------------------------------------- the model
class RiskMLP:
    """Binary classifier: tanh hidden layers, sigmoid output, trained with Adam on a
    class-weighted cross-entropy loss. Pure NumPy."""

    def __init__(self, in_dim: int, hidden=(64, 64), seed: int = 0):
        rng = np.random.default_rng(seed)
        sizes = [in_dim, *hidden, 1]
        self.W = [rng.normal(0, 1, (a, b)) / np.sqrt(a) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]
        self.mu = np.zeros(in_dim)
        self.sd = np.ones(in_dim)

    def _forward(self, X):
        hs = [(X - self.mu) / self.sd]
        for W, b in zip(self.W[:-1], self.b[:-1]):
            hs.append(np.tanh(hs[-1] @ W + b))
        logit = hs[-1] @ self.W[-1] + self.b[-1]
        return hs, logit[:, 0]

    def gradients(self, X, y, pos_weight=1.0):
        """Backprop of the class-weighted mean cross-entropy; returns W grads + b grads."""
        hs, z = self._forward(X)
        p = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
        w = np.where(y > 0.5, pos_weight, 1.0)
        g = (w * (p - y) / w.sum())[:, None]          # dLoss/dlogit
        gW, gb = [None] * len(self.W), [None] * len(self.b)
        for L in range(len(self.W) - 1, -1, -1):
            gW[L] = hs[L].T @ g
            gb[L] = g.sum(0)
            if L:
                g = (g @ self.W[L].T) * (1 - hs[L] ** 2)
        return gW + gb

    def loss(self, X, y, pos_weight=1.0):
        p = np.clip(self.predict(X), 1e-12, 1 - 1e-12)
        w = np.where(y > 0.5, pos_weight, 1.0)
        return float(-(w * (y * np.log(p) + (1 - y) * np.log(1 - p))).sum() / w.sum())

    def predict(self, X):
        _, z = self._forward(np.atleast_2d(X))
        return 1 / (1 + np.exp(-np.clip(z, -30, 30)))

    def fit(self, X, y, epochs=30, batch=512, lr=2e-3, pos_weight=None, X_val=None, y_val=None,
            seed=0, verbose=True):
        rng = np.random.default_rng(seed)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        pos_weight = pos_weight or (len(y) - y.sum()) / max(y.sum(), 1)
        params = self.W + self.b
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        t, history = 0, []
        for ep in range(epochs):
            idx = rng.permutation(len(X))
            for k in range(0, len(X), batch):
                j = idx[k:k + batch]
                grads = self.gradients(X[j], y[j], pos_weight)
                t += 1
                for i, (P, G) in enumerate(zip(params, grads)):
                    m[i] = 0.9 * m[i] + 0.1 * G
                    v[i] = 0.999 * v[i] + 0.001 * G * G
                    P -= lr * (m[i] / (1 - 0.9**t)) / (np.sqrt(v[i] / (1 - 0.999**t)) + 1e-8)
            row = {"epoch": ep + 1}
            if X_val is not None:
                row.update(classification_metrics(self.predict(X_val), y_val))
            history.append(row)
            if verbose:
                print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}),
                      flush=True)
        return history

    def save(self, path):
        np.savez(path, mu=self.mu, sd=self.sd, n=len(self.W),
                 **{f"W{i}": W for i, W in enumerate(self.W)}, **{f"b{i}": b for i, b in enumerate(self.b)})

    @classmethod
    def load(cls, path):
        z = np.load(path)
        n = int(z["n"])
        obj = cls.__new__(cls)
        obj.W = [z[f"W{i}"] for i in range(n)]
        obj.b = [z[f"b{i}"] for i in range(n)]
        obj.mu, obj.sd = z["mu"], z["sd"]
        return obj


def classification_metrics(p, y, threshold=0.5):
    y = y.astype(bool)
    pred = p > threshold
    tp, fp = (pred & y).sum(), (pred & ~y).sum()
    fn = (~pred & y).sum()
    return {
        "auc": roc_auc(p, y),
        "precision": float(tp / max(tp + fp, 1)),
        "recall": float(tp / max(tp + fn, 1)),
        "positives": int(y.sum()),
    }


def roc_auc(p, y):
    """Area under the ROC curve via the rank-sum statistic (ties averaged)."""
    y = y.astype(bool)
    n_pos, n_neg = y.sum(), (~y).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(p)
    ranks = np.empty(len(p))
    ranks[order] = np.arange(1, len(p) + 1)
    # average ranks of tied scores
    sp = p[order]
    i = 0
    while i < len(sp):
        j = i
        while j + 1 < len(sp) and sp[j + 1] == sp[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j + 2) / 2
        i = j + 1
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


# ---------------------------------------------------------- data collection
def collect(policy: MLPPolicy, seeds, horizon=10, explore_p=0.15, explore_hold=(2, 6), env_kwargs=None,
            rng_seed=0):
    """Roll the policy out with exploration bursts; return features X (obs ++ action)
    and labels y (1 if the episode ends in a collision within `horizon` ticks)."""
    rng = np.random.default_rng(rng_seed)
    env = NavEnv(**(env_kwargs or {"memory": True}))
    X, y = [], []
    for s in seeds:
        obs, _ = env.reset(seed=int(s))
        rows, hold, a_rand = [], 0, None
        while True:
            if hold > 0:
                a, hold = a_rand, hold - 1
            elif rng.random() < explore_p:
                a_rand = rng.uniform(-1, 1, 2)
                hold = rng.integers(*explore_hold)
                a = a_rand
            else:
                a = policy.forward(obs)
            rows.append(np.concatenate([obs, a]))
            obs, _, term, trunc, info = env.step(a)
            if term or trunc:
                break
        T = len(rows)
        lab = np.zeros(T)
        if info["collision"]:
            lab[max(0, T - horizon):] = 1
        X += rows
        y.append(lab)
    return np.array(X, dtype=np.float32), np.concatenate(y)


# ------------------------------------------------------------------- shield
@dataclass
class Shield:
    """Wraps a controller; substitutes a safer action when the critic says p > threshold."""

    controller: object
    critic: RiskMLP
    threshold: float = 0.5
    closeness: float = 0.05     # tie-break towards the controller's own action

    def reset(self, env):
        self.controller.reset(env)
        self.interventions = 0
        self.steps = 0

    def act(self, env, obs):
        a = np.asarray(self.controller.act(env, obs), float)
        self.steps += 1
        cand = np.vstack([a, CANDIDATES])
        p = self.critic.predict(np.column_stack([np.repeat(obs[None], len(cand), 0), cand]))
        if p[0] <= self.threshold:
            return a
        self.interventions += 1
        score = p + self.closeness * np.linalg.norm(cand - a, axis=1)
        return cand[int(np.argmin(score))]
