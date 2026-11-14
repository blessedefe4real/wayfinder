"""A small NumPy regression MLP (tanh hidden layers, linear output, MSE, Adam).

Inputs and targets are standardised internally, so callers work in physical units.
"""
from __future__ import annotations

import numpy as np


class MLPRegressor:
    def __init__(self, in_dim: int, out_dim: int, hidden=(32, 32), seed: int = 0, out_init_scale=1.0):
        rng = np.random.default_rng(seed)
        sizes = [in_dim, *hidden, out_dim]
        self.W = [rng.normal(0, 1, (a, b)) / np.sqrt(a) for a, b in zip(sizes[:-1], sizes[1:])]
        self.W[-1] *= out_init_scale
        self.b = [np.zeros(b) for b in sizes[1:]]
        self.x_mu, self.x_sd = np.zeros(in_dim), np.ones(in_dim)
        self.y_mu, self.y_sd = np.zeros(out_dim), np.ones(out_dim)

    # ------------------------------------------------------------ forward
    def _forward(self, Xn):
        hs = [Xn]
        for W, b in zip(self.W[:-1], self.b[:-1]):
            hs.append(np.tanh(hs[-1] @ W + b))
        return hs, hs[-1] @ self.W[-1] + self.b[-1]

    def predict(self, X):
        X = np.atleast_2d(np.asarray(X, float))
        _, out = self._forward((X - self.x_mu) / self.x_sd)
        return out * self.y_sd + self.y_mu

    # ----------------------------------------------------------- training
    def gradients(self, Xn, Yn):
        """Gradients of mean squared error in standardised units (W grads + b grads)."""
        hs, out = self._forward(Xn)
        g = 2 * (out - Yn) / Yn.size
        gW, gb = [None] * len(self.W), [None] * len(self.b)
        for L in range(len(self.W) - 1, -1, -1):
            gW[L] = hs[L].T @ g
            gb[L] = g.sum(0)
            if L:
                g = (g @ self.W[L].T) * (1 - hs[L] ** 2)
        return gW + gb

    def loss(self, Xn, Yn):
        return float(np.mean((self._forward(Xn)[1] - Yn) ** 2))

    def fit(self, X, Y, epochs=60, batch=256, lr=3e-3, weight_decay=0.0, X_val=None, Y_val=None,
            seed=0, verbose=False):
        X, Y = np.asarray(X, float), np.asarray(Y, float)
        self.x_mu, self.x_sd = X.mean(0), X.std(0) + 1e-9
        self.y_mu, self.y_sd = Y.mean(0), Y.std(0) + 1e-12
        Xn, Yn = (X - self.x_mu) / self.x_sd, (Y - self.y_mu) / self.y_sd
        rng = np.random.default_rng(seed)
        params = self.W + self.b
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        t, hist = 0, []
        for ep in range(epochs):
            idx = rng.permutation(len(Xn))
            for k in range(0, len(Xn), batch):
                j = idx[k:k + batch]
                grads = self.gradients(Xn[j], Yn[j])
                t += 1
                step_lr = lr * 0.5 * (1 + np.cos(np.pi * ep / epochs))  # cosine decay
                for i, (P, G) in enumerate(zip(params, grads)):
                    if weight_decay and i < len(self.W):
                        G = G + weight_decay * P
                    m[i] = 0.9 * m[i] + 0.1 * G
                    v[i] = 0.999 * v[i] + 0.001 * G * G
                    P -= step_lr * (m[i] / (1 - 0.9**t)) / (np.sqrt(v[i] / (1 - 0.999**t)) + 1e-8)
            row = {"epoch": ep + 1, "train_mse": self.loss(Xn, Yn)}
            if X_val is not None:
                row["val_mse"] = self.loss((X_val - self.x_mu) / self.x_sd, (Y_val - self.y_mu) / self.y_sd)
            hist.append(row)
            if verbose:
                print(row, flush=True)
        return hist

    # --------------------------------------------------------------- io
    def state(self, prefix=""):
        d = {f"{prefix}n": len(self.W), f"{prefix}x_mu": self.x_mu, f"{prefix}x_sd": self.x_sd,
             f"{prefix}y_mu": self.y_mu, f"{prefix}y_sd": self.y_sd}
        d.update({f"{prefix}W{i}": W for i, W in enumerate(self.W)})
        d.update({f"{prefix}b{i}": b for i, b in enumerate(self.b)})
        return d

    @classmethod
    def from_state(cls, z, prefix=""):
        obj = cls.__new__(cls)
        n = int(z[f"{prefix}n"])
        obj.W = [z[f"{prefix}W{i}"] for i in range(n)]
        obj.b = [z[f"{prefix}b{i}"] for i in range(n)]
        for k in ("x_mu", "x_sd", "y_mu", "y_sd"):
            setattr(obj, k, z[f"{prefix}{k}"])
        return obj
