"""A small convolutional neural network in NumPy for target detection (step 4).

Input: a 48 x 64 RGB camera frame. Output: 17 class scores, one per 4-pixel-wide image
column bin (where the target card is) plus one for "no target in view".

    conv 3x3 (3 -> 12) + ReLU + maxpool 2   -> 24 x 32 x 12
    conv 3x3 (12 -> 24) + ReLU + maxpool 2  -> 12 x 16 x 24
    conv 3x3 (24 -> 32) + ReLU              -> 12 x 16 x 32
    max over rows                           -> 16 columns x 32 features
    column head (shared 32 -> 1)            -> 16 "target is in this column" logits
    absent head (mean & max over columns)   -> 1 "no target" logit
    softmax over the 17 logits, cross-entropy loss

The column head is shared across columns, so what the network learns about "a card"
in one part of the image applies everywhere (translation equivariance).
Convolutions use im2col; every gradient is checked against finite differences in the
tests.
"""
from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

N_COLS = 16


def conv_forward(X, Wk, b):
    """X (N, H, W, C); Wk (C*9, O); 3x3 kernel, padding 1, stride 1."""
    N, H, W, C = X.shape
    Xp = np.pad(X, ((0, 0), (1, 1), (1, 1), (0, 0)))
    cols = sliding_window_view(Xp, (3, 3), axis=(1, 2)).reshape(N * H * W, C * 9)
    out = (cols @ Wk + b).reshape(N, H, W, -1)
    return out, cols


def conv_backward(dout, cols, Wk, xshape):
    N, H, W, C = xshape
    d = dout.reshape(N * H * W, -1)
    dW = cols.T @ d
    db = d.sum(0)
    dcols = (d @ Wk.T).reshape(N, H, W, C, 3, 3)
    dXp = np.zeros((N, H + 2, W + 2, C), dout.dtype)
    for i in range(3):
        for j in range(3):
            dXp[:, i:i + H, j:j + W, :] += dcols[..., i, j]
    return dXp[:, 1:-1, 1:-1, :], dW, db


def pool_forward(X):
    N, H, W, C = X.shape
    Xr = X.reshape(N, H // 2, 2, W // 2, 2, C)
    out = Xr.max(axis=(2, 4))
    mask = Xr == out[:, :, None, :, None, :]
    mask = mask / mask.sum(axis=(2, 4), keepdims=True)      # share ties
    return out, mask


def pool_backward(dout, mask):
    N, h, _, w, _, C = mask.shape
    return (mask * dout[:, :, None, :, None, :]).reshape(N, h * 2, w * 2, C)


class TargetCNN:
    def __init__(self, channels=(12, 24, 32), seed=0):
        rng = np.random.default_rng(seed)
        c_in = [3, *channels[:-1]]
        self.convW = [(rng.normal(0, 1, (ci * 9, co)) * np.sqrt(2 / (ci * 9))).astype(np.float32)
                      for ci, co in zip(c_in, channels)]
        self.convb = [np.zeros(co, np.float32) for co in channels]
        C = channels[-1]
        self.w_col = (rng.normal(0, 1, C) / np.sqrt(C)).astype(np.float32)
        self.b_col = np.zeros(1, np.float32)
        self.w_abs = (rng.normal(0, 1, 2 * C) / np.sqrt(2 * C)).astype(np.float32)
        self.b_abs = np.zeros(1, np.float32)

    # ------------------------------------------------------------------ io
    def params(self):
        return [*self.convW, *self.convb, self.w_col, self.b_col, self.w_abs, self.b_abs]

    def save(self, path):
        np.savez(path, *self.params())

    @classmethod
    def load(cls, path):
        z = np.load(path)
        arrs = [z[f"arr_{i}"] for i in range(len(z.files))]
        n = (len(arrs) - 4) // 2
        obj = cls.__new__(cls)
        obj.convW, obj.convb = arrs[:n], arrs[n:2 * n]
        obj.w_col, obj.b_col, obj.w_abs, obj.b_abs = arrs[2 * n:]
        return obj

    # ------------------------------------------------------------- forward
    def forward(self, X, keep=False):
        h = ((X - 0.5) / 0.25).astype(np.float32)
        cache = []
        n = len(self.convW)
        for k in range(n):
            z, cols = conv_forward(h, self.convW[k], self.convb[k])
            a = np.maximum(z, 0)
            if k < n - 1:
                p, mask = pool_forward(a)
            else:
                p, mask = a, None
            cache.append((h.shape, cols, z, mask))
            h = p
        # h: (N, 12, 16, C); max over rows -> (N, 16, C)
        arg = h.argmax(axis=1)
        F = np.take_along_axis(h, arg[:, None], axis=1)[:, 0]
        col_logits = F @ self.w_col + self.b_col                       # (N, 16)
        A = np.concatenate([F.mean(1), F.max(1)], axis=1)              # (N, 2C)
        abs_logit = A @ self.w_abs + self.b_abs                        # (N,)
        logits = np.concatenate([col_logits, abs_logit[:, None]], axis=1)
        if keep:
            self._cache = (cache, h.shape, arg, F, A)
        return logits

    def predict_proba(self, X, batch=256):
        out = []
        for i in range(0, len(X), batch):
            z = self.forward(X[i:i + batch])
            z = z - z.max(1, keepdims=True)
            e = np.exp(z)
            out.append(e / e.sum(1, keepdims=True))
        return np.vstack(out)

    # ------------------------------------------------------------ backward
    def loss_and_grads(self, X, y):
        logits = self.forward(X, keep=True)
        z = logits - logits.max(1, keepdims=True)
        p = np.exp(z); p /= p.sum(1, keepdims=True)
        N = len(y)
        loss = float(-np.log(p[np.arange(N), y] + 1e-12).mean())
        g = p.copy(); g[np.arange(N), y] -= 1; g /= N                  # dL/dlogits
        cache, hshape, arg, F, A = self._cache
        C = F.shape[2]
        g_col, g_abs = g[:, :N_COLS], g[:, N_COLS]
        d_wcol = np.einsum("ncf,nc->f", F, g_col)
        d_bcol = np.array([g_col.sum()], np.float32)
        d_wabs = A.T @ g_abs
        d_babs = np.array([g_abs.sum()], np.float32)
        dF = g_col[..., None] * self.w_col[None, None, :]
        dA = g_abs[:, None] * self.w_abs[None, :]
        dF += dA[:, None, :C] / F.shape[1]                             # mean over columns
        argc = F.argmax(1)                                             # max over columns
        np.add.at(dF, (np.arange(N)[:, None], argc, np.arange(C)[None, :]), dA[:, C:])
        dh = np.zeros(hshape, np.float32)
        np.put_along_axis(dh, arg[:, None], dF[:, None], axis=1)       # max over rows
        dW, db = [None] * len(self.convW), [None] * len(self.convW)
        for k in range(len(self.convW) - 1, -1, -1):
            xshape, cols, zk, mask = cache[k]
            da = pool_backward(dh, mask) if mask is not None else dh
            dz = da * (zk > 0)
            dh, dW[k], db[k] = conv_backward(dz, cols, self.convW[k], xshape)
        return loss, [*dW, *db, d_wcol, d_bcol, d_wabs, d_babs]

    # ------------------------------------------------------------ training
    def fit(self, X, y, epochs=8, batch=64, lr=2e-3, flip=True, X_val=None, y_val=None, seed=0,
            log=print):
        rng = np.random.default_rng(seed)
        P = self.params()
        m = [np.zeros_like(p) for p in P]
        v = [np.zeros_like(p) for p in P]
        t, hist = 0, []
        for ep in range(epochs):
            idx = rng.permutation(len(X))
            losses = []
            for k in range(0, len(X), batch):
                j = idx[k:k + batch]
                xb, yb = X[j], y[j].copy()
                if flip:                       # mirror half the batch; mirror the label too
                    f = rng.random(len(j)) < 0.5
                    xb = xb.copy(); xb[f] = xb[f, :, ::-1]
                    yb[f & (yb < N_COLS)] = N_COLS - 1 - yb[f & (yb < N_COLS)]
                loss, grads = self.loss_and_grads(xb, yb)
                losses.append(loss)
                t += 1
                step = lr * 0.5 * (1 + np.cos(np.pi * ep / epochs))
                for i, (p, g) in enumerate(zip(P, grads)):
                    m[i] = 0.9 * m[i] + 0.1 * g
                    v[i] = 0.999 * v[i] + 0.001 * g * g
                    p -= (step * (m[i] / (1 - 0.9**t)) / (np.sqrt(v[i] / (1 - 0.999**t)) + 1e-8)).astype(p.dtype)
            row = {"epoch": ep + 1, "train_loss": float(np.mean(losses))}
            if X_val is not None:
                pr = self.predict_proba(X_val)
                row["val_accuracy"] = float((pr.argmax(1) == y_val).mean())
            hist.append(row)
            if log:
                log(row)
        return hist


class CNNDetector:
    """Wraps TargetCNN as a detector: xc in pixels, or None if 'absent' wins."""

    name = "CNN detector"

    def __init__(self, cnn: TargetCNN, threshold=0.5, bin_width=4.0):
        self.cnn, self.threshold, self.bw = cnn, threshold, bin_width

    def bin_probs(self, img):
        return self.cnn.predict_proba(img[None])[0]

    def detect(self, img, probs=None):
        p = self.bin_probs(img) if probs is None else probs
        if p[N_COLS] >= self.threshold:
            return None
        k = int(p[:N_COLS].argmax())
        lo, hi = max(k - 1, 0), min(k + 2, N_COLS)                    # sub-bin refinement
        w = p[lo:hi]
        return float(((np.arange(lo, hi) + 0.5) * w).sum() / w.sum() * self.bw)
