"""Learning the motion model from calibration drives (step 3).

On a real robot the ground truth would come from a motion-capture system or a
surveyed test track; in simulation it is free. The robot drives random piecewise-
constant wheel commands (straights, spins, arcs, forwards and backwards) on an open
floor, and every tick is logged as (encoder readings) -> (true body-frame increment).
"""
from __future__ import annotations

import numpy as np

from ..estimation import LearnedOdometry, LinearOdometry, body_increment
from ..robot import P3DX, P3DXParams
from .mlp import MLPRegressor

DT = 0.1


def calibration_drives(params: P3DXParams, n_drives=200, ticks=300, v_max=300.0, seed=0):
    """Returns E (N, 2) encoder speeds [eL, eR] in mm/s and INC (N, 3) true increments."""
    rng = np.random.default_rng(seed)
    E, INC = [], []
    for _ in range(n_drives):
        robot = P3DX(params=params, rng=rng)
        robot.reset(0, 0, rng.uniform(-np.pi, np.pi))
        t = 0
        while t < ticks:
            mode = rng.choice(["straight", "spin", "arc"])
            if mode == "straight":
                cmd = np.repeat(rng.uniform(-v_max, v_max), 2)
            elif mode == "spin":
                w = rng.uniform(30, v_max) * rng.choice([-1, 1])
                cmd = np.array([-w, w])
            else:
                cmd = rng.uniform(-v_max, v_max, 2)
            for _ in range(int(rng.integers(5, 30))):
                p0 = robot.pose
                robot.step(*cmd, DT)
                E.append(robot.last_encoder)
                INC.append(body_increment(p0, robot.pose))
                t += 1
    return np.array(E), np.array(INC)


def fit_linear(E, INC, dt=DT) -> LinearOdometry:
    """Least squares for A in [v, w] = A @ [eL, eR] (no intercept)."""
    vw = np.column_stack([INC[:, 0] / dt, INC[:, 2] / dt])
    A_T, *_ = np.linalg.lstsq(E, vw, rcond=None)
    return LinearOdometry(A_T.T)


def model_increments(model, E, dt=DT):
    return np.array([model.increment(eL, eR, dt) for eL, eR in E])


def fit_learned(E, INC, linear: LinearOdometry, E_val=None, INC_val=None, dt=DT, epochs=40, seed=0):
    """Train an MLP on what the linear calibration gets wrong. Its output layer starts
    near zero, so before training the learned model equals the linear one."""
    R = INC - model_increments(linear, E, dt)
    R_val = None if E_val is None else INC_val - model_increments(linear, E_val, dt)
    nn = MLPRegressor(2, 3, hidden=(32, 32), seed=seed, out_init_scale=0.01)
    hist = nn.fit(E, R, epochs=epochs, X_val=E_val, Y_val=R_val, seed=seed)
    return LearnedOdometry(linear, nn), hist


def residual_std(model, E, INC, dt=DT):
    """Per-tick RMS error of a motion model (bias included) in the body frame; MCL uses
    it as that model's motion noise."""
    err = INC - model_increments(model, E, dt)
    return np.sqrt(np.mean(err ** 2, axis=0))


def save_models(path, linear: LinearOdometry, learned: LearnedOdometry, noise: dict):
    np.savez(path, A=linear.A, **learned.residual.state("nn_"),
             **{f"noise_{k}": v for k, v in noise.items()})


def load_models(path):
    z = np.load(path)
    linear = LinearOdometry(z["A"])
    learned = LearnedOdometry(linear, MLPRegressor.from_state(z, "nn_"))
    noise = {k[6:]: z[k] for k in z.files if k.startswith("noise_")}
    return linear, learned, noise
