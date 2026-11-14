"""Step 3: learned odometry + Monte Carlo Localisation on the report's route.

For each floor model (default, realistic):
  1. calibration drives with ground truth -> fit linear calibration and learned model
     (models/odometry_<floor>.npz)
  2. closed loop: drive origin -> n1..n5 ten times (seeds 0-9) with each estimator in
     charge, and measure how far from n5 the robot REALLY is when it believes it arrived
  3. offline replay on the raw-odometry logs: estimate error along the whole route,
     including a "sonar blackout" over the last 40% of the drive (featureless or
     unmapped area), where only the motion model can keep MCL on track

Settings (NN weight decay 1e-3, 600 calibration drives, MCL noise) were chosen on
tuning seeds 100-105; the test seeds 0-9 were not used for any choice.
Writes results/step3_localisation.json and figures.
"""
import json
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np  # noqa: E402

from wayfinder.estimation import MCL, LearnedOdometry, OdometryEstimator, RawOdometry  # noqa: E402
from wayfinder.experiments import run_route_with_estimator  # noqa: E402
from wayfinder.ml.mlp import MLPRegressor  # noqa: E402
from wayfinder.ml.odometry_learning import (calibration_drives, fit_linear, load_models,  # noqa: E402
                                            model_increments, residual_std, save_models)
from wayfinder.plotting import (AQUA, BLUE, INK, MAGENTA, MUTED, ORANGE, YELLOW, draw_world,  # noqa: E402
                                plt, style)
from wayfinder.robot import P3DXParams, Pose, realistic_floor  # noqa: E402
from wayfinder.world import REPORT_NODES, report_map  # noqa: E402

FLOORS = {"default": P3DXParams(), "realistic": realistic_floor()}
TEST_SEEDS = range(10)
ESTIMATORS = ["Raw odometry", "Linear calibration", "Learned odometry",
              "MCL + raw odometry", "MCL + learned odometry"]
COLORS = dict(zip(ESTIMATORS, [BLUE, ORANGE, AQUA, YELLOW, MAGENTA]))
NOISE_FLOOR = np.array([1.0, 1.0, 0.002])   # mm, mm, rad per tick
BLACKOUT_FROM = 0.6                          # fraction of the drive


# -------------------------------------------------------------- 1. learning
def learn(floor):
    P = FLOORS[floor]
    E, INC = calibration_drives(P, n_drives=600, seed=0)
    Ev, INCv = calibration_drives(P, n_drives=60, seed=1)
    lin = fit_linear(E, INC)
    nn = MLPRegressor(2, 3, hidden=(32, 32), seed=0, out_init_scale=0.01)
    hist = nn.fit(E, INC - model_increments(lin, E), epochs=30, weight_decay=1e-3,
                  X_val=Ev, Y_val=INCv - model_increments(lin, Ev))
    learned = LearnedOdometry(lin, nn)
    noise = {name: residual_std(m, Ev, INCv)
             for name, m in [("raw", RawOdometry()), ("linear", lin), ("learned", learned)]}
    save_models(f"models/odometry_{floor}.npz", lin, learned, noise)
    return {
        "calibration_ticks": int(len(E)), "validation_ticks": int(len(Ev)),
        "linear_A": lin.A.tolist(),
        "per_tick_rms_error_val": {k: v.tolist() for k, v in noise.items()},
        "nn_val_mse_first_last": [hist[0]["val_mse"], hist[-1]["val_mse"]],
    }


def make(name, floor, seed=0):
    lin, learned, noise = load_models(f"models/odometry_{floor}.npz")
    world = report_map()
    if name == "Raw odometry":
        return OdometryEstimator(RawOdometry())
    if name == "Linear calibration":
        return OdometryEstimator(lin)
    if name == "Learned odometry":
        return OdometryEstimator(learned)
    model, key = (RawOdometry(), "raw") if "raw" in name else (learned, "learned")
    return MCL(model, world, np.maximum(1.5 * noise[key], NOISE_FLOOR), seed=seed, name=name)


# ------------------------------------------------------------ 2. closed loop
def closed_loop(args):
    floor, name, seed = args
    r = run_route_with_estimator(seed, make(name, floor, seed), params=FLOORS[floor])
    return floor, name, seed, {"reached": r.reached, "collided": r.collided, "time": r.time,
                               "true_arrival_error_mm": float(r.true_arrival_error),
                               "mean_est_error_mm": float(r.est_error.mean()),
                               "est_error_at_arrival_mm": float(r.est_error[-1])}, \
        (r.path if seed == 0 else None)


# ---------------------------------------------------------------- 3. replay
def replay_job(args):
    floor, seed = args
    log = run_route_with_estimator(seed, OdometryEstimator(RawOdometry()), params=FLOORS[floor]).log
    T = len(log["enc"])
    out = {}
    for name in ESTIMATORS:
        for blackout in ([False, True] if name.startswith("MCL") else [False]):
            est = make(name, floor, seed)
            est.reset(Pose(0.0, 0.0, 0.0))
            err = np.empty(T)
            for i, ((eL, eR), s, (x, y, _)) in enumerate(zip(log["enc"], log["sonar"], log["true"])):
                if not (blackout and i >= BLACKOUT_FROM * T):
                    est.correct(s)
                est.predict(eL, eR, 0.1)
                e = est.pose
                err[i] = np.hypot(e.x - x, e.y - y)
            out[name + (" (sonar blackout)" if blackout else "")] = err
    return floor, seed, out


def main():
    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    workers = os.cpu_count() or 2
    with Pool(workers) as p:
        learning = dict(zip(FLOORS, p.map(learn, list(FLOORS))))
        cl = p.map(closed_loop, [(f, n, s) for f in FLOORS for n in ESTIMATORS for s in TEST_SEEDS])
        rp = p.map(replay_job, [(f, s) for f in FLOORS for s in TEST_SEEDS])

    closed = {f: {n: [] for n in ESTIMATORS} for f in FLOORS}
    paths = {f: {} for f in FLOORS}
    for f, n, s, row, path in cl:
        closed[f][n].append({"seed": s, **row})
        if path is not None:
            paths[f][n] = path
    replays = {f: {} for f in FLOORS}
    for f, s, out in rp:
        for k, err in out.items():
            replays[f].setdefault(k, []).append(err)

    summary = {}
    for f in FLOORS:
        summary[f] = {"closed_loop": {}, "replay": {}}
        for n in ESTIMATORS:
            rows = closed[f][n]
            e = [r["true_arrival_error_mm"] for r in rows]
            summary[f]["closed_loop"][n] = {
                "reached_n5": int(sum(r["reached"] for r in rows)),
                "collisions": int(sum(r["collided"] for r in rows)),
                "true_arrival_error_mean_mm": float(np.mean(e)),
                "true_arrival_error_max_mm": float(np.max(e)),
                # how wrong the robot's own belief is at that moment
                "belief_error_at_arrival_mean_mm": float(np.mean([r["est_error_at_arrival_mm"] for r in rows])),
                "mean_time_s": float(np.mean([r["time"] for r in rows])),
            }
        for k, errs in replays[f].items():
            summary[f]["replay"][k] = {
                "final_error_mean_mm": float(np.mean([e[-1] for e in errs])),
                "rms_error_mean_mm": float(np.mean([np.sqrt(np.mean(e ** 2)) for e in errs])),
                "max_error_mean_mm": float(np.mean([e.max() for e in errs])),
            }
    with open("results/step3_localisation.json", "w") as fh:
        json.dump({"learning": learning, "summary": summary,
                   "closed_loop_runs": closed}, fh, indent=1)
    print(json.dumps(summary, indent=1))
    figures(summary, replays, paths)


# ------------------------------------------------------------------ figures
def figures(summary, replays, paths):
    style()
    # (a) closed-loop arrival error, both floors
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
    for ax, f in zip(axes, FLOORS):
        vals = [summary[f]["closed_loop"][n]["true_arrival_error_mean_mm"] for n in ESTIMATORS]
        bars = ax.barh(ESTIMATORS, vals, color=[COLORS[n] for n in ESTIMATORS], height=0.55)
        for b, v in zip(bars, vals):
            ax.text(v + 8, b.get_y() + b.get_height() / 2, f"{v:.0f} mm", va="center", color=INK, fontsize=9)
        ax.axvline(100, color=MUTED, ls="--", lw=1)
        ax.set_title(f"{f.capitalize()} floor")
        ax.set_xlabel("true distance to n5 at 'arrival' (mm, mean of 10 runs)")
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, max(vals) * 1.25)
    axes[0].invert_yaxis()
    fig.suptitle("Closed loop: the robot stops when it believes it is within y_d = 100 mm of n5 (eq. 3). "
                 "Dashed line = 100 mm, the best any estimator can do.", fontsize=9, color=INK)
    fig.tight_layout()
    fig.savefig("results/step3_arrival_error.png", dpi=150)

    # (b) error along the route, realistic floor, seed 0
    f = "realistic"
    T = len(replays[f]["Raw odometry"][0])
    t = np.arange(T) * 0.1
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    for n in ESTIMATORS[:3]:
        axes[0].plot(t, replays[f][n][0], color=COLORS[n], label=n)
    axes[0].set_title("Dead reckoning (no map)")
    for n in ESTIMATORS[3:]:
        axes[1].plot(t, replays[f][n][0], color=COLORS[n], ls=":", lw=1.5, label=n)
        axes[1].plot(t, replays[f][n + " (sonar blackout)"][0], color=COLORS[n], label=n + ", sonar blackout")
    axes[1].axvspan(BLACKOUT_FROM * T * 0.1, T * 0.1, color="#e4e3dd", alpha=0.6, lw=0)
    axes[1].text(BLACKOUT_FROM * T * 0.1 + 1, axes[1].get_ylim()[1] * 0.92, "sonar blackout", color=MUTED, fontsize=8)
    axes[1].set_title("MCL with sonar on the known map")
    for ax in axes:
        ax.set_xlabel("time (s)"); ax.set_ylabel("|estimate − truth| (mm)")
        ax.legend(fontsize=8, loc="upper left")
    fig.suptitle("Realistic floor, run 0: same encoder and sonar data for every estimator", fontsize=10)
    fig.tight_layout()
    fig.savefig("results/step3_error_over_time.png", dpi=150)

    # (c) true paths in closed loop, realistic floor, run 0
    fig, ax = plt.subplots(figsize=(8, 5.2))
    draw_world(ax, report_map())
    for n in ["Raw odometry", "MCL + learned odometry"]:
        ax.plot(*paths[f][n].T, color=COLORS[n], lw=1.8, label=f"{n} in control (true path)")
    for k, (x, y) in enumerate(REPORT_NODES[:5]):
        ax.plot(x, y, "s", ms=8, color=INK)
        ax.annotate(f"n{k + 1}", (x, y), xytext=(6, 6), textcoords="offset points", fontsize=9)
    ax.set_title("Where the robot really drives (realistic floor, run 0)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=2, fontsize=8)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    fig.tight_layout()
    fig.savefig("results/step3_paths.png", dpi=150)


if __name__ == "__main__":
    main()
