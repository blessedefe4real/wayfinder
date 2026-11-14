"""Step 7: did the robot learn its own wheels?

For each robot (wheels as calibrated in the lab, and wheels it was never calibrated
for), on held-out runs 300-309:
  1. learning drive: one hard mission with self-calibration on (starting from the lab
     model, or from raw uncalibrated odometry)
  2. test drive: a DIFFERENT drive with the same wheels (the report route, seed + 1000),
     dead-reckoned with no sonar and no map, using raw odometry, the lab model, and the
     two self-calibrated models frozen at the end of their learning drive
  3. parameter recovery (raw start, where the true values follow from the physics):
     k_b = (s_L - s_R) / axle   (heading drift per mm from unequal wheels)
     k_s = -scrub_coeff         (turn-rate dependent scrub)

Writes results/step7_calibration.json and results/step7_calibration.png.
"""
import json
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np  # noqa: E402

from wayfinder import mission as M  # noqa: E402
from wayfinder.estimation import OdometryEstimator, RawOdometry  # noqa: E402
from wayfinder.experiments import replay, run_route_with_estimator  # noqa: E402
from wayfinder.ml.online_calibration import OnlineCalibrator, SelfCalibratedOdometry  # noqa: E402
from wayfinder.ml.odometry_learning import load_models  # noqa: E402
from wayfinder.plotting import AQUA, BLUE, INK, ORANGE, YELLOW, plt, style  # noqa: E402
from wayfinder.robot import realistic_floor  # noqa: E402

SEEDS = range(300, 310)
WHEELS = {
    "Wheels as calibrated": {},
    "Unseen wheels": {"enc_scale": (0.997, 1.003), "scrub": 0.035},
}
AXLE = 330.0


def true_params(w):
    p = realistic_floor()
    sL, sR = w.get("enc_scale", (p.enc_scale_left, p.enc_scale_right))
    return {"k_b": (sL - sR) / AXLE, "k_s": -w.get("scrub", p.scrub_coeff)}


def learn(cfg, seed, wheels):
    holder = {}
    orig = M.MissionController.step

    def st(self, obs):
        c = orig(self, obs)
        holder["c"] = self
        return c

    M.MissionController.step = st
    r = M.run_mission(cfg, seed, perturb=dict(wheels))
    M.MissionController.step = orig
    cal = holder["c"].calib
    return r, cal


def job(args):
    wname, seed = args
    w = WHEELS[wname]
    _, lab, _ = load_models("models/odometry_realistic.npz")
    _, cal_lab = learn(M.WAYFINDER_V7, seed, w)
    r_raw, cal_raw = learn(M.WAYFINDER_V7_RAW, seed, w)
    params = realistic_floor()
    if "enc_scale" in w:
        params.enc_scale_left, params.enc_scale_right = w["enc_scale"]
    if "scrub" in w:
        params.scrub_coeff = w["scrub"]
    log = run_route_with_estimator(seed + 1000, OdometryEstimator(RawOdometry()), params=params).log

    def frozen(base, cal):
        c = OnlineCalibrator()
        c.beta, c.kv = cal.beta.copy(), cal.kv
        return SelfCalibratedOdometry(base, c)

    models = {"Raw odometry": RawOdometry(), "Lab-calibrated": lab,
              "Self-calibrated from lab": frozen(lab, cal_lab),
              "Self-calibrated from raw": frozen(RawOdometry(), cal_raw)}
    end = {k: float(replay(log, OdometryEstimator(m))[-1]) for k, m in models.items()}
    return wname, seed, end, cal_raw.params, cal_raw.updates_rot, cal_lab.updates_rot


def main():
    os.makedirs("results", exist_ok=True)
    with Pool(os.cpu_count() or 2) as p:
        out = p.map(job, [(w, s) for w in WHEELS for s in SEEDS], chunksize=1)
    res = {}
    for wname, seed, end, praw, n_raw, n_lab in out:
        d = res.setdefault(wname, {"end_error_mm": {}, "learned_from_raw": [], "updates": []})
        for k, v in end.items():
            d["end_error_mm"].setdefault(k, []).append(v)
        d["learned_from_raw"].append(praw)
        d["updates"].append((n_raw, n_lab))
    summary = {}
    for wname, d in res.items():
        t = true_params(WHEELS[wname])
        summary[wname] = {
            "dead_reckoning_end_error_mean_mm": {k: float(np.mean(v)) for k, v in d["end_error_mm"].items()},
            "dead_reckoning_end_error_median_mm": {k: float(np.median(v)) for k, v in d["end_error_mm"].items()},
            "true_params_vs_raw": t,
            "learned_from_raw_mean": {k: float(np.mean([p[k] for p in d["learned_from_raw"]]))
                                      for k in ("k_w", "k_s", "k_b", "k_v")},
            "learned_from_raw_sd": {k: float(np.std([p[k] for p in d["learned_from_raw"]]))
                                    for k in ("k_w", "k_s", "k_b", "k_v")},
            "calibration_windows_per_mission_mean": float(np.mean([u[0] for u in d["updates"]])),
        }
    json.dump({"seeds": list(SEEDS), "summary": summary, "runs": res}, open("results/step7_calibration.json", "w"),
              indent=1)
    print(json.dumps(summary, indent=1))
    figure(summary)


def figure(summary):
    style()
    names = ["Raw odometry", "Lab-calibrated", "Self-calibrated from raw", "Self-calibrated from lab"]
    colors = [BLUE, ORANGE, AQUA, YELLOW]
    fig, axes = plt.subplots(1, len(summary), figsize=(12, 3.6), sharey=True)
    for ax, (wname, s) in zip(axes, summary.items()):
        vals = [s["dead_reckoning_end_error_median_mm"][n] for n in names]
        bars = ax.barh(names, vals, color=colors, height=0.55)
        for b, v in zip(bars, vals):
            ax.text(v + max(vals) * 0.02, b.get_y() + b.get_height() / 2, f"{v:.0f} mm", va="center",
                    fontsize=8.5, color=INK)
        ax.set_xlim(0, max(vals) * 1.25); ax.set_title(wname); ax.grid(axis="y", visible=False)
        ax.set_xlabel("dead-reckoning error at the end of a new 13 m drive (median of 10)")
    axes[0].invert_yaxis()
    fig.suptitle("After one mission of self-calibration: how well does the robot know its own wheels?", fontsize=10)
    fig.tight_layout()
    fig.savefig("results/step7_calibration.png", dpi=150)


if __name__ == "__main__":
    main()
