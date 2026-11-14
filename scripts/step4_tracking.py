"""Step 4 evaluation: colour thresholding (the report) vs the CNN detector, then
closed-loop tracking of the report's phase 2 with four controllers.

1. Tune the colour detector on clean frames (studio light, no look-alikes), as one
   would in the lab: grid over hue tolerance, min saturation, min value.
2. Detection benchmark on 4 x 1000 unseen frames: {studio, varied} lighting x
   {no, some} red/pink furniture.
3. Closed loop: person carries the card n5 -> n6 (report route) or along a dog-leg
   (turning route), clean or hard (look-alikes + varied light); 10 runs each.

Writes results/step4_tracking.json and figures. Needs models/target_cnn.npz
(scripts/train_target_cnn.py).
"""
import itertools
import json
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np  # noqa: E402

from wayfinder.ml.cnn import N_COLS, CNNDetector, TargetCNN  # noqa: E402
from wayfinder.plotting import AQUA, BLUE, INK, MUTED, ORANGE, YELLOW, draw_world, plt, style  # noqa: E402
from wayfinder.vision.colour_detector import ColourThresholdDetector  # noqa: E402
from wayfinder.vision.dataset import make_dataset  # noqa: E402
from wayfinder.vision.render import W  # noqa: E402
from wayfinder.vision.tracking import (DISTRACTORS, ROUTES, KalmanController, ThirdsController,  # noqa: E402
                                       run_vision_tracking, scenario_world)

CONDITIONS = {  # name: (lighting_strength, distractor_p)
    "Studio light, no look-alikes": (0.0, 0.0),
    "Varied light, no look-alikes": (1.0, 0.0),
    "Studio light, look-alikes": (0.0, 0.5),
    "Varied light, look-alikes": (1.0, 0.5),
}
CONTROLLERS = ["Colour + eq. 5 (report)", "Colour + Kalman", "CNN + eq. 5", "CNN + Kalman"]
COLORS = dict(zip(CONTROLLERS, [BLUE, ORANGE, AQUA, YELLOW]))
SEEDS = range(10)
_COLOUR = {}


def third(xc):
    """eq. 5's decision for a blob centre: 0 left, 1 centre, 2 right, 3 nothing."""
    if xc is None or not np.isfinite(xc):
        return 3
    return 0 if xc < W / 3 else (2 if xc > 2 * W / 3 else 1)


def detection_metrics(pred, xc_true):
    vis = np.isfinite(xc_true)
    det = np.array([p is not None for p in pred])
    tp = det & vis
    err = np.array([abs(p - x) for p, x, t in zip(pred, xc_true, tp) if t])
    dec = np.mean([third(p) == third(x) for p, x in zip(pred, xc_true)])
    return {
        "eq5_decision_accuracy": float(dec),
        "recall": float(tp.sum() / max(vis.sum(), 1)),
        "false_alarm_rate": float((det & ~vis).sum() / max((~vis).sum(), 1)),
        "median_xc_error_px": float(np.median(err)) if len(err) else None,
        "wrong_place_rate": float((err > 6).sum() / max(tp.sum(), 1)) if len(err) else None,
    }


def tune_colour():
    X, _, xc = make_dataset(1500, seed=12, lighting_strength=0.0, distractor_p=0.0)
    best = None
    for ht, s, v in itertools.product([0.02, 0.03, 0.04, 0.06], [0.4, 0.55, 0.7], [0.3, 0.45, 0.6]):
        d = ColourThresholdDetector(ht, s, v)
        acc = detection_metrics([d.detect(x) for x in X], xc)["eq5_decision_accuracy"]
        if best is None or acc > best[0]:
            best = (acc, ht, s, v)
    return {"hue_tol": best[1], "s_min": best[2], "v_min": best[3], "clean_decision_accuracy": best[0]}


def make_controller(name):
    det = (ColourThresholdDetector(**_COLOUR["params"]) if name.startswith("Colour")
           else CNNDetector(TargetCNN.load("models/target_cnn.npz")))
    return (KalmanController if "Kalman" in name else ThirdsController)(det)


def _episode(args):
    name, route, hard, seed, colour = args
    _COLOUR["params"] = colour
    r = run_vision_tracking(make_controller(name), seed, route=route, distractors=hard,
                            lighting_strength=1.0 if hard else 0.0, max_time=200.0)
    keep = seed == 0
    return name, route, hard, seed, {
        "success": r.success, "collided": r.collided, "time": r.time,
        "detected_frac": r.detected_frac, "wrong_frac": r.wrong_frac,
    }, (r.path, r.person_path) if keep else None


def main():
    os.makedirs("results", exist_ok=True)
    workers = os.cpu_count() or 2
    colour = tune_colour()
    print("colour detector tuned on clean frames:", colour, flush=True)
    _COLOUR["params"] = {k: colour[k] for k in ("hue_tol", "s_min", "v_min")}
    cnn = CNNDetector(TargetCNN.load("models/target_cnn.npz"))
    col = ColourThresholdDetector(**_COLOUR["params"])

    detection, examples = {}, {}
    for i, (cond, (ls, dp)) in enumerate(CONDITIONS.items()):
        X, y, xc = make_dataset(1000, seed=20 + i, lighting_strength=ls, distractor_p=dp)
        probs = cnn.cnn.predict_proba(X)
        p_cnn = [cnn.detect(None, p) for p in probs]
        p_col = [col.detect(x) for x in X]
        detection[cond] = {"Colour threshold (report)": detection_metrics(p_col, xc),
                           "CNN": detection_metrics(p_cnn, xc)}
        examples[cond] = (X[:40], xc[:40], p_col[:40], p_cnn[:40])
        print(cond, json.dumps(detection[cond]), flush=True)

    jobs = [(n, route, hard, s, _COLOUR["params"]) for route in ROUTES for hard in (False, True)
            for n in CONTROLLERS for s in SEEDS]
    with Pool(workers) as p:
        out = p.map(_episode, jobs, chunksize=1)
    closed, paths = {}, {}
    for name, route, hard, seed, row, pp in out:
        key = f"{route} route, {'hard' if hard else 'clean'}"
        closed.setdefault(key, {}).setdefault(name, []).append(row)
        if pp is not None:
            paths[(key, name)] = pp
    summary = {k: {n: {"success_rate": float(np.mean([r["success"] for r in rows])),
                       "collisions": int(sum(r["collided"] for r in rows)),
                       "mean_time_success_s": (float(np.mean([r["time"] for r in rows if r["success"]]))
                                               if any(r["success"] for r in rows) else None),
                       "wrong_detection_frac": float(np.mean([r["wrong_frac"] for r in rows]))}
                   for n, rows in v.items()} for k, v in closed.items()}
    with open("results/step4_tracking.json", "w") as f:
        json.dump({"colour_detector": colour, "detection": detection,
                   "closed_loop": summary, "closed_loop_runs": closed}, f, indent=1)
    print(json.dumps(summary, indent=1))
    figures(detection, summary, examples, paths)


def figures(detection, summary, examples, paths):
    style()
    # (a) detection: eq. 5 decision accuracy per condition
    conds = list(CONDITIONS)
    fig, ax = plt.subplots(figsize=(10, 3.8))
    y = np.arange(len(conds))
    for k, (det, c) in enumerate([("Colour threshold (report)", BLUE), ("CNN", AQUA)]):
        vals = [100 * detection[cd][det]["eq5_decision_accuracy"] for cd in conds]
        bars = ax.barh(y + (k - 0.5) * 0.36, vals, height=0.34, color=c, label=det)
        for b, v in zip(bars, vals):
            ax.text(v + 1, b.get_y() + b.get_height() / 2, f"{v:.0f}%", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(y); ax.set_yticklabels(conds); ax.invert_yaxis()
    ax.set_xlim(0, 110); ax.grid(axis="y", visible=False)
    ax.set_xlabel("frames where the detector leads eq. 5 to the right decision (left / centre / right / none), %")
    ax.set_title("Detection on 1,000 unseen frames per condition")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=8.5)
    fig.tight_layout()
    fig.savefig("results/step4_detection.png", dpi=150)

    # (b) closed-loop success
    keys = list(summary)
    fig, axes = plt.subplots(1, len(keys), figsize=(4.2 * len(keys), 3.6), sharey=True)
    for ax, k in zip(axes, keys):
        vals = [100 * summary[k][n]["success_rate"] for n in CONTROLLERS]
        bars = ax.barh(CONTROLLERS, vals, color=[COLORS[n] for n in CONTROLLERS], height=0.55)
        for b, v in zip(bars, vals):
            ax.text(v + 2, b.get_y() + b.get_height() / 2, f"{v:.0f}%", va="center", fontsize=8.5, color=INK)
        ax.set_xlim(0, 118); ax.set_title(k.capitalize(), fontsize=10); ax.grid(axis="y", visible=False)
        ax.set_xlabel("runs that end stopped in front of the person, %")
    axes[0].invert_yaxis()
    fig.tight_layout()
    fig.savefig("results/step4_tracking_success.png", dpi=150)

    # (c) example frames from the hardest condition
    X, xc, pcol, pcnn = examples["Varied light, look-alikes"]
    pick = [i for i in range(len(X)) if np.isfinite(xc[i])][:4] + \
           [i for i in range(len(X)) if not np.isfinite(xc[i]) and pcol[i] is not None][:2]
    fig, axes = plt.subplots(1, len(pick), figsize=(2.3 * len(pick), 2.2))
    for ax, i in zip(axes, pick):
        ax.imshow(X[i], interpolation="nearest")
        if np.isfinite(xc[i]):
            ax.axvline(xc[i] - 0.5, color="white", lw=1.2, ls=":")
        if pcol[i] is not None:
            ax.plot(pcol[i] - 0.5, 4, "v", color=BLUE, ms=8, mec="white", mew=0.8)
        if pcnn[i] is not None:
            ax.plot(pcnn[i] - 0.5, 43, "^", color=AQUA, ms=8, mec="white", mew=0.8)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Varied light + look-alikes.  ··· true card   ▼ colour threshold   ▲ CNN   "
                 "(no marker = 'nothing there')", fontsize=8.5, color=INK)
    fig.tight_layout()
    fig.savefig("results/step4_example_frames.png", dpi=150)

    # (d) paths: hard, report route, report pipeline vs CNN + Kalman
    k = "report route, hard"
    fig, ax = plt.subplots(figsize=(7, 5))
    world = scenario_world(True)
    draw_world(ax, world)
    for x, yy, r in DISTRACTORS:
        ax.add_patch(plt.Circle((x, yy), r, color="#e34948", lw=0, alpha=0.85))
    pr = paths[(k, CONTROLLERS[3])][1]          # the full walk (the person waits for a lost robot)
    ax.plot(*pr.T, color=MUTED, lw=2.5, ls=":", label="person carrying the card")
    ax.plot(*ROUTES["report"][0], "o", color=INK, ms=7)
    ax.annotate("n5 (start)", ROUTES["report"][0], xytext=(8, -4), textcoords="offset points", fontsize=8)
    ax.plot(*ROUTES["report"][-1], "s", color=INK, ms=7)
    ax.annotate("n6", ROUTES["report"][-1], xytext=(8, 4), textcoords="offset points", fontsize=8)
    for n in (CONTROLLERS[0], CONTROLLERS[3]):
        ax.plot(*paths[(k, n)][0].T, color=COLORS[n], lw=1.8, label=n)
    ax.set_xlim(-4900, 300); ax.set_ylim(-4300, 900)
    ax.set_title("Report route, look-alikes (red) + varied light, run 0", fontsize=10)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.03), ncol=3, fontsize=8)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    fig.tight_layout()
    fig.savefig("results/step4_paths.png", dpi=150)


if __name__ == "__main__":
    main()
