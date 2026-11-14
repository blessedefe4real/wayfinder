"""Step 7 evaluation on NEW held-out runs 300-319 (design frozen at the commit that adds
this script; all step-7 development used runs 100-109). v0.6 vs v0.7 (self-calibrating,
starting from the lab-calibrated model) vs v0.7 starting from raw, uncalibrated
odometry - no lab calibration at all.

Writes results/step7_evaluation.json and a figure. Resumable (results/step7_cache.json).
"""
import json
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np  # noqa: E402

from wayfinder.mission import (STRESS_V6, WAYFINDER_V6, WAYFINDER_V7, WAYFINDER_V7_RAW, run_mission)  # noqa: E402
from wayfinder.plotting import AQUA, BLUE, INK, ORANGE, YELLOW, plt, style  # noqa: E402

HELD_OUT = range(300, 320)
STACKS = [WAYFINDER_V6, WAYFINDER_V7, WAYFINDER_V7_RAW]
NAMES = ["v0.6 (step 6)", "v0.7 (self-calibrating)", "v0.7 from uncalibrated odometry"]
COLORS = dict(zip(NAMES, [YELLOW, AQUA, ORANGE]))
SCENARIOS = {**STRESS_V6, "Unseen wheels only": {"enc_scale": (0.997, 1.003), "scrub": 0.035}}
REPORT_CONDITIONS = dict(floor="default", lighting_strength=0.0, distractors=False, obstacles=False)
CACHE = "results/step7_cache.json"


def jobs():
    out = []
    for scen in SCENARIOS:
        out += [("held_out", scen, i, s) for i in range(len(STACKS)) for s in HELD_OUT]
    return out


def run(job):
    split, scen, i, seed = job
    r = run_mission(STACKS[i], seed, perturb=SCENARIOS[scen])
    return "|".join(map(str, job)), {
        "success": r.success, "collided": r.collided, "route_done": r.route_done,
        "true_error_at_n5_mm": r.true_error_at_n5, "time_s": r.time}


def main():
    os.makedirs("results", exist_ok=True)
    cache = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
    todo = [j for j in jobs() if "|".join(map(str, j)) not in cache]
    print(f"{len(todo)} missions to run ({len(cache)} cached)", flush=True)
    with Pool(os.cpu_count() or 2) as p:
        for n, (key, row) in enumerate(p.imap_unordered(run, todo, chunksize=1)):
            cache[key] = row
            if n % 10 == 0:
                json.dump(cache, open(CACHE, "w"))
                print(f"  {n + 1}/{len(todo)}", flush=True)
    json.dump(cache, open(CACHE, "w"))
    summary = {}
    for key, row in cache.items():
        split, scen, i, seed = key.split("|")
        summary.setdefault(split, {}).setdefault(scen, {}).setdefault(NAMES[int(i)], []).append(row)
    out = {}
    for split, d in summary.items():
        for scen, by in d.items():
            for name, rows in by.items():
                done = [r for r in rows if r["route_done"]]
                out.setdefault(split, {}).setdefault(scen, {})[name] = {
                    "runs": len(rows),
                    "mission_success": float(np.mean([r["success"] for r in rows])),
                    "collisions": int(sum(r["collided"] for r in rows)),
                    "true_error_at_n5_mean_mm": float(np.mean([r["true_error_at_n5_mm"] for r in done])) if done else None,
                }
    json.dump({"summary": out, "held_out_runs": list(HELD_OUT)}, open("results/step7_evaluation.json", "w"), indent=1)
    for split, d in out.items():
        for scen, by in d.items():
            for name, v in by.items():
                print(f"{split:10s} {scen:42s} {name:22s} {v}")
    figure(out)


def figure(out):
    style()
    scens = list(SCENARIOS)
    fig, ax = plt.subplots(figsize=(11, 5.2))
    y = np.arange(len(scens))
    h = 0.25
    for k, name in enumerate(NAMES):
        vals = [100 * out["held_out"][sc][name]["mission_success"] for sc in scens]
        cols = [out["held_out"][sc][name]["collisions"] for sc in scens]
        bars = ax.barh(y + (k - 1) * h * 1.1, vals, height=h, color=COLORS[name], label=name)
        for b, v, c in zip(bars, vals, cols):
            ax.text(v + 1, b.get_y() + b.get_height() / 2,
                    f"{v:.0f}%" + (f"  ({c} collision{'s' if c != 1 else ''})" if c else ""),
                    va="center", fontsize=7.5, color=INK)
    ax.set_yticks(y); ax.set_yticklabels(scens); ax.invert_yaxis()
    ax.set_xlim(0, 135); ax.set_xticks(range(0, 101, 20)); ax.grid(axis="y", visible=False)
    ax.set_xlabel("missions completed, % of 20 held-out runs (300-319)")
    ax.set_title("Step 7: self-calibration on held-out runs")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, fontsize=8.5)
    fig.tight_layout()
    fig.savefig("results/step7_evaluation.png", dpi=150)


if __name__ == "__main__":
    if "--plot-only" in sys.argv:
        figure(json.load(open("results/step7_evaluation.json"))["summary"])
    else:
        main()
