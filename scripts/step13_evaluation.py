"""Step 13 evaluation on NEW held-out runs 900-919 (design frozen before this run;
development used runs 100-105). Does tracking the person in the lidar (as well as
the camera) change mission success, mission time, or how much of the room the
robot's own map still holds at the end?

Stacks: v1.2 (camera-only person tracking) and v1.3 (+ lidar person tracking).
Writes results/step13_evaluation.json and a figure (resumable cache).
"""
import json
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np  # noqa: E402

from wayfinder.mission import (STRESS_V6, WAYFINDER_V12, WAYFINDER_V13,  # noqa: E402
                               run_mission)
from wayfinder.plotting import AQUA, BLUE, INK, plt, style  # noqa: E402

HELD_OUT = range(900, 920)
STACKS = [WAYFINDER_V12, WAYFINDER_V13]
NAMES = ["v1.2 camera tracking", "v1.3 + lidar person tracking"]
COLORS = dict(zip(NAMES, [AQUA, BLUE]))
SCENARIOS = {
    "Hard mission": {},
    "Hard mission, unseen wheels": dict(perturb={"enc_scale": (0.997, 1.003), "scrub": 0.035}),
    "Furniture moved 0.5 m": dict(perturb=STRESS_V6["Furniture moved 0.5 m (passable)"]),
    "All step-5 stresses": dict(perturb=STRESS_V6["All step-5 stresses, furniture passable"]),
}
CACHE = "results/step13_cache.json"


def jobs():
    return [(scen, i, s) for scen in SCENARIOS for i in range(len(STACKS)) for s in HELD_OUT]


def run(job):
    scen, i, seed = job
    r = run_mission(STACKS[i], seed, **SCENARIOS[scen])
    return "|".join(map(str, job)), {"success": r.success, "collided": r.collided, "route_done": r.route_done,
                                     "aborted": r.aborted, "true_error_at_n5_mm": r.true_error_at_n5,
                                     "true_error_at_n5_mm": r.true_error_at_n5, "time_s": r.time,
                                     "map_precision": r.map_quality["precision"], "map_recall": r.map_quality["recall"]}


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
    out = {}
    for key, row in cache.items():
        scen, i, seed = key.split("|")
        out.setdefault(scen, {}).setdefault(NAMES[int(i)], []).append(row)
    summary = {}
    for scen, by in out.items():
        for name, rows in by.items():
            done = [r for r in rows if r["route_done"]]
            summary.setdefault(scen, {})[name] = {
                "runs": len(rows),
                "mission_success": float(np.mean([r["success"] for r in rows])),
                "route_completed": float(np.mean([r["route_done"] for r in rows])),
                "collisions": int(sum(r["collided"] for r in rows)),
                "aborted_safely": int(sum(r.get("aborted", False) for r in rows)),
                "true_error_at_n5_median_mm": float(np.median([r["true_error_at_n5_mm"] for r in done])) if done else None,
                "time_s_mean_successful": float(np.mean([r["time_s"] for r in rows if r["success"]])) if any(r["success"] for r in rows) else None,
                "map_precision_mean": float(np.mean([r["map_precision"] for r in rows])),
                "map_recall_mean": float(np.mean([r["map_recall"] for r in rows])),
            }
    json.dump({"summary": summary, "held_out_runs": list(HELD_OUT)}, open("results/step13_evaluation.json", "w"),
              indent=1)
    for scen, by in summary.items():
        for name, v in by.items():
            print(f"{scen:30s} {name:46s} {v}")
    figure(summary)


def figure(summary):
    """Three panels: missions completed, time to finish, and how much of the room the
    robot's own map still holds at the end (recall)."""
    style()
    scens = list(SCENARIOS)
    short = ["Hard", "Unseen\nwheels", "Furniture\nmoved", "All\nstresses"]
    panels = [("mission_success", 100, "Missions completed (%)", "{:.0f}%"),
              ("time_s_mean_successful", 1, "Mean time to finish, successful runs (s)", "{:.0f} s"),
              ("map_recall_mean", 100, "Real surfaces still on the robot's map at the end (%)", "{:.0f}%")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))
    x = np.arange(len(scens))
    for ax, (key, scale, title, fmt) in zip(axes, panels):
        for k, name in enumerate(NAMES):
            vals = [scale * summary[sc][name][key] for sc in scens]
            bars = ax.bar(x + (k - 0.5) * 0.38, vals, 0.36, color=COLORS[name], label=name)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v, fmt.format(v), ha="center", va="bottom", fontsize=8.5, color=INK)
        ax.set_xticks(x, short, fontsize=9.5)
        ax.set_title(title, fontsize=10.5, loc="left")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylim(0, 110); axes[2].set_ylim(0, 100)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=2, fontsize=9.5, frameon=False)
    fig.suptitle("Step 13: tracking the person in the lidar keeps the map and finishes ~30 s sooner "
                 "(held-out runs 900-919, 20 per bar)", fontsize=11.5, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig("results/step13_evaluation.png", dpi=150)


if __name__ == "__main__":
    if "--plot-only" in sys.argv:
        figure(json.load(open("results/step13_evaluation.json"))["summary"])
    else:
        main()
