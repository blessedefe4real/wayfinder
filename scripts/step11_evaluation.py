"""Step 11 evaluation on NEW held-out runs 700-719 (design frozen before this run;
development used runs 100-105). Full missions with lidar SLAM: does the lidar make
map-free missions work, including with unseen wheels?

Stacks: v0.7 (given the map), v0.8 sonar SLAM, v0.8 + the progress watchdog alone,
v1.1 lidar SLAM (lab motion model) and v1.1 from raw odometry. Writes
results/step11_evaluation.json and a figure (resumable cache).
"""
import json
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np  # noqa: E402

from wayfinder.mission import (WAYFINDER_V7_RAW, WAYFINDER_V8, WAYFINDER_V8_WD, WAYFINDER_V11,  # noqa: E402
                               WAYFINDER_V11_RAW, run_mission)
from wayfinder.plotting import AQUA, BLUE, INK, MAGENTA, ORANGE, YELLOW, plt, style  # noqa: E402

HELD_OUT = range(700, 720)
STACKS = [WAYFINDER_V7_RAW, WAYFINDER_V8, WAYFINDER_V8_WD, WAYFINDER_V11, WAYFINDER_V11_RAW]
NAMES = ["v0.7 given the map", "v0.8 sonar SLAM", "v0.8 sonar SLAM + watchdog", "v1.1 lidar SLAM",
         "v1.1 lidar SLAM, raw odometry"]
COLORS = dict(zip(NAMES, [YELLOW, AQUA, MAGENTA, BLUE, ORANGE]))
SCENARIOS = {
    "Report conditions": dict(floor="default", lighting_strength=0.0, distractors=False, obstacles=False),
    "Hard mission": {},
    "Hard mission, unseen wheels": dict(perturb={"enc_scale": (0.997, 1.003), "scrub": 0.035}),
}
CACHE = "results/step11_cache.json"


def jobs():
    return [(scen, i, s) for scen in SCENARIOS for i in range(len(STACKS)) for s in HELD_OUT]


def run(job):
    scen, i, seed = job
    r = run_mission(STACKS[i], seed, **SCENARIOS[scen])
    return "|".join(map(str, job)), {"success": r.success, "collided": r.collided, "route_done": r.route_done,
                                     "aborted": r.aborted, "true_error_at_n5_mm": r.true_error_at_n5,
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
            }
    json.dump({"summary": summary, "held_out_runs": list(HELD_OUT)}, open("results/step11_evaluation.json", "w"),
              indent=1)
    for scen, by in summary.items():
        for name, v in by.items():
            print(f"{scen:30s} {name:46s} {v}")
    figure(summary)


def figure(summary):
    style()
    scens = list(SCENARIOS)
    fig, ax = plt.subplots(figsize=(11, 6.4))
    y = np.arange(len(scens))
    h = 0.16
    for k, name in enumerate(NAMES):
        vals = [100 * summary[sc][name]["mission_success"] for sc in scens]
        cols = [summary[sc][name]["collisions"] for sc in scens]
        bars = ax.barh(y + (k - 2) * h * 1.08, vals, height=h, color=COLORS[name], label=name)
        for b, v, c in zip(bars, vals, cols):
            ax.text(v + 1, b.get_y() + b.get_height() / 2,
                    f"{v:.0f}%" + (f"  ({c} collision{'s' if c != 1 else ''})" if c else ""),
                    va="center", fontsize=7.5, color=INK)
    ax.set_yticks(y); ax.set_yticklabels(scens); ax.invert_yaxis()
    ax.set_xlim(0, 135); ax.set_xticks(range(0, 101, 20)); ax.grid(axis="y", visible=False)
    ax.set_xlabel("missions completed, % of 20 held-out runs (700-719)")
    ax.set_title("Step 11: full missions with lidar SLAM, held-out runs 700-719 (collisions in brackets)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, fontsize=8.5)
    fig.tight_layout()
    fig.savefig("results/step11_evaluation.png", dpi=150)


if __name__ == "__main__":
    if "--plot-only" in sys.argv:
        figure(json.load(open("results/step11_evaluation.json"))["summary"])
    else:
        main()
