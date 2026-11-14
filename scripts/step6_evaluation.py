"""Step 6 evaluation on HELD-OUT runs 200-219 (never used for any design choice; all
step-6 development used runs 100-109). Also re-runs step 5's own stress runs 0-9 for
continuity - those exposed the gaps, so they are labelled 'not held out'.

Writes results/step6_evaluation.json and figures. Resumable: finished jobs are cached
in results/step6_cache.json, so an interrupted run picks up where it stopped.
"""
import json
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np  # noqa: E402

from wayfinder.mission import (PERTURBATIONS, STRESS_V6, WAYFINDER, WAYFINDER_GUARD, WAYFINDER_MAP,  # noqa: E402
                               WAYFINDER_V6, run_mission)
from wayfinder.plotting import AQUA, BLUE, INK, ORANGE, YELLOW, plt, style  # noqa: E402

HELD_OUT = range(200, 220)
STACKS = [WAYFINDER, WAYFINDER_GUARD, WAYFINDER_MAP, WAYFINDER_V6]
NAMES = ["v0.5 (step 5)", "+ safety guard", "+ map maintenance", "v0.6 (+ robust MCL)"]
COLORS = dict(zip(NAMES, [BLUE, ORANGE, AQUA, YELLOW]))
REPORT_CONDITIONS = dict(floor="default", lighting_strength=0.0, distractors=False, obstacles=False)
CACHE = "results/step6_cache.json"


def jobs():
    out = []
    for scen in STRESS_V6:
        out += [("held_out", scen, i, s) for i in range(len(STACKS)) for s in HELD_OUT]
    out += [("held_out", "Report conditions", i, s) for i in (0, 3) for s in HELD_OUT]
    for scen in ("Map out of date: furniture moved 0.5 m", "All of the above"):      # step-5 definitions
        out += [("step5_runs", scen, i, s) for i in (0, 3) for s in range(10)]
    return out


def run(job):
    split, scen, i, seed = job
    if scen == "Report conditions":
        r = run_mission(STACKS[i], seed, **REPORT_CONDITIONS)
    else:
        perturb = STRESS_V6.get(scen, PERTURBATIONS.get(scen))
        r = run_mission(STACKS[i], seed, perturb=perturb)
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
    json.dump({"summary": out, "held_out_runs": list(HELD_OUT)}, open("results/step6_evaluation.json", "w"), indent=1)
    for split, d in out.items():
        for scen, by in d.items():
            for name, v in by.items():
                print(f"{split:10s} {scen:42s} {name:22s} {v}")
    figure(out)


def figure(out):
    style()
    scens = list(STRESS_V6)
    fig, ax = plt.subplots(figsize=(11, 5.2))
    y = np.arange(len(scens))
    h = 0.19
    for k, name in enumerate(NAMES):
        vals = [100 * out["held_out"][sc][name]["mission_success"] for sc in scens]
        cols = [out["held_out"][sc][name]["collisions"] for sc in scens]
        bars = ax.barh(y + (k - 1.5) * h * 1.08, vals, height=h, color=COLORS[name], label=name)
        for b, v, c in zip(bars, vals, cols):
            ax.text(v + 1, b.get_y() + b.get_height() / 2,
                    f"{v:.0f}%" + (f"  ({c} collision{'s' if c != 1 else ''})" if c else ""),
                    va="center", fontsize=7.5, color=INK)
    ax.set_yticks(y); ax.set_yticklabels(scens); ax.invert_yaxis()
    ax.set_xlim(0, 135); ax.set_xticks(range(0, 101, 20)); ax.grid(axis="y", visible=False)
    ax.set_xlabel("missions completed, % of 20 held-out runs (200-219)")
    ax.set_title("Step 6: what each addition buys (held-out runs)")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig("results/step6_evaluation.png", dpi=150)


if __name__ == "__main__":
    main()
