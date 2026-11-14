"""Step 5: the whole mission with every component, compared with the report's stack,
ablations, and a stress test under conditions nothing was trained or tuned on.

Test runs 0-9 (all integration choices were made on runs 100-109).
Writes results/step5_mission.json and figures.
"""
import json
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np  # noqa: E402

from wayfinder.mission import (ABLATIONS, MISSION_LOOKALIKES, MISSION_OBSTACLES, PERSON_ROUTE,  # noqa: E402
                               PERTURBATIONS, REPORT_STACK, WAYFINDER, mission_world, run_mission)
from wayfinder.plotting import (AQUA, BLUE, INK, MAGENTA, MUTED, ORANGE, YELLOW, draw_world, plt,  # noqa: E402
                                style)
from wayfinder.world import REPORT_NODES  # noqa: E402

SEEDS = range(10)
STACKS = [REPORT_STACK, *ABLATIONS, WAYFINDER]
COLORS = dict(zip([s.name for s in STACKS], [BLUE, ORANGE, AQUA, YELLOW, MAGENTA]))
SCENARIOS = {
    "Report conditions": dict(floor="default", lighting_strength=0.0, distractors=False, obstacles=False),
    "Hard mission": dict(floor="realistic", lighting_strength=1.0, distractors=True, obstacles=True),
}


def _job(args):
    stack_i, scen, pert, seed = args
    cfg = STACKS[stack_i]
    r = run_mission(cfg, seed, perturb=PERTURBATIONS[pert] if pert else None, **SCENARIOS[scen])
    return cfg.name, scen, pert, seed, {
        "route_done": r.route_done, "true_error_at_n5_mm": r.true_error_at_n5,
        "success": r.success, "collided": r.collided, "time_s": r.time,
        "track_time_s": (r.time - r.route_time) if r.route_done else None,
    }, (r.path, r.person_path) if seed == 0 else None


def summarise(rows):
    done = [r for r in rows if r["route_done"]]
    ok = [r for r in rows if r["success"]]
    return {
        "route_completed": len(done) / len(rows),
        "true_error_at_n5_mean_mm": float(np.mean([r["true_error_at_n5_mm"] for r in done])) if done else None,
        "mission_success": len(ok) / len(rows),
        "collisions": int(sum(r["collided"] for r in rows)),
        "mission_time_mean_s": float(np.mean([r["time_s"] for r in ok])) if ok else None,
    }


def main():
    os.makedirs("results", exist_ok=True)
    jobs = []
    for scen in SCENARIOS:
        idx = range(len(STACKS)) if scen == "Hard mission" else [0, len(STACKS) - 1]
        jobs += [(i, scen, None, s) for i in idx for s in SEEDS]
    wf = len(STACKS) - 1
    jobs += [(wf, "Hard mission", p, s) for p in PERTURBATIONS if p != "None (hard mission as tested)"
             for s in SEEDS]
    with Pool(os.cpu_count() or 2) as pool:
        out = pool.map(_job, jobs, chunksize=1)
    runs, paths = {}, {}
    for name, scen, pert, seed, row, pp in out:
        key = (scen if pert is None else f"Stress: {pert}")
        runs.setdefault(key, {}).setdefault(name, []).append(row)
        if pp is not None and pert is None:
            paths[(scen, name)] = pp
    runs["Stress: None (hard mission as tested)"] = {WAYFINDER.name: runs["Hard mission"][WAYFINDER.name]}
    summary = {k: {n: summarise(rows) for n, rows in v.items()} for k, v in runs.items()}
    with open("results/step5_mission.json", "w") as f:
        json.dump({"summary": summary, "runs": runs}, f, indent=1)
    for k, v in summary.items():
        for n, s in v.items():
            print(f"{k:55s} {n:38s}", {a: (round(b, 3) if isinstance(b, float) else b) for a, b in s.items()})
    figures(summary, paths)


def figures(summary, paths):
    style()
    # (a) mission success + n5 error, both scenarios
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.9), gridspec_kw={"width_ratios": [1, 1.6]})
    for ax, scen in zip(axes, SCENARIOS):
        names = [s.name for s in STACKS if s.name in summary[scen]]
        vals = [100 * summary[scen][n]["mission_success"] for n in names]
        bars = ax.barh(names, vals, color=[COLORS[n] for n in names], height=0.55)
        for b, n, v in zip(bars, names, vals):
            s = summary[scen][n]
            err = s["true_error_at_n5_mean_mm"]
            note = f"{v:.0f}%" + (f"   (n5 error {err:.0f} mm)" if err is not None else "   (never reached n5)")
            if s["collisions"]:
                note += f", {s['collisions']} collision{'s' if s['collisions'] > 1 else ''}"
            ax.text(v + 2, b.get_y() + b.get_height() / 2, note, va="center", fontsize=8.5, color=INK)
        ax.set_xlim(0, 175); ax.set_xticks(range(0, 101, 20)); ax.set_title(scen); ax.grid(axis="y", visible=False)
        ax.set_xlabel("missions completed (route to n5, then stop in front of the person), %")
        ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig("results/step5_mission_success.png", dpi=150)

    # (b) stress test
    keys = [k for k in summary if k.startswith("Stress: ")]
    labels = [k[len("Stress: "):] for k in keys]
    s = [summary[k][WAYFINDER.name] for k in keys]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.9), sharey=True)
    v1 = [100 * x["mission_success"] for x in s]
    v2 = [x["true_error_at_n5_mean_mm"] or 0 for x in s]
    for ax, vals, fmt, title, xmax in [(axes[0], v1, "{:.0f}%", "Missions completed", 118),
                                        (axes[1], v2, "{:.0f} mm", "True distance to n5 at 'arrival'", max(v2) * 1.3)]:
        bars = ax.barh(labels, vals, color=MAGENTA, height=0.55)
        for b, v in zip(bars, vals):
            ax.text(v + xmax * 0.015, b.get_y() + b.get_height() / 2, fmt.format(v), va="center", fontsize=8.5,
                    color=INK)
        ax.set_xlim(0, xmax); ax.set_title(title); ax.grid(axis="y", visible=False)
        if fmt.endswith("%"):
            ax.set_xticks(range(0, 101, 20))
    axes[0].invert_yaxis()
    fig.suptitle("Wayfinder stress test: conditions none of its learned parts were trained or tuned on "
                 "(hard mission, 10 runs each)", fontsize=10)
    fig.tight_layout()
    fig.savefig("results/step5_stress_test.png", dpi=150)

    # (c) the hard mission, run 0
    fig, ax = plt.subplots(figsize=(10, 6.2))
    draw_world(ax, mission_world())
    for x, y, r in MISSION_LOOKALIKES:
        ax.add_patch(plt.Circle((x, y), r, color="#e34948", lw=0))
    for x, y, r in MISSION_OBSTACLES:
        ax.add_patch(plt.Circle((x, y), r, color="#6b6a63", lw=0))
    pr = np.array(PERSON_ROUTE)
    ax.plot(*pr.T, color=MUTED, lw=2.5, ls=":", label="person's walk")
    for name in (REPORT_STACK.name, WAYFINDER.name):
        p = paths[("Hard mission", name)][0]
        ax.plot(*p.T, color=COLORS[name], lw=1.6, label=name)
    for k, (x, y) in enumerate(REPORT_NODES):
        ax.plot(x, y, "s", ms=7, color=INK)
        ax.annotate(f"n{k + 1}", (x, y), xytext=(6, 6), textcoords="offset points", fontsize=9)
    ax.plot(0, 0, "o", ms=8, color=INK)
    ax.annotate("start", (0, 0), xytext=(6, -12), textcoords="offset points", fontsize=9)
    ax.set_title("Hard mission, run 0: red = look-alike bins, dark grey = new obstacles", fontsize=10)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3, fontsize=8.5)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    fig.tight_layout()
    fig.savefig("results/step5_mission_paths.png", dpi=150)


if __name__ == "__main__":
    if "--plot-only" in sys.argv:          # redraw figures from results/step5_mission.json
        d = json.load(open("results/step5_mission.json"))
        paths = {}
        for scen in SCENARIOS:
            for cfg in (REPORT_STACK, WAYFINDER):
                r = run_mission(cfg, 0, **SCENARIOS[scen])
                paths[(scen, cfg.name)] = (r.path, r.person_path)
        figures(d["summary"], paths)
    else:
        main()
