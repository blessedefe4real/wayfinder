"""Benchmark the report's subsumption controller, a hand-tuned variant and the learned
policy on the same 200 held-out random rooms (seeds 5000-5199, never seen in tuning or
training). Writes results/nav_benchmark.json and two figures.
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np  # noqa: E402

from wayfinder.ml.nav_env import GOAL_RADIUS, NavEnv  # noqa: E402
from wayfinder.ml.policies import MLPPolicy, SubsumptionPilot, run_episode  # noqa: E402
from wayfinder.plotting import AQUA, BLUE, INK, ORANGE, draw_world, plt, style  # noqa: E402

TEST_SEEDS = range(5000, 5200)
# baselines tuned by grid search on validation rooms 1000-1059 (see README)
CONTROLLERS = {
    "Report subsumption": dict(kind="sub", y_a=250, bypass_steps=0),
    "Tuned subsumption": dict(kind="sub", y_a=250, bypass_steps=20, hold_steps=4),
    "Learned policy (ES)": dict(kind="es"),
}
COLORS = {"Report subsumption": BLUE, "Tuned subsumption": ORANGE, "Learned policy (ES)": AQUA}


class _Sub(SubsumptionPilot):
    hold_steps = 8

    def reset(self, env):
        super().reset(env)
        self.arb.hold_steps = self.hold_steps


def make(spec, model_path):
    if spec["kind"] == "es":
        return MLPPolicy.load(model_path)
    c = _Sub(y_a=spec["y_a"], bypass_steps=spec["bypass_steps"])
    c.hold_steps = spec.get("hold_steps", 8)
    return c


def _job(args):
    name, seeds, model = args
    env, ctrl = NavEnv(), make(CONTROLLERS[name], model)
    return name, [run_episode(env, ctrl, s) for s in seeds]


def summarise(rs):
    ok = [r for r in rs if r["success"]]
    return {
        "episodes": len(rs),
        "success_rate": float(np.mean([r["success"] for r in rs])),
        "collision_rate": float(np.mean([r["collision"] for r in rs])),
        "timeout_rate": float(np.mean([r["timeout"] for r in rs])),
        "mean_time_to_goal_s": float(np.mean([r["time"] for r in ok])) if ok else None,
        # (straight line - goal radius) / distance driven; 1.0 = perfectly direct
        "mean_path_efficiency": float(np.mean([(r["straight_line"] - GOAL_RADIUS) / r["path_length"]
                                               for r in ok])) if ok else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/es_nav_policy.npz")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    a = ap.parse_args()

    seeds = np.array(list(TEST_SEEDS))
    jobs = [(n, list(map(int, c)), a.model) for n in CONTROLLERS for c in np.array_split(seeds, 4)]
    with Pool(a.workers) as p:
        parts = p.map(_job, jobs)
    results = {n: [] for n in CONTROLLERS}
    for n, rs in parts:
        results[n] += rs
    summary = {n: summarise(rs) for n, rs in results.items()}
    os.makedirs("results", exist_ok=True)
    with open("results/nav_benchmark.json", "w") as f:
        json.dump({"test_seeds": [int(seeds[0]), int(seeds[-1])], "summary": summary,
                   "episodes": results}, f, indent=1)
    print(json.dumps(summary, indent=1))

    # ---------------------------------------------------- outcome bars
    style()
    names = list(CONTROLLERS)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    for ax, key, title in zip(axes, ["success_rate", "collision_rate", "timeout_rate"],
                              ["Reached goal", "Collided", "Timed out (60 s)"]):
        vals = [100 * summary[n][key] for n in names]
        bars = ax.barh(names, vals, color=[COLORS[n] for n in names], height=0.55)
        for b, v in zip(bars, vals):
            ax.text(v + 1.5, b.get_y() + b.get_height() / 2, f"{v:.0f}%", va="center", color=INK, fontsize=9)
        ax.set_xlim(0, 110); ax.set_title(title); ax.grid(axis="y", visible=False)
        ax.set_xlabel("% of 200 unseen rooms")
    axes[0].invert_yaxis()
    fig.tight_layout()
    fig.savefig("results/nav_benchmark.png", dpi=150)

    # ---------------------------------------------- example trajectories
    ex = [5012, 5043, 5001, 5020]  # chosen to show each failure mode
    fig, axes = plt.subplots(1, len(ex), figsize=(4 * len(ex), 4.3))
    for ax, s in zip(axes, ex):
        for n in names:
            env, ctrl = NavEnv(), make(CONTROLLERS[n], a.model)
            r = run_episode(env, ctrl, s)
            path = np.array(env.path)
            # the report controller is drawn dashed on top: where its path matches the
            # tuned one, both stay visible
            ls, z = ("--", 4) if n == "Report subsumption" else ("-", 3)
            ax.plot(*path.T, color=COLORS[n], lw=1.6, ls=ls, zorder=z, label=n)
            if r["collision"]:
                ax.plot(*path[-1], "x", color=COLORS[n], ms=9, mew=2)
        draw_world(ax, env.world)
        ax.plot(*env.start, "o", color=INK, ms=7)
        ax.plot(*env.goal, "*", color=INK, ms=14)
        ax.set_title(f"Room {s}"); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    axes[0].legend(loc="upper center", bbox_to_anchor=(2.2, -0.02), ncol=3, fontsize=9)
    fig.suptitle("● start   ★ goal   × collision", fontsize=9, color=INK, y=0.99)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.12, wspace=0.05)
    fig.savefig("results/nav_examples.png", dpi=150)


if __name__ == "__main__":
    main()
