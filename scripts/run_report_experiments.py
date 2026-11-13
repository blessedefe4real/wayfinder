"""Re-run the report's two experimental phases (10 runs each) in simulation and
compare with the published tables. Writes results/report_experiments.json and
results/report_experiments.png.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np  # noqa: E402

from wayfinder import report_data as R  # noqa: E402
from wayfinder.experiments import run_odometry_phase, run_tracking_phase  # noqa: E402
from wayfinder.plotting import AQUA, BLUE, MUTED, ORANGE, draw_world, plt, style  # noqa: E402
from wayfinder.stats import summarise  # noqa: E402
from wayfinder.world import REPORT_NODES, report_map  # noqa: E402

N = 10


def main():
    os.makedirs("results", exist_ok=True)
    odo = [run_odometry_phase(s) for s in range(N)]
    trk = [run_tracking_phase(s) for s in range(N)]

    def block(runs):
        s = summarise([r.distance for r in runs], [r.time for r in runs])
        s = {k: float(v) for k, v in s.items()}
        s["mean_odometry_drift_mm"] = float(np.mean([r.drift for r in runs]))
        s["max_odometry_drift_mm"] = float(np.max([r.drift for r in runs]))
        s["collisions"] = int(sum(r.collided for r in runs))
        return s

    out = {
        "report_tables_recomputed": {
            "odometry": {k: float(v) for k, v in summarise(R.ODOMETRY_D, R.ODOMETRY_T).items()},
            "tracking": {k: float(v) for k, v in summarise(R.TRACKING_D, R.TRACKING_T).items()},
        },
        "report_printed": R.REPORTED,
        "simulation": {"odometry": block(odo), "tracking": block(trk)},
        "notes": [
            "std is population (N) to match the report's tables; covariance uses N-1 (eq. 10).",
            "correlation is Pearson r; the report printed 9.77 for tracking, which is outside [-1, 1].",
            "simulation tracking distance is to the moving blob (stand-off ~ y_a), not to n6.",
        ],
    }
    with open("results/report_experiments.json", "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out["simulation"], indent=1))

    style()
    world = report_map()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axes[0]
    draw_world(ax, world)
    for i, r in enumerate(odo):
        ax.plot(*r.path.T, color=BLUE, lw=1, alpha=0.6, label="odometry phase (true path)" if i == 0 else None)
    for i, r in enumerate(trk):
        ax.plot(*r.path.T, color=ORANGE, lw=1, alpha=0.6, label="tracking phase (true path)" if i == 0 else None)
    ax.plot(0, 0, "o", ms=8, color=MUTED)
    for k, (x, y) in enumerate(REPORT_NODES):
        ax.plot(x, y, "s", ms=8, color="#1f1f1e")
        ax.annotate(f"n{k + 1}", (x, y), xytext=(6, 6), textcoords="offset points", fontsize=9)
    ax.set_title("Report route in simulation: 10 runs per phase")
    ax.set_xlabel("x (mm)"); ax.set_ylabel("y (mm)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=8)

    ax = axes[1]
    ax.scatter(R.ODOMETRY_D, R.ODOMETRY_T, s=36, color=BLUE, label="report: odometry", zorder=3)
    ax.scatter([r.distance for r in odo], [r.time for r in odo], s=36, facecolor="none",
               edgecolor=BLUE, lw=1.5, label="sim: odometry", zorder=3)
    ax.scatter(R.TRACKING_D, R.TRACKING_T, s=36, color=ORANGE, label="report: tracking", zorder=3)
    ax.set_xlabel("final Euclidean distance d (mm)"); ax.set_ylabel("time t (s)")
    ax.set_title("Distance vs time (eq. 11)")
    ax.legend(fontsize=8, loc="center right")
    fig.tight_layout()
    fig.savefig("results/report_experiments.png", dpi=150)

    # odometry drift: what the robot believes vs where it really is
    fig, ax = plt.subplots(figsize=(6, 3.4))
    drift = [r.drift for r in odo]
    ax.bar(range(1, N + 1), drift, color=AQUA, width=0.6)
    ax.set_xlabel("run"); ax.set_ylabel("|odometry − truth| at n5 (mm)")
    ax.set_title("Odometry drift the report could not measure")
    ax.set_xticks(range(1, N + 1))
    fig.tight_layout()
    fig.savefig("results/odometry_drift.png", dpi=150)


if __name__ == "__main__":
    main()
