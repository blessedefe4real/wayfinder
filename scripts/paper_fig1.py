"""Paper Figure 1: where the robot believes it is vs where it really is.

The report's odometry route on the realistic floor, run 0, driven once by raw
odometry and once by Monte Carlo localisation over learned odometry.
Writes paper/figures/fig1_belief.png and prints the arrival errors.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from wayfinder.estimation import MCL, OdometryEstimator, RawOdometry  # noqa: E402
from wayfinder.experiments import run_route_with_estimator  # noqa: E402
from wayfinder.ml.odometry_learning import load_models  # noqa: E402
from wayfinder.robot import realistic_floor  # noqa: E402
from wayfinder.world import REPORT_NODES, report_map  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
NOISE_FLOOR = np.array([1.0, 1.0, 0.002])
TRUE_C, BEL_C, WALL, OBST = "#1F2A44", "#D55E00", "#3A3A3A", "#BFBFBF"


def main():
    lin, learned, noise = load_models(os.path.join(ROOT, "models/odometry_realistic.npz"))
    P, world, n5 = realistic_floor(), report_map(), REPORT_NODES[4]
    raw = run_route_with_estimator(0, OdometryEstimator(RawOdometry()), params=P)
    mcl = run_route_with_estimator(0, MCL(learned, world, np.maximum(1.5 * noise["learned"], NOISE_FLOOR),
                                          seed=0, name="MCL"), params=P)
    for name, r in [("raw odometry", raw), ("MCL + learned", mcl)]:
        print(f"{name}: true distance to n5 {r.true_arrival_error:.0f} mm, "
              f"believed {np.hypot(*(r.est_path[-1] - n5)):.0f} mm")

    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "legend.fontsize": 8, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False})
    fig, axes = plt.subplots(1, 2, figsize=(6.46, 3.0), sharey=True)
    runs = [(raw, "Odometry only: stops 58 cm short,\nbelieving it has arrived"),
            (mcl, "With Monte Carlo localisation:\nbelief and truth agree")]
    for ax, (r, title), letter in zip(axes, runs, "ab"):
        for x1, y1, x2, y2 in world.segments:
            ax.plot([x1 / 1e3, x2 / 1e3], [y1 / 1e3, y2 / 1e3], color=WALL, lw=1.6, zorder=1)
        for x, y, rad in world.circles:
            ax.add_patch(plt.Circle((x / 1e3, y / 1e3), rad / 1e3, color=OBST, lw=0, zorder=1))
        t, e = r.path / 1e3, r.est_path / 1e3
        ax.plot(t[:, 0], t[:, 1], color=TRUE_C, lw=1.6, zorder=3, label="where it really is")
        ax.plot(e[:, 0], e[:, 1], color=BEL_C, lw=1.6, ls=(0, (4, 2)), zorder=4, label="where it believes it is")
        nodes = REPORT_NODES[:5] / 1e3
        ax.scatter(nodes[:, 0], nodes[:, 1], s=22, facecolor="white", edgecolor=TRUE_C, lw=1, zorder=5)
        for i, (nx, ny) in enumerate(nodes, 1):
            ax.annotate(f"$n_{i}$", (nx, ny), xytext=(4, 4), textcoords="offset points", fontsize=7)
        ax.scatter(*t[-1], s=28, marker="s", color=TRUE_C, zorder=6)
        ax.scatter(*e[-1], s=28, marker="s", color=BEL_C, zorder=6)
        ax.set_aspect("equal")
        ax.set_title(title, loc="left")
        ax.set_xlabel("x (m)")
        ax.text(-0.10, 1.02, letter, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom")
    axes[0].set_ylabel("y (m)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06))
    fig.subplots_adjust(wspace=0.06)
    out = os.path.join(ROOT, "paper/figures/fig1_belief.png")
    fig.savefig(out, dpi=400, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    main()
