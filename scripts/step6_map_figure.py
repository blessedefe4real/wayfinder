"""Figure: what map maintenance does in one held-out run (furniture moved 0.5 m)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from wayfinder import mission as M  # noqa: E402
from wayfinder.plotting import AQUA, INK, MUTED, SURFACE, plt, style  # noqa: E402

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 200

if __name__ == "__main__":
    holder = {}
    orig = M.MissionController.step

    def st(self, obs):
        c = orig(self, obs)
        holder["c"] = self
        return c

    M.MissionController.step = st
    r = M.run_mission(M.WAYFINDER_V6, seed=SEED, perturb=M.STRESS_V6["Furniture moved 0.5 m (passable)"])
    M.MissionController.step = orig
    c = holder["c"]
    base = M.mission_world()
    true_C = M.move_furniture_feasibly(base, np.random.default_rng(SEED))
    nrep = len(M.report_map_circles())

    style()
    fig, ax = plt.subplots(figsize=(10, 6.4))
    g = c.maintainer.grid
    cmap = LinearSegmentedColormap.from_list("occ", [SURFACE, "#9fc1ea", "#1d4f91"])
    occ = np.clip(g.L, 0, None).T
    ax.imshow(occ, origin="lower", cmap=cmap, vmin=0, vmax=5, alpha=0.9,
              extent=[g.x0, g.x0 + g.nx * g.res, g.y0, g.y0 + g.ny * g.res])
    for x1, y1, x2, y2 in base.segments:
        ax.plot([x1, x2], [y1, y2], color=INK, lw=2.5)
    for i, (x, y, rr) in enumerate(base.circles):
        if i >= nrep and np.hypot(*(true_C[i, :2] - [x, y])) > 1:
            ax.add_patch(plt.Circle((x, y), rr, fill=False, ls="--", lw=1.4, ec=MUTED))     # stale map entry
            ax.add_patch(plt.Circle(true_C[i, :2], rr, color="#6b6a63", lw=0, alpha=0.9))    # where it really is
            ax.annotate("", true_C[i, :2], (x, y), arrowprops=dict(arrowstyle="->", color=MUTED, lw=1))
        else:
            ax.add_patch(plt.Circle((x, y), rr, color="#b9b8b0", lw=0))
    for x, y, rr in c.maintainer.added:
        ax.add_patch(plt.Circle((x, y), rr, fill=False, lw=2, ec=AQUA))
    for x, y, rr in c.maintainer.removed:
        ax.plot(x, y, "x", color=INK, ms=9, mew=2)
    ax.plot(*r.path.T, color=INK, lw=0.8, alpha=0.6)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    ax.set_xlim(base.segments[:, [0, 2]].min() - 200, base.segments[:, [0, 2]].max() + 200)
    ax.set_ylim(base.segments[:, [1, 3]].min() - 200, base.segments[:, [1, 3]].max() + 200)
    handles = [
        Line2D([], [], ls="--", color=MUTED, label="map said it was here"),
        Line2D([], [], marker="o", ls="", ms=10, color="#6b6a63", label="where it really was"),
        Line2D([], [], marker="x", ls="", ms=8, mew=2, color=INK, label="removed from the map"),
        Line2D([], [], marker="o", ls="", ms=11, mfc="none", mec=AQUA, mew=2, label="added to the map"),
        Line2D([], [], color=INK, lw=0.8, label="robot's path"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=5, fontsize=8)
    ax.set_title(f"Map maintenance, held-out run {SEED}: blue = occupied evidence from the sonar "
                 f"(mission {'completed' if r.success else 'failed'})", fontsize=10)
    fig.tight_layout()
    fig.savefig("results/step6_map_maintenance.png", dpi=150)
    print("removed", len(c.maintainer.removed), "added", len(c.maintainer.added), "success", r.success)
