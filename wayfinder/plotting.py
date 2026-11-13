"""Shared matplotlib style: one validated categorical order, recessive axes, thin marks."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SURFACE = "#fcfcfb"
INK = "#1f1f1e"
MUTED = "#6b6a63"
GRID = "#e4e3dd"
# categorical slots 1-3 (validated all-pairs for colour-vision deficiency)
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
YELLOW, MAGENTA = "#eda100", "#e87ba4"   # slots 4-5 (adjacent-pair validated; bars only)
OBSTACLE = "#b9b8b0"


def style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
        "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
        "axes.titlesize": 11, "axes.titleweight": "bold", "legend.frameon": False,
        "lines.linewidth": 2,
    })


def draw_world(ax, world, pad=200):
    for x1, y1, x2, y2 in world.segments:
        ax.plot([x1, x2], [y1, y2], color=INK, lw=2.5, solid_capstyle="round")
    for x, y, r in world.circles:
        ax.add_patch(plt.Circle((x, y), r, color=OBSTACLE, lw=0))
    ax.set_aspect("equal")
    seg = world.segments
    if len(seg):
        xs, ys = np.r_[seg[:, 0], seg[:, 2]], np.r_[seg[:, 1], seg[:, 3]]
        ax.set_xlim(xs.min() - pad, xs.max() + pad)
        ax.set_ylim(ys.min() - pad, ys.max() + pad)
