"""Plot the ES learning curve from results/es_training_log.json."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from wayfinder.plotting import AQUA, BLUE, MUTED, ORANGE, plt, style  # noqa: E402

BASELINES = {"Report subsumption": (0.317, BLUE), "Tuned subsumption": (0.80, ORANGE)}

if __name__ == "__main__":
    h = json.load(open("results/es_training_log.json"))["history"]
    v = [r for r in h if "val_success" in r]
    style()
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot([r["gen"] for r in h], [100 * r["train_success"] for r in h], color=AQUA, lw=1, alpha=0.4,
            label="population (training rooms)")
    ax.plot([r["gen"] for r in v], [100 * r["val_success"] for r in v], color=AQUA, marker="o", ms=4,
            label="learned policy (validation rooms)")
    for name, (y, c) in BASELINES.items():
        ax.axhline(100 * y, color=c, lw=1.5, ls="--")
        ax.text(h[-1]["gen"], 100 * y + 1.5, name, color=MUTED, ha="right", fontsize=8)
    ax.set_xlabel("generation"); ax.set_ylabel("goal reached (%)"); ax.set_ylim(0, 100)
    ax.set_title("Evolution strategies learning curve")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig("results/es_training_curve.png", dpi=150)
