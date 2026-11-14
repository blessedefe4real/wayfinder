"""Plot the ES learning curve from results/es_training_log.json."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from wayfinder.plotting import AQUA, BLUE, INK, MUTED, ORANGE, YELLOW, plt, style  # noqa: E402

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

    # ---- step 2: v2 fine-tuning (warm start from v1), success and crashes
    import os as _os
    if _os.path.exists("results/es_v2_training_log.json"):
        h2 = json.load(open("results/es_v2_training_log.json"))["history"]
        v2 = [r for r in h2 if "val_success" in r]
        saved = [r for r in v2 if r.get("saved")][-1]
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharex=True)
        for ax, key, title in [(axes[0], "val_success", "Goal reached (validation rooms)"),
                               (axes[1], "val_collision", "Collided (validation rooms)")]:
            ax.plot([r["gen"] for r in v2], [100 * r[key] for r in v2], color=YELLOW, marker="o", ms=4)
            ax.plot(saved["gen"], 100 * saved[key], "o", ms=10, mfc="none", mec=INK, mew=1.5)
            ax.set_title(title); ax.set_xlabel("generation"); ax.set_ylabel("%")
        axes[0].set_ylim(50, 100); axes[1].set_ylim(-1, 25)
        fig.suptitle(f"Step 2: v2 fine-tuned from v1 with sonar memory + safe reward   "
                     f"(○ = saved checkpoint, gen {saved['gen']})", fontsize=10)
        fig.tight_layout()
        fig.savefig("results/es_v2_training_curve.png", dpi=150)
