"""Train the learned safety critic for a policy, then pick the shield threshold on the
validation rooms (1000-1059). Test rooms (5000-5199) are never touched here.

    python scripts/train_safety_critic.py --policy models/es_nav_policy_v2.npz
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np  # noqa: E402

from wayfinder.ml.nav_env import NavEnv  # noqa: E402
from wayfinder.ml.policies import MLPPolicy, run_episode  # noqa: E402
from wayfinder.ml.safety import RiskMLP, Shield, classification_metrics, collect  # noqa: E402

VAL_ROOMS = range(1000, 1060)
_P = {}


def _collect(args):
    policy_path, seeds, k = args
    return collect(MLPPolicy.load(policy_path), seeds, rng_seed=k)


def _eval_threshold(args):
    policy_path, critic_path, thr = args
    env = NavEnv(memory=True)
    pol = MLPPolicy.load(policy_path)
    ctrl = pol if thr is None else Shield(pol, RiskMLP.load(critic_path), threshold=thr)
    rs = [run_episode(env, ctrl, s) for s in VAL_ROOMS]
    return thr, float(np.mean([r["success"] for r in rs])), float(np.mean([r["collision"] for r in rs]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="models/es_nav_policy_v2.npz")
    ap.add_argument("--out", default="models/safety_critic_v2.npz")
    ap.add_argument("--train-episodes", type=int, default=2400)
    ap.add_argument("--val-episodes", type=int, default=400)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    a = ap.parse_args()

    # disjoint seed ranges: critic-train 2e6.., critic-val 3e6..; nav val/test untouched
    tr = np.array_split(np.arange(2_000_000, 2_000_000 + a.train_episodes), 8)
    va = np.array_split(np.arange(3_000_000, 3_000_000 + a.val_episodes), 4)
    with Pool(a.workers) as p:
        parts = p.map(_collect, [(a.policy, s, i) for i, s in enumerate(list(tr) + list(va))])
    Xtr = np.vstack([x for x, _ in parts[:8]]); ytr = np.concatenate([y for _, y in parts[:8]])
    Xva = np.vstack([x for x, _ in parts[8:]]); yva = np.concatenate([y for _, y in parts[8:]])
    print(f"train {Xtr.shape} positives {int(ytr.sum())} | val {Xva.shape} positives {int(yva.sum())}")

    critic = RiskMLP(Xtr.shape[1])
    hist = critic.fit(Xtr, ytr, epochs=a.epochs, X_val=Xva, y_val=yva)
    critic.save(a.out)
    pva = critic.predict(Xva)

    thresholds = [None, 0.3, 0.5, 0.7, 0.85, 0.95]
    with Pool(a.workers) as p:
        sweep = p.map(_eval_threshold, [(a.policy, a.out, t) for t in thresholds])
    for t, s, c in sweep:
        print(f"threshold {t}: success {s:.3f} collision {c:.3f}")
    # choose: highest success among thresholds with the lowest collision rate
    shielded = [x for x in sweep if x[0] is not None]
    min_c = min(c for _, _, c in shielded)
    best = max((x for x in shielded if x[2] <= min_c + 1e-9), key=lambda x: x[1])

    os.makedirs("results", exist_ok=True)
    with open("results/safety_critic.json", "w") as f:
        json.dump({
            "policy": a.policy,
            "horizon_ticks": 10,
            "train_samples": int(len(ytr)), "train_positives": int(ytr.sum()),
            "val_samples": int(len(yva)), "val_positives": int(yva.sum()),
            "val_metrics_at_0.5": classification_metrics(pva, yva, 0.5),
            "training_history": hist,
            "threshold_sweep_on_validation_rooms": [
                {"threshold": t, "success": s, "collision": c} for t, s, c in sweep],
            "chosen_threshold": best[0],
        }, f, indent=1)
    print("chosen threshold", best[0])


if __name__ == "__main__":
    main()
