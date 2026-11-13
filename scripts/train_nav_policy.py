"""Train the neural navigation policy with evolution strategies.

    python scripts/train_nav_policy.py --generations 150            # step 1 (v1)
    python scripts/train_nav_policy.py --memory --reward safe \
        --init-from models/es_nav_policy.npz --collision-weight 3 \
        --out models/es_nav_policy_v2.npz --log results/es_v2_training_log.json   # step 2
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from wayfinder.ml.es import ESConfig, train  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--generations", type=int, default=120)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="models/es_nav_policy.npz")
    ap.add_argument("--log", default="results/es_training_log.json")
    ap.add_argument("--memory", action="store_true", help="step 2: sonar-memory observation")
    ap.add_argument("--reward", default="v1", choices=["v1", "safe"])
    ap.add_argument("--init-from", default=None, help="warm start from a saved policy")
    ap.add_argument("--collision-weight", type=float, default=0.0)
    ap.add_argument("--lr", type=float, default=0.03)
    ap.add_argument("--sigma", type=float, default=0.06)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    os.makedirs(os.path.dirname(a.log), exist_ok=True)
    train(ESConfig(generations=a.generations, workers=a.workers, seed=a.seed, memory=a.memory,
                   reward=a.reward, init_from=a.init_from, collision_weight=a.collision_weight,
                   lr=a.lr, sigma=a.sigma), a.out, a.log)
