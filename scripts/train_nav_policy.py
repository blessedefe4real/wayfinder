"""Train the neural navigation policy with evolution strategies.

    python scripts/train_nav_policy.py --generations 120 --workers 4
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
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    os.makedirs(os.path.dirname(a.log), exist_ok=True)
    train(ESConfig(generations=a.generations, workers=a.workers, seed=a.seed), a.out, a.log)
