"""Render a training set and train the CNN target detector (step 4).

    python scripts/train_target_cnn.py            # ~12 min on a laptop CPU
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np  # noqa: E402

from wayfinder.ml.cnn import TargetCNN  # noqa: E402
from wayfinder.vision.dataset import ABSENT, make_dataset  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=20000)
    ap.add_argument("--val", type=int, default=2000)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--out", default="models/target_cnn.npz")
    a = ap.parse_args()
    t0 = time.time()
    # lighting and distractors drawn per image; seeds 10/11 (test sets use 20+)
    X, y, _ = make_dataset(a.train, seed=10)
    Xv, yv, _ = make_dataset(a.val, seed=11)
    print(f"rendered {len(X)} + {len(Xv)} frames in {time.time() - t0:.0f} s; "
          f"target visible in {np.mean(y != ABSENT):.0%}", flush=True)
    cnn = TargetCNN(seed=0)
    hist = []

    def log(row):
        row["elapsed_s"] = round(time.time() - t0, 1)
        hist.append(row)
        print(json.dumps(row), flush=True)
        cnn.save(a.out)
        with open("results/target_cnn_training_log.json", "w") as f:
            json.dump({"train_frames": len(X), "val_frames": len(Xv), "history": hist}, f, indent=1)

    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    cnn.fit(X, y, epochs=a.epochs, X_val=Xv, y_val=yv, log=log)
