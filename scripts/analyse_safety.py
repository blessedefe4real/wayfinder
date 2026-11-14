"""Step 2 analysis: does the learned shield help v2, and how do v2's remaining crashes
happen? Uses validation rooms 1000-1399 for the shield sweep and the crashes from the
test benchmark (results/nav_benchmark.json) for the diagnosis.
Writes results/safety_analysis.json.
"""
import json
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np  # noqa: E402

from wayfinder.ml.nav_env import NavEnv  # noqa: E402
from wayfinder.ml.policies import MLPPolicy, run_episode  # noqa: E402
from wayfinder.ml.safety import RiskMLP, Shield  # noqa: E402

V2, CRITIC = "models/es_nav_policy_v2.npz", "models/safety_critic_v2.npz"
VAL = range(1000, 1400)


def _sweep(thr):
    env, pol = NavEnv(memory=True), MLPPolicy.load(V2)
    ctrl = pol if thr is None else Shield(pol, RiskMLP.load(CRITIC), threshold=thr)
    rs = [run_episode(env, ctrl, s) for s in VAL]
    return {"threshold": thr, "success": float(np.mean([r["success"] for r in rs])),
            "collision": float(np.mean([r["collision"] for r in rs])),
            "crashed_rooms": [r["seed"] for r in rs if r["collision"]]}


def diagnose(seed):
    """Replay a crash; report where the obstacle was relative to the heading and
    whether the robot was driving forward, reversing or spinning."""
    env, pol = NavEnv(memory=True), MLPPolicy.load(V2)
    r = run_episode(env, pol, seed)
    p = env.robot.pose
    angles = np.linspace(-np.pi, np.pi, 360, endpoint=False)
    d = env.world.raycast(p.x, p.y, p.th + angles, 2000)
    path = np.array(env.path)
    fwd = float(np.dot(path[-1] - path[-2], [np.cos(p.th), np.sin(p.th)]))
    return {"room": seed, "collision": r["collision"],
            "obstacle_bearing_deg": int(round(np.degrees(angles[np.argmin(d)]))),
            "motion": "forward" if fwd > 0.5 else ("reverse" if fwd < -0.5 else "spin"),
            "time_s": r["time"]}


if __name__ == "__main__":
    with Pool(os.cpu_count() or 2) as p:
        sweep = p.map(_sweep, [None, 0.2, 0.3, 0.5, 0.7, 0.85])
    bench = json.load(open("results/nav_benchmark.json"))["episodes"]
    crashes = [e["seed"] for e in bench["Learned v2 (memory + safe reward)"] if e["collision"]]
    diag = [diagnose(s) for s in crashes] + [diagnose(s) for s in sweep[0]["crashed_rooms"]]
    out = {"shield_sweep_validation_rooms_1000_1399": sweep, "v2_crash_diagnosis": diag}
    with open("results/safety_analysis.json", "w") as f:
        json.dump(out, f, indent=1)
    for row in sweep:
        print(row)
    for row in diag:
        print(row)
