"""Step 8 offline: how good are SLAM's pose and map? Held-out loop drives 400-409
(origin -> n1..n6 -> origin, realistic floor), replayed through:
  pose:  dead reckoning | SLAM | MCL with the TRUE map (reference)
  map:   mapping at TRUE poses (best possible with these sonars) | at dead-reckoned
         poses | SLAM's own map (best particle)
for both the lab motion model and raw odometry.

Map quality is measured against the real room on a 100 mm grid: precision (occupied
map cells within 200 mm of a real surface) and recall (real surfaces seen during the
drive that have an occupied map cell within 200 mm).
Writes results/step8_slam_offline.json and results/step8_maps.png.
"""
import json
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from wayfinder.estimation import MCL, OdometryEstimator, RawOdometry  # noqa: E402
from wayfinder.experiments import replay, run_route_with_estimator  # noqa: E402
from wayfinder.mapping import EvidenceGrid  # noqa: E402
from wayfinder.ml.odometry_learning import load_models  # noqa: E402
from wayfinder.plotting import INK, SURFACE, plt, style  # noqa: E402
from wayfinder.robot import Pose, realistic_floor  # noqa: E402
from wayfinder.slam import GridSLAM, map_quality, true_occupancy  # noqa: E402
from wayfinder.world import REPORT_NODES, report_map  # noqa: E402

SEEDS = range(400, 410)
LOOP = np.vstack([REPORT_NODES[:6], [[0.0, 0.0]]])
EXTENT = (-7000.0, -7000.0, 7000.0, 7000.0)


def map_along(log, poses):
    g = EvidenceGrid(*EXTENT)
    for k, (s, p) in enumerate(zip(log["sonar"], poses)):
        if k % 5 == 0:
            g.update(Pose(*p), s)
    return g


def poses_of(log, est):
    est.reset(Pose(0.0, 0.0, 0.0))
    out = []
    for (eL, eR), s in zip(log["enc"], log["sonar"]):
        est.correct(s)
        out.append((est.pose.x, est.pose.y, est.pose.th))
        est.predict(eL, eR, 0.1)
    return np.array(out)


def job(seed):
    _, lab, noise = load_models("models/odometry_realistic.npz")
    log = run_route_with_estimator(seed, OdometryEstimator(RawOdometry()), params=realistic_floor(),
                                   nodes=LOOP, max_time=500).log
    truth_poses = np.vstack([[0.0, 0.0, 0.0], log["true"][:-1]])
    world = report_map()
    g_true = map_along(log, truth_poses)
    truth = true_occupancy(world, g_true)
    observed = np.abs(g_true.L) > 0.5
    res = {"ticks": len(log["enc"]),
           "map_true_poses": map_quality(g_true.L > 1.0, truth, observed)}
    maps = {"true": g_true.L}
    for mname, model, key in (("lab", lab, "learned"), ("raw", RawOdometry(), "raw")):
        base = np.maximum(1.5 * noise[key], [1.0, 1.0, 0.002])
        dr = replay(log, OdometryEstimator(model))
        slam = GridSLAM(model, base, seed=0)
        se = replay(log, slam)
        mcl = replay(log, MCL(model, world, base, seed=0, rot_noise=0.05, trans_noise=0.02, augment=True))
        g_dr = map_along(log, poses_of(log, OdometryEstimator(model)))
        res[mname] = {
            "pose_error_mean_mm": {"dead reckoning": float(dr.mean()), "SLAM": float(se.mean()),
                                   "MCL, true map": float(mcl.mean())},
            "pose_error_end_mm": {"dead reckoning": float(dr[-1]), "SLAM": float(se[-1]),
                                  "MCL, true map": float(mcl[-1])},
            "map_dead_reckoning": map_quality(g_dr.L > 1.0, truth, observed),
            "map_slam": map_quality(slam.L[slam.best] > 1.0, truth, observed),
        }
        if seed == SEEDS[0]:
            maps[f"dr_{mname}"], maps[f"slam_{mname}"] = g_dr.L, slam.L[slam.best]
    return seed, res, (maps if seed == SEEDS[0] else None), (truth if seed == SEEDS[0] else None)


def main():
    with Pool(os.cpu_count() or 2) as p:
        out = p.map(job, SEEDS, chunksize=1)
    runs = {s: r for s, r, _, _ in out}
    maps = next(m for _, _, m, _ in out if m is not None)
    truth = next(t for _, _, _, t in out if t is not None)
    summary = {"map_true_poses": {k: float(np.mean([r["map_true_poses"][k] for r in runs.values()]))
                                  for k in ("precision", "recall")}}
    for m in ("lab", "raw"):
        summary[m] = {
            "pose_error_mean_mm": {k: float(np.mean([r[m]["pose_error_mean_mm"][k] for r in runs.values()]))
                                   for k in ("dead reckoning", "SLAM", "MCL, true map")},
            "slam_better_than_dr_runs": int(sum(r[m]["pose_error_mean_mm"]["SLAM"] < r[m]["pose_error_mean_mm"]["dead reckoning"]
                                                for r in runs.values())),
            "map_dead_reckoning": {k: float(np.mean([r[m]["map_dead_reckoning"][k] for r in runs.values()]))
                                   for k in ("precision", "recall")},
            "map_slam": {k: float(np.mean([r[m]["map_slam"][k] for r in runs.values()])) for k in ("precision", "recall")},
        }
    json.dump({"seeds": list(SEEDS), "summary": summary, "runs": {str(k): v for k, v in runs.items()}},
              open("results/step8_slam_offline.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))
    figure(maps, truth)


def figure(maps, truth):
    style()
    cmap = LinearSegmentedColormap.from_list("occ", [SURFACE, "#9fc1ea", "#1d4f91"])
    panels = [("true", "Mapped at TRUE poses (best possible)"), ("dr_raw", "Mapped at dead-reckoned poses (raw)"),
              ("slam_raw", "SLAM's own map (raw odometry)")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    x0, y0, x1, y1 = EXTENT
    for ax, (k, title) in zip(axes, panels):
        ax.imshow(np.clip(maps[k], 0, None).T, origin="lower", cmap=cmap, vmin=0, vmax=5, extent=[x0, x1, y0, y1])
        tx, ty = np.nonzero(truth)
        ax.scatter(x0 + (tx + 0.5) * 100, y0 + (ty + 0.5) * 100, s=0.4, color=INK, alpha=0.5)
        ax.set_xlim(-5200, 5600); ax.set_ylim(-5600, 2000)
        ax.set_title(title, fontsize=10); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    fig.suptitle("Held-out loop drive 400: blue = occupied evidence, black dots = the real walls and furniture",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig("results/step8_maps.png", dpi=150)


if __name__ == "__main__":
    main()
