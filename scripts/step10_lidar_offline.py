"""Step 10 (offline): what would a cheap 2-D lidar buy the SLAM of step 8?

Fresh held-out loop drives 600-609 (origin -> n1..n6 -> origin, realistic floor). Each
drive is logged once; a simulated 360-ray lidar scan is generated at the same moments
as the sonar readings, so both sensors see exactly the same drive. Replayed through:
  pose:  dead reckoning | sonar SLAM (step 8) | lidar SLAM
  map:   sonar / lidar at TRUE poses (sensor ceiling) | sonar SLAM | lidar SLAM
for both the lab motion model and raw odometry.

Map quality on the 100 mm grid: precision (occupied cells within 200 mm of a real
surface) and recall, measured against ONE common reference - the real surfaces the
lidar could see from the true path - so the two sensors are compared on the same cells.
The lidar SLAM temper (0.02) was chosen on tuning loops 100-103 and frozen.
Writes results/step10_lidar_offline.json and results/step10_maps.png.
"""
import json
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from wayfinder.estimation import OdometryEstimator, RawOdometry  # noqa: E402
from wayfinder.experiments import replay, run_route_with_estimator  # noqa: E402
from wayfinder.lidar import LidarSLAM, lidar_scans_for_log  # noqa: E402
from wayfinder.ml.odometry_learning import load_models  # noqa: E402
from wayfinder.plotting import INK, SURFACE, plt, style  # noqa: E402
from wayfinder.robot import Pose, realistic_floor  # noqa: E402
from wayfinder.slam import GridSLAM, map_quality, true_occupancy  # noqa: E402
from wayfinder.world import REPORT_NODES, report_map  # noqa: E402

SEEDS = range(600, 610)
LOOP = np.vstack([REPORT_NODES[:6], [[0.0, 0.0]]])
sys.path.insert(0, os.path.dirname(__file__))
from step8_slam_offline import map_along  # noqa: E402


def replay_lidar(log, est, scans):
    est.reset(Pose(0.0, 0.0, 0.0))
    err = []
    for (eL, eR), z, (x, y, _) in zip(log["enc"], scans, log["true"]):
        est.correct(z)
        est.predict(eL, eR, 0.1)
        err.append(np.hypot(est.pose.x - x, est.pose.y - y))
    return np.array(err)


def lidar_map_along(poses, scans):
    m = LidarSLAM(RawOdometry(), [1.0, 1.0, 0.001], n_particles=1)
    m.reset(Pose(0.0, 0.0, 0.0))
    for k, (p, z) in enumerate(zip(poses, scans)):
        if k % 5 == 0:
            m.P[0] = p
            m._integrate_all(z)
    return m.L[0]


def job(seed):
    _, lab, noise = load_models("models/odometry_realistic.npz")
    world = report_map()
    log = run_route_with_estimator(seed, OdometryEstimator(RawOdometry()), params=realistic_floor(),
                                   nodes=LOOP, max_time=500).log
    scans = lidar_scans_for_log(log, world, seed=seed)
    truth_poses = np.vstack([[0.0, 0.0, 0.0], log["true"][:-1]])
    g_sonar = map_along(log, truth_poses)
    L_lidar = lidar_map_along(truth_poses, scans)
    truth = true_occupancy(world, g_sonar)
    observed = np.abs(L_lidar) > 0.3            # common reference: what the lidar could see
    res = {"ticks": len(log["enc"]),
           "map_true_poses": {"sonar": map_quality(g_sonar.L > 1.0, truth, observed),
                              "lidar": map_quality(L_lidar > 1.0, truth, observed)}}
    maps = {"sonar_true": g_sonar.L, "lidar_true": L_lidar}
    for mname, model, key in (("lab", lab, "learned"), ("raw", RawOdometry(), "raw")):
        base = np.maximum(1.5 * noise[key], [1.0, 1.0, 0.002])
        dr = replay(log, OdometryEstimator(model))
        sonar = GridSLAM(model, base, seed=0)
        se = replay(log, sonar)
        lidar = LidarSLAM(model, base, seed=0)
        le = replay_lidar(log, lidar, scans)
        res[mname] = {
            "pose_error_mean_mm": {"dead reckoning": float(dr.mean()), "sonar SLAM": float(se.mean()),
                                   "lidar SLAM": float(le.mean())},
            "pose_error_end_mm": {"dead reckoning": float(dr[-1]), "sonar SLAM": float(se[-1]),
                                  "lidar SLAM": float(le[-1])},
            "map_sonar_slam": map_quality(sonar.L[sonar.best] > 1.0, truth, observed),
            "map_lidar_slam": map_quality(lidar.L[lidar.best] > 1.0, truth, observed),
        }
        if seed == SEEDS[0]:
            maps[f"sonar_slam_{mname}"], maps[f"lidar_slam_{mname}"] = sonar.L[sonar.best], lidar.L[lidar.best]
    first = seed == SEEDS[0]
    return seed, res, (maps if first else None), (truth if first else None)


def mean_of(runs, *path):
    vals = []
    for r in runs.values():
        v = r
        for p in path:
            v = v[p]
        vals.append(v)
    return float(np.mean(vals))


def main():
    with Pool(os.cpu_count() or 2) as p:
        out = p.map(job, SEEDS, chunksize=1)
    runs = {s: r for s, r, _, _ in out}
    maps = next(m for _, _, m, _ in out if m is not None)
    truth = next(t for _, _, _, t in out if t is not None)
    pr = ("precision", "recall")
    summary = {"map_true_poses": {s: {k: mean_of(runs, "map_true_poses", s, k) for k in pr} for s in ("sonar", "lidar")}}
    for m in ("lab", "raw"):
        est = ("dead reckoning", "sonar SLAM", "lidar SLAM")
        summary[m] = {
            "pose_error_mean_mm": {k: mean_of(runs, m, "pose_error_mean_mm", k) for k in est},
            "pose_error_end_mm": {k: mean_of(runs, m, "pose_error_end_mm", k) for k in est},
            "lidar_better_than_sonar_runs": int(sum(r[m]["pose_error_mean_mm"]["lidar SLAM"]
                                                    < r[m]["pose_error_mean_mm"]["sonar SLAM"] for r in runs.values())),
            "lidar_better_than_dr_runs": int(sum(r[m]["pose_error_mean_mm"]["lidar SLAM"]
                                                 < r[m]["pose_error_mean_mm"]["dead reckoning"] for r in runs.values())),
            "map_sonar_slam": {k: mean_of(runs, m, "map_sonar_slam", k) for k in pr},
            "map_lidar_slam": {k: mean_of(runs, m, "map_lidar_slam", k) for k in pr},
        }
    json.dump({"seeds": list(SEEDS), "summary": summary, "runs": {str(k): v for k, v in runs.items()}},
              open("results/step10_lidar_offline.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))
    figure(maps, truth)


def figure(maps, truth):
    style()
    cmap = LinearSegmentedColormap.from_list("occ", [SURFACE, "#9fc1ea", "#1d4f91"])
    panels = [("sonar_slam_raw", "Sonar SLAM's own map (raw odometry)"),
              ("lidar_slam_raw", "Lidar SLAM's own map (raw odometry)"),
              ("lidar_true", "Lidar at TRUE poses (ceiling)")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    x0, y0, x1, y1 = -7000.0, -7000.0, 7000.0, 7000.0
    for ax, (k, title) in zip(axes, panels):
        ax.imshow(np.clip(maps[k], 0, None).T, origin="lower", cmap=cmap, vmin=0, vmax=5, extent=[x0, x1, y0, y1])
        tx, ty = np.nonzero(truth)
        ax.scatter(x0 + (tx + 0.5) * 100, y0 + (ty + 0.5) * 100, s=0.4, color=INK, alpha=0.5)
        ax.set_xlim(-5200, 5600); ax.set_ylim(-5600, 2000)
        ax.set_title(title, fontsize=10); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    fig.suptitle("Held-out loop drive 600, same drive for both sensors: blue = occupied evidence, "
                 "black dots = the real walls and furniture", fontsize=10)
    fig.tight_layout()
    fig.savefig("results/step10_maps.png", dpi=150)


if __name__ == "__main__":
    main()
