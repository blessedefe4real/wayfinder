# 🧭 Wayfinder

**Teaching a Pioneer P3-DX to find its own way.** The navigation stack from my MSc *Mobile Robotics* coursework, rebuilt in Python and checked against the report's own equations, with machine learning on top.

*Wayfinder*: one who finds the way across open water with no map, only the signals they can sense. That's this robot: 8 sonars, two wheel encoders, and a goal.

The original report ([`docs/mobile_robotics_report.pdf`](docs/mobile_robotics_report.pdf), University of Salford, MSc Advanced Control Systems) drove a Pioneer P3-DX in ARIA/MobileSim with Java and OpenCV using three behaviours:

| Report | Equations | Where it lives here |
|---|---|---|
| Odometry waypoint following (nodes n1 to n5) | (1)-(3) | `wayfinder/behaviours.py::OdometryGoTo` |
| Colour-blob tracking and approach (n5 to n6) | (4)-(5) | `tracking_vector`, `approach_vector` |
| Sonar obstacle avoidance and untrap | (6)-(8) | `avoidance_vector`, `collision_vector`, `Subsumption` |
| Subsumption architecture (Fig. 3) | n/a | `Subsumption` |
| Mean, covariance, correlation (Section IV) | (9)-(11) | `wayfinder/stats.py` |

The simulator (`robot.py`, `sensors.py`, `world.py`) models the P3-DX's differential drive, its 8-sonar front ring (±90°, ±50°, ±30°, ±10°), a 640 px blob camera, and **noisy wheel encoders**. Because it has ground truth, it measures something MobileSim logs couldn't: how far odometry drifts from reality.

## Quick start

```bash
pip install -r requirements.txt
pytest                                    # 26 tests: eqs (1)-(11), report tables, simulator
python scripts/run_report_experiments.py  # re-runs the report's 10+10 trials   (~10 s)
python scripts/train_nav_policy.py        # trains the learned navigator        (~20 min on 2 cores)
python scripts/benchmark_navigation.py    # 3 controllers x 200 unseen rooms    (~3 min)
python scripts/plot_training.py
```

Pure NumPy, no GPU and no deep-learning framework needed, so it runs on a laptop.

## Reproducing the report

![report route](results/report_experiments.png)

| Odometry phase (10 runs) | Report (MobileSim) | Wayfinder sim |
|---|---|---|
| Mean final distance to n5 | 90.42 mm | 95.1 mm |
| Mean time | 141.2 s | 139.1 s |
| Collisions | 0 | 0 |
| **Real position error at "arrival"** | *not measurable* | **352 mm mean, 455 mm max** |

With a 0.25% wheel-diameter mismatch the robot *believes* it is within 100 mm of n5 but is really ~35 cm away (`results/odometry_drift.png`). This is the gap ML feature #2 targets.

### A correction to Section IV

The tests recompute the statistics from the report's own tables (Figs. 5 and 8). Means, SDs and covariances all match, but **a correlation coefficient must lie in [-1, 1]**. The report divides both covariances by 1.75 (σ_d·σ_t of the odometry phase only) and prints **9.77** for tracking.

| Pearson r(d, t) | Printed in report | Correct, from the same tables |
|---|---|---|
| Odometry | -0.84 | **-0.75** |
| Tracking | 9.77 | **+0.58** |

The report's conclusions still hold (negative relationship for odometry, positive for tracking); only the magnitudes change. A test also confirms that the tables' d column is exactly eq. (2) between each logged pose and the Figure 4 node.

## ML feature #1: a learned navigation policy ✅

**The problem.** The report's own conclusion is that the reactive behaviours struggle once things get harder. To test that, `wayfinder/ml/nav_env.py` (a standard **Gymnasium** env) generates random 8 m × 8 m rooms with 5-10 obstacles and sometimes a wall stub. The robot must reach a goal 4 m+ away within 60 s using only what the real P3-DX has: 8 sonar ranges and the goal position relative to its **odometry** estimate.

**The method.** A 13→32→32→2 tanh neural network maps sonar and goal to wheel speeds [vL, vR]. It is trained with **evolution strategies** (`wayfinder/ml/es.py`, after Salimans et al. 2017, OpenAI): antithetic Gaussian perturbations, rank-normalised fitness on shared random rooms, and Adam. Like policy-gradient RL it learns from reward alone, but needs no backprop or GPU. Reward is progress to the goal, minus a time and proximity penalty, ±20 for goal or collision.

**A fair opponent.** Both baselines are grid-tuned on validation rooms 1000-1059 (`y_a` ∈ {250, 350, 500}, hold ∈ {4, 8}):
- *Report subsumption*: exactly eqs. (6)-(8) over odometry go-to-goal.
- *Tuned subsumption*: the same, plus a "bypass" (drive forward 2 s after each avoid turn). This is my improvement, not in the report, and it roughly doubles success.

![training](results/es_training_curve.png)

### Results on 200 unseen rooms (seeds 5000-5199)

![benchmark](results/nav_benchmark.png)

| Controller | Reached goal | Collided | Timed out | Time to goal | Path efficiency |
|---|---|---|---|---|---|
| Report subsumption | 36.0% | 0.0% | 64.0% | 18.5 s | 0.99 |
| Tuned subsumption | 70.5% | 0.5% | 29.0% | 23.6 s | 0.90 |
| **Learned policy (ES)** | **81.0%** | 9.5% | 9.5% | 28.4 s | 0.80 |

![examples](results/nav_examples.png)

**What this shows, honestly:**
- The report's controller never crashes, but it **stalls in 64% of rooms**. Avoid turns it away, go-to-goal turns it straight back, and it oscillates in front of the obstacle forever (rooms 5012, 5043). This is the classic local-minimum problem of reactive navigation.
- The learned policy reaches the goal **2.25× as often** as the report's controller and beats the tuned one by 10.5 points. It swings smoothly round clutter instead of turning on the spot.
- **But it collides in 9.5% of rooms.** Diagnosis (every one of the 19 crashes): all happen while driving forward, with the obstacle at 50-80° to the side. It cuts corners and clips obstacles with the side of its body. A simple eq. (7) safety layer on top did not fix this reliably, so it is the first job of Phase 2.
- Room 5020: all three end up circling *near* the goal, because odometry drift means "the goal" is in the wrong place. Learning can't fix a sensor it trusts blindly, which is the case for ML feature #2.

## Roadmap: where AI/ML goes next

| Phase | Improvement | Report weakness it addresses |
|---|---|---|
| 1 ✅ | **Learned navigation policy** (ES neural network) vs subsumption | Reactive behaviours stall in clutter |
| 2 | **Safe RL**: clearance-aware reward, collision-prediction model from sonar history, learned policy as the task layer under a safety layer | 9.5% side-swipe collisions |
| 3 | **Learned odometry correction**: EKF + ML model (GBM/LSTM) trained on sim ground truth to predict and cancel encoder drift; sonar scan-matching for landmark updates | 35 cm drift; the report's "wheel slippage and sensor noise" |
| 4 | **Deep-learning target tracking**: CNN detector (YOLO-class) in place of colour thresholds, plus a Kalman/learned motion predictor that keeps following when the blob leaves the frame | Tracking phase "hampered by sensor and recognition limits" |
| 5 | **Sim-to-real**: domain randomisation, PPO via Stable-Baselines3 on the same Gymnasium env, ROS 2 bridge to a real P3-DX | Results so far are simulation-only |

## Layout

```
wayfinder/        world, robot, sensors, behaviours (eqs 1-8), stats (eqs 9-11), experiments
wayfinder/ml/     nav_env (Gymnasium), policies (subsumption pilot, NumPy MLP), es (trainer)
scripts/           reproduce report, train, benchmark, plot
tests/             26 tests against the report's equations and tables
models/            trained policy weights (es_nav_policy.npz, 1,570 parameters)
results/           JSON metrics and figures
```

## Notes and assumptions

- Eq. (8)'s untrap vector is only partly legible in the report. It is implemented as reverse-then-random-spin, triggered by no forward progress over 5 s. Pure rotations at waypoints don't count as "stuck".
- `hold_steps` (keep an avoid turn for a few ticks) is not in the report; without it eq. (7) dithers in front of flat walls.
- In the tracking reproduction a simulated person carries the blob to n6. Its final distance is to the blob (stand-off ≈ y_a), so it isn't comparable with the report's d column.
- Results are from simulation with a seeded RNG; every number here is regenerated by the scripts above.
