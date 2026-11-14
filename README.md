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
pytest                                    # 36 tests: eqs (1)-(11), report tables, simulator, step 2
python scripts/run_report_experiments.py  # re-runs the report's 10+10 trials        (~10 s)

# step 1: learned navigator v1                                                     (~20 min, 2 cores)
python scripts/train_nav_policy.py --generations 150
# step 2: v2 = v1 + sonar memory + safe reward (warm start)                        (~15 min)
python scripts/train_nav_policy.py --memory --reward safe --init-from models/es_nav_policy.npz \
    --collision-weight 3 --lr 0.02 --sigma 0.05 --generations 100 \
    --out models/es_nav_policy_v2.npz --log results/es_v2_training_log.json
python scripts/train_safety_critic.py     # learned collision-risk critic for v2   (~7 min)

python scripts/benchmark_navigation.py    # 5 controllers x 200 unseen rooms       (~1 min)
python scripts/analyse_safety.py          # shield sweep + crash diagnosis         (~1 min)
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

With a 0.25% wheel-diameter mismatch the robot *believes* it is within 100 mm of n5 but is really ~35 cm away (`results/odometry_drift.png`). This is the gap roadmap phase 3 targets.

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

| Controller | Reached goal | Collided | Timed out | Time to goal | Path efficiency |
|---|---|---|---|---|---|
| Report subsumption | 36.0% | 0.0% | 64.0% | 18.5 s | 0.99 |
| Tuned subsumption | 70.5% | 0.5% | 29.0% | 23.6 s | 0.90 |
| **Learned v1** | **81.0%** | 9.5% | 9.5% | 28.4 s | 0.80 |

![examples](results/nav_examples.png)

**What this shows, honestly:**
- The report's controller never crashes, but it **stalls in 64% of rooms**. Avoid turns it away, go-to-goal turns it straight back, and it oscillates in front of the obstacle forever (rooms 5012, 5043). This is the classic local-minimum problem of reactive navigation.
- The learned policy reaches the goal **2.25× as often** as the report's controller and beats the tuned one by 10.5 points. It swings smoothly round clutter instead of turning on the spot.
- **But it collides in 9.5% of rooms.** Diagnosis (every one of the 19 crashes): all happen while driving forward, with the obstacle at 50-80° to the side. It cuts corners and clips obstacles with the side of its body. A simple eq. (7) safety layer on top did not fix this reliably, so it became step 2.
- Room 5020: all three end up circling *near* the goal, because odometry drift means "the goal" is in the wrong place. Learning can't fix a sensor it trusts blindly, which is the case for roadmap phase 3.

## ML feature #2: safe navigation ✅

**Why v1 crashed.** The P3-DX's front sonars sit at 0°, ±10°, ±30°, ±50° and ±90°, each seeing a cone of about ±12.5°. Between the 50° and 90° beams, roughly **62°-78° on each side is blind**, and there are no rear sonars at all. Every one of v1's 19 crashes was the robot's flank meeting an obstacle at 50-80°: it was steering through the blind gap. A test (`test_sonar_ring_has_blind_gaps_where_v1_crashed`) reproduces it.

Three ideas were tried; each is measured separately below.

1. **Sonar memory** (`wayfinder/ml/sonar_memory.py`). Every echo from the last 2 s is stored in the odometry frame and summarised as the nearest remembered obstacle in 12 × 30° sectors *all round* the robot. An obstacle seen by the 50° sonar a moment ago is still "there" after it slides into the blind gap. It's a tiny local map rather than a learned component, but it changes what the network can know. Odometry drift over 2 s is millimetres.
2. **Safety-aware reward + fine-tuning** (`NavEnv(memory=True, reward="safe")`). The crash penalty rises from 20 to 50, and a penalty grows as the true body clearance drops below 250 mm. The simulator knows that clearance even where the sonars are blind; the policy never sees it. v2 is **warm-started** from v1: the 12 new inputs get zero weights, so it starts as an exact copy of v1 (there's a test for this). ES then fine-tunes it, and checkpoints are scored as *success − 3 × collision rate*.
3. **A learned safety critic + shield** (`wayfinder/ml/safety.py`). A 27→64→64→1 neural network predicts *P(collision within 1 s | observation, action)*. It is trained on 1.2 M labelled ticks from 2,400 rooms of v2 driving with random exploration bursts. When the critic says the policy's action is risky, the shield swaps in the safest of 12 alternatives (slow down, arc away, spin, back off). It is the report's subsumption idea, with the hand-written avoid layer replaced by a learned one.

![v2 training](results/es_v2_training_curve.png)

v2 training was stopped at generation 78 of 100; validation had stopped improving after generation 55, and the checkpoint used is generation 70 (95% success, 0 crashes on validation).

### Results on the same 200 unseen rooms

![benchmark](results/nav_benchmark.png)

| Controller | Reached goal | Collided | Timed out | Median closest approach | Time to goal |
|---|---|---|---|---|---|
| Report subsumption | 36.0% | 0.0% | 64.0% | 179 mm | 18.5 s |
| Tuned subsumption | 70.5% | 0.5% | 29.0% | 175 mm | 23.6 s |
| Learned v1 (step 1) | 81.0% | 9.5% | 9.5% | 294 mm | 28.4 s |
| **Learned v2 (memory + safe reward)** | **84.5%** | **2.0%** | 13.5% | **395 mm** | 25.2 s |
| Learned v2 + safety critic | 83.0% | 3.0% | 14.0% | 395 mm | 25.2 s |

![step 2 examples](results/nav_examples_step2.png)

**What this shows, honestly:**
- **Memory + safe reward is the win:** crashes fall from 9.5% to 2.0% (19 → 4 rooms) and success *rises* from 81% to 84.5%. v2 keeps 10 cm more clearance (median 395 mm vs 294 mm) and is 3 s faster to the goal. Safety and performance did not trade off.
- **The learned critic did not help.** It ranks risk well (validation AUC 0.95), but with the base policy this safe, crashes are rare: only 630 positive ticks in 1.2 M, and 5.5% precision at p = 0.5. On 400 validation rooms (`results/safety_analysis.json`) the shield's best threshold changed v2's crash rate from 1.5% to 1.0%, and other thresholds made it worse. It mostly *moves* crashes between rooms rather than preventing them. On the test rooms it costs 1.5 points of success and adds two crashes. It stays in the code as a documented negative result and is **not** the recommended controller.
- **What's left:** v2's 4 test crashes (and 6 in validation) are almost all the same pattern at a smaller scale. 9 of 10 hit while driving forward with the obstacle at 26-82° to the side; 1 hit while reversing into something behind (no rear sonars). Memory only helps with obstacles the robot has already seen, and something that enters the blind gap sideways never is. The real P3-DX's fixes are hardware: its optional rear sonar ring and bump panels.

## Roadmap: where AI/ML goes next

| Phase | Improvement | Report weakness it addresses |
|---|---|---|
| 1 ✅ | **Learned navigation policy** (ES neural network) vs subsumption | Reactive behaviours stall in clutter |
| 2 ✅ | **Safe navigation**: sonar memory, safety-aware reward, warm-started fine-tuning (v2); learned safety critic + shield (tested, did not help) | 9.5% → 2.0% collisions, success 81% → 84.5% |
| 2b | Follow-ups: rear-sonar / bumper sensor model, model-based shield that sweeps the robot's footprint through the sonar-memory map, critic trained on many more crash examples (or ensembles) | Remaining 2% flank and reverse contacts |
| 3 | **Learned odometry correction**: EKF + ML model (GBM/LSTM) trained on sim ground truth to predict and cancel encoder drift; sonar scan-matching for landmark updates | 35 cm drift; the report's "wheel slippage and sensor noise" |
| 4 | **Deep-learning target tracking**: CNN detector (YOLO-class) in place of colour thresholds, plus a Kalman/learned motion predictor that keeps following when the blob leaves the frame | Tracking phase "hampered by sensor and recognition limits" |
| 5 | **Sim-to-real**: domain randomisation, PPO via Stable-Baselines3 on the same Gymnasium env, ROS 2 bridge to a real P3-DX | Results so far are simulation-only |

## Layout

```
wayfinder/         world, robot, sensors, behaviours (eqs 1-8), stats (eqs 9-11), experiments
wayfinder/ml/     nav_env (Gymnasium), policies (subsumption pilot, NumPy MLP), es (trainer),
                   sonar_memory, safety (risk critic + shield)
scripts/           reproduce report, train policy / critic, benchmark, safety analysis, plots
tests/             36 tests: report equations and tables, simulator, step 2 (incl. gradient check)
models/            es_nav_policy.npz (v1, 1,570 params), es_nav_policy_v2.npz (v2, 1,954 params),
                   safety_critic_v2.npz
results/           JSON metrics, training logs and figures
```

## Notes and assumptions

- Eq. (8)'s untrap vector is only partly legible in the report. It is implemented as reverse-then-random-spin, triggered by no forward progress over 5 s. Pure rotations at waypoints don't count as "stuck".
- `hold_steps` (keep an avoid turn for a few ticks) is not in the report; without it eq. (7) dithers in front of flat walls.
- In the tracking reproduction a simulated person carries the blob to n6. Its final distance is to the blob (stand-off ≈ y_a), so it isn't comparable with the report's d column.
- Results are from simulation with a seeded RNG; every number here is regenerated by the scripts above.
