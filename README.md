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

![mission replay](docs/media/wayfinder_mission.gif)

*v1.2 on held-out run 801: no map given, furniture moved. Left, what is really there (blue = true pose, dashed orange = the robot's estimate); right, the map the robot builds with its lidar. Full-quality video: [`docs/media/wayfinder_mission.mp4`](docs/media/wayfinder_mission.mp4); made by `scripts/replay_record.py` + `scripts/replay_render.py`.*

## Paper

A preprint draft is in [`paper/main.pdf`](paper/main.pdf) (LaTeX source in `paper/`): *What Does a Classic Mobile-Robot Mission Need? A Held-Out Simulation Study of Learned and Probabilistic Components for a Pioneer P3-DX.* Build it with `cd paper && latexmk -pdf main.tex`. If you use this work, see [`CITATION.cff`](CITATION.cff).

## Results at a glance

Every number below comes from runs the method was **not tuned on** (held-out seeds or unseen rooms); details are in each step's section.

| Step | What the report's robot did | What Wayfinder adds | Result |
|---|---|---|---|
| 1-2 Navigation | Subsumption: 36% of unseen rooms | Learned ES policy + sonar memory + safe reward | **84.5%** reached goal, 2% collisions |
| 3 Localisation | Odometry: 35-60 cm off, unmeasured | Learned odometry + Monte Carlo localisation | belief within **~5 mm**; 94 mm true error at n5 |
| 4 Target | Colour threshold: 10% in hard conditions | NumPy CNN + Kalman tracker | **100%** in hard conditions |
| 5 Mission | 0% of hard missions | Everything integrated | **100%** of hard missions |
| 6 Safety + map upkeep | 49 collisions under stress | Swept-path envelope, evidence-grid map, robust MCL | stress missions 10% → **85%**, **0** collisions |
| 7 Self-calibration | Needs a lab | Motion model learned online from MCL | uncalibrated start matches lab-calibrated (93% vs 93%) |
| 8 SLAM | Needs a given map | Sonar occupancy-grid SLAM | **80%** of hard missions with no map (95% with one) |
| 9 Lost-aware safety | | Pose-free guard + lost detector | ❌ didn't help: with sonar alone, its own map drifts with it |
| 10 Lidar (offline) | | Simulated 2-D lidar SLAM | error from raw odometry 595 → **94 mm** (sonar: 364 mm) |
| 11 Lidar missions | | Lidar SLAM in the full mission + progress watchdog | no map, unseen wheels: 5% → **90%**, 0 collisions |
| 12 Lidar safety | | Live-scan safety envelope, backing out, stale-echo rule | no map, moved furniture: 45% → **90%** |
| 13 Lidar person tracking | | Person followed in the lidar too, camera-confirmed | map kept while following (37% → 60-84% recall), ~30 s faster |

**Recommended stacks:** `WAYFINDER_V7_RAW` when a map exists (the ROS 2 bridge default); `WAYFINDER_V13` (lidar SLAM, lidar safety and lidar person tracking) when there is no map, which also works from uncalibrated wheels. The ROS 2 bridge runs either (`-p stack:=v0.7` or `v1.3`). Sonar-only SLAM (`WAYFINDER_V8`) is only reliable on wheels it was calibrated on.

## Quick start

```bash
pip install -e ".[gym,test]"     # or: pip install -r requirements.txt
pytest                                    # 111 tests: eqs (1)-(11), report tables, simulator, steps 2-13
python scripts/run_report_experiments.py  # re-runs the report's 10+10 trials        (~10 s)

# step 1: learned navigator v1                                                     (~20 min, 2 cores)
python scripts/train_nav_policy.py --generations 150
# step 2: v2 = v1 + sonar memory + safe reward (warm start)                        (~15 min)
python scripts/train_nav_policy.py --memory --reward safe --init-from models/es_nav_policy.npz \
    --collision-weight 3 --lr 0.02 --sigma 0.05 --generations 100 \
    --out models/es_nav_policy_v2.npz --log results/es_v2_training_log.json
python scripts/train_safety_critic.py     # learned collision-risk critic for v2   (~7 min)

python scripts/benchmark_navigation.py    # 5 controllers x 200 unseen rooms       (~1 min)
python scripts/step3_localisation.py      # step 3: learn odometry, MCL, route tests (~1 min)
python scripts/train_target_cnn.py        # step 4: render 22k frames, train the CNN (~12 min)
python scripts/step4_tracking.py          # step 4: detection + closed-loop tracking (~3 min)
python scripts/step5_mission.py           # step 5: full mission, ablations, stress test (~8 min)
python scripts/step6_evaluation.py        # step 6: 400 missions on held-out runs (~65 min, resumable)
python scripts/step6_map_figure.py 200    # step 6: what map maintenance did in one run
python scripts/step7_evaluation.py        # step 7: 300 missions on held-out runs (~50 min, resumable)
python scripts/step7_calibration.py       # step 7: did the robot learn its wheels? (~15 min)
python scripts/step8_evaluation.py        # step 8: 300 missions without a map (~1.5 h, resumable)
python scripts/step8_slam_offline.py      # step 8: SLAM pose accuracy and map quality (~10 min)
python scripts/step9_evaluation.py        # step 9: 240 missions, lost-aware safety (~1.5 h, resumable)
python scripts/step10_lidar_offline.py    # step 10: lidar vs sonar SLAM on the same drives (~15 min)
python scripts/step11_evaluation.py       # step 11: 300 full missions with lidar SLAM (~50 min, resumable)
python scripts/step12_evaluation.py       # step 12: 240 stress missions, lidar safety (~1.5 h, resumable)
python scripts/step13_evaluation.py       # step 13: 160 missions, lidar person tracking (~40 min, resumable)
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

With a 0.25% wheel-diameter mismatch the robot *believes* it is within 100 mm of n5 but is really ~35 cm away (`results/odometry_drift.png`). Step 3 below closes this gap.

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

## ML feature #3: knowing where it is ✅

**The problem.** The report's route is driven on odometry alone. In simulation, where the truth is known, the robot stops believing it is within 100 mm of n5 while really being **35-60 cm away**. Two error sources pile up: the wheels aren't quite the sizes ARIA assumes, and on a real floor the body **turns less than the wheels say**. Castor scrub and tyre deformation get worse the faster it spins. To test the second effect, the simulator gained an optional *realistic floor* (`realistic_floor()`): the body's turn rate is the wheels' rate × (1 − 0.02·|ω|), about 1.2% under-rotation at the report's turn speed. It's off by default, so steps 1-2 are unchanged.

**What was built** (`wayfinder/estimation.py`, `wayfinder/ml/odometry_learning.py`):
1. **Calibration drives.** 600 short drives of random straights, spins and arcs, logging each 100 ms tick as *(wheel-encoder readings) → (true body motion)*. On a real P3-DX the truth would come from a motion-capture lab or a surveyed track; here the simulator provides it.
2. **Linear calibration.** A least-squares fit of `[v, ω] = A·[eL, eR]`: the classical fix (UMBmark-style). It recovers the wheel-scale errors to within 0.2% (there's a test).
3. **Learned odometry.** The linear model plus a 2→32→32→3 **neural network trained on what the linear model gets wrong** (residual learning, NumPy, weight decay). Its output starts at zero, so it can only add to the classical model. It never has to rediscover the basics.
4. **Monte Carlo Localisation.** A 300-particle filter (Thrun, Burgard & Fox). Particles move with a motion model plus noise sized from the calibration data, and are weighted every 0.5 s by how well their predicted sonar readings, ray-cast in the known map, match the real ones.

Settings were chosen on tuning runs 100-105; the results below are on runs 0-9, which weren't used for any choice.

### Dead reckoning: same logged drives, every estimator (error at the end of the route, mean of 10)

| Motion model | Default floor | Realistic floor |
|---|---|---|
| Raw odometry (ARIA) | 368 mm | 587 mm |
| Linear calibration | 60 mm | 226 mm |
| **Learned odometry** | 61 mm | **102 mm** |

![error over time](results/step3_error_over_time.png)

### Monte Carlo Localisation with the sonar map

| | Default floor | Realistic floor |
|---|---|---|
| MCL + raw odometry | 4 mm | 6 mm |
| MCL + learned odometry | 3 mm | 5 mm |
| *Sonar blackout over the last 40% of the drive:* | | |
| MCL + raw odometry | 110 mm | 116 mm |
| **MCL + learned odometry** | **39 mm** | **37 mm** |

### Closed loop: each estimator drives the report's route (10 runs, all reached n5, 0 collisions)

![arrival error](results/step3_arrival_error.png)

| Estimator in control | How wrong its belief is at "arrival" (default / realistic) | True distance to n5 (default / realistic) |
|---|---|---|
| Raw odometry (the report) | 368 / 587 mm | 417 / 631 mm |
| Linear calibration | 57 / 228 mm | 122 / 231 mm |
| Learned odometry | 54 / 98 mm | 121 / 166 mm |
| MCL + raw odometry | 4 / 5 mm | 95 / 99 mm |
| **MCL + learned odometry** | **3 / 3 mm** | **94 / 95 mm** |

The robot stops once it *believes* it is within y_d = 100 mm (eq. 3), so about 100 mm true distance is the best any estimator can score. With MCL, belief and reality agree to within millimetres.

![paths](results/step3_paths.png)

**What this shows, honestly:**
- **With a map, MCL is what matters.** Sonar against the known map holds the error at about 5 mm for the whole route, whatever motion model it uses, and the robot really arrives where it thinks it is. This alone fixes the report's odometry problem.
- **Learned odometry matters wherever the map can't help:** unmapped areas, featureless stretches, sonar dropouts, or no map at all. In a 40% sonar blackout it keeps MCL's error about 3× lower than the raw model (38 vs 113 mm). Dead reckoning alone on the realistic floor gets 2.2× more accurate than linear calibration (102 vs 226 mm).
- **The neural network only helps when the error isn't linear.** On the default floor, where the error *is* a pair of scale factors, linear calibration is already the right model and the network just matches it (61 vs 60 mm). The network earns its place only on the realistic floor, where turn-rate-dependent scrub is something a linear model can't express. That's the general lesson: learn what the physics model misses, not the physics.
- **Caveats.** The realistic floor is a modelling assumption, not measured data. A real robot would need its own calibration drives (and the map MCL uses). MCL here starts from a known pose; global localisation from an unknown start would need more particles.

## ML feature #4: seeing the target ✅

**The problem.** The report's tracking phase finds the target by **colour thresholding** (OpenCV) and steers with eq. (5): turn if the blob is in the left or right third of the image, otherwise approach. Its conclusion was that tracking was "hampered by sensor and recognition limits". Steps 1-3 used a simplified camera that never produced an image. To test real recognition, step 4 adds a **camera renderer** (`wayfinder/vision/render.py`). It ray-casts 64 × 48 colour frames of walls, furniture and the person carrying the pink-red card, with varied lighting (brightness, colour cast, uneven light), sensor noise, and **look-alike red/pink furniture**: the classic colour-threshold trap.

**What was built:**
1. **The report's detector, tuned fairly** (`vision/colour_detector.py`). An HSV threshold plus largest blob, with thresholds grid-searched on 1,500 clean frames (99.9% correct there), as you would tune it in the lab.
2. **A convolutional neural network** (`wayfinder/ml/cnn.py`), written from scratch in NumPy: 3 conv layers (12-24-32 filters), max-pooling, and a column head shared across the image, 9,994 parameters. It outputs, for each of 16 column bins, "the card is here", or "no card in view". It was trained on 20,000 rendered frames with random lighting and look-alikes (8 epochs, ~11 min on a laptop CPU, 97.3% validation accuracy). Gradients are checked against finite differences in the tests.
3. **A Kalman-filter tracker** (`vision/tracking.py`). It filters the target's bearing (with a constant turn-rate model), predicts through missed frames, and **rejects detections that jump away from the prediction**. With the CNN it considers every column bin above 15% and keeps the one that agrees with the prediction. It steers proportionally instead of by thirds.

### Detection: 1,000 unseen frames per condition

![detection](results/step4_detection.png)

| Condition | Colour threshold: right eq. 5 decision / false alarms | CNN: right eq. 5 decision / false alarms |
|---|---|---|
| Studio light, no look-alikes | 100% / 0% | 99% / 0.5% |
| Varied light, no look-alikes | 89% / 13% | **99% / 0.2%** |
| Studio light, look-alikes | 75% / 27% | **98% / 0.3%** |
| Varied light, look-alikes | 68% / 34% | **97% / 1.0%** |

"Right eq. 5 decision" means the detector's output makes eq. (5) choose correctly between left, centre, right and "nothing there". A false alarm is "I see the card" when it isn't in view.

![frames](results/step4_example_frames.png)

### Closed loop: the report's tracking phase, 10 runs each

The person carries the card from n5 to n6 (report route) or along a dog-leg (turning route). *Clean* means studio light and no look-alikes; *hard* means three red bins beside the route and varied light. A run succeeds if the robot ends stopped in front of the person (within 1.1 m) at the end of the route.

![tracking](results/step4_tracking_success.png)

| Controller | Report route, clean | Report route, hard | Turning route, clean | Turning route, hard |
|---|---|---|---|---|
| Colour + eq. 5 (the report) | 100% | 10% | 100% | 10% |
| Colour + Kalman | 100% | 10% | 100% | 10% |
| CNN + eq. 5 | 100% | 60% | 100% | 100% |
| **CNN + Kalman** | **100%** | **100%** | **100%** | **100%** |

No controller collided in any run.

![paths](results/step4_paths.png)

**What this shows, honestly:**
- **In clean conditions the report's pipeline is perfect**, which matches the report working in MobileSim. Colour thresholding is a sound method when the colour is unique and the light is steady.
- **Look-alikes and changing light break it.** Its false-alarm rate rises to 34%, and in the hard runs it steers to a red bin and parks there (9 of 10 runs fail; about 85% of its "detections" point at the wrong thing). A Kalman filter can't rescue a detector that locks onto the wrong object from the first frame (Colour + Kalman: also 10%).
- **The CNN fixes recognition.** It holds 97-99% across all conditions, with no wrong-object detections in any closed-loop run. It learned what a card held by a person looks like, not just "pink pixels".
- **The Kalman controller fixes a control flaw that has nothing to do with vision.** CNN + eq. 5's four failures on the report route weren't detection errors. With the person in the centre third, eq. (5) never makes small corrections; it drifts beside a red bin, and eq. (4)'s "stop if anything is in front" sees the bin and stops the robot for good, 1.3 m short of the person. Proportional steering turns the bin out of the front sonars and carries on.
- **Caveats.** The frames are rendered, not real camera images: the CNN would need fine-tuning on real frames (sim-to-real, step 5). Neither tracking controller has an avoidance layer (true of the report's tracking phase too), and the Kalman controller passes within about 5 cm of a bin on the report route. Pairing tracking with step 2's safe navigation is the obvious next join.

## Step 5: the whole mission, all together ✅

Steps 1-4 each fixed one weakness in isolation. Step 5 runs **the report's whole mission in one go**: from the origin through n1…n5 by waypoints, then follow the person to n6 and stop in front of them. **Every component is plugged in at once**, and the stack is then put through conditions none of its learned parts ever saw.

**Architecture.** A controller only ever receives an `Observation` (8 sonar ranges, wheel-encoder speeds, a camera frame) and returns two wheel speeds (`wayfinder/interface.py`). The simulator (`SimRobot`) and the ROS 2 bridge both implement that interface, so the same `MissionController` (`wayfinder/mission.py`) runs on either. Each component is a switch:

| Component | Report stack | Wayfinder |
|---|---|---|
| Localisation | raw odometry | MCL + learned odometry (step 3) |
| Navigation | subsumption (eqs. 1-3, 6-8) | v2 learned policy with sonar memory (step 2), eqs. 1-3 for the last 0.4 m |
| Target detection | colour threshold | CNN (step 4) |
| Tracking | eq. 5 thirds | Kalman tracker, track confirmation and loss (step 4) |

**What integration needed** (each found by diagnosing a failure on tuning runs 100-109; the test runs 0-9 weren't used for any choice):
- **Track confirmation and loss.** One false CNN detection on a red bin, while searching, could lock the tracker onto the bin. A track now needs 5 consistent frames to start, and is dropped after 5 s without support.
- **Telling the person from furniture.** The robot stops in front of the person when a sonar echo towards them is *closer than the map predicts*. Furniture is in the map; the person isn't. Without this test, a chair beside the person's path froze the robot (the eq. 4 deadlock again).
- **Safety first.** When anything is within 350 mm of the body, the learned policy has full control until the robot is clear, even if the person briefly leaves the camera's view (the Kalman filter predicts where they went). Otherwise it steers only while the person stays within ±25° of straight ahead.
- **Searching sensibly.** When the person is lost, go to where they were last heading (the furthest point along that bearing that the map says is free, given up after 8 s), then look around. Spinning on the spot failed whenever a bin hid the card from that exact spot.

### Results: 10 test runs per row

**Report conditions:** default floor, studio light, no look-alikes, no extra obstacles (the report's own setting). **Hard mission:** realistic floor (step 3), varied light and three red look-alike bins (step 4), plus two new obstacles, one blocking the n4 → n5 leg and one beside the person's path.

![mission success](results/step5_mission_success.png)

| Stack | Missions completed | True distance to n5 at arrival | Collisions | Mission time |
|---|---|---|---|---|
| *Report conditions* | | | | |
| Report stack | 100% | 416 mm | 0 | 207 s |
| **Wayfinder** | **100%** | **96 mm** | 0 | **138 s** |
| *Hard mission* | | | | |
| Report stack | 0% (stuck at the n4 → n5 obstacle) | n/a | 0 | n/a |
| Wayfinder without MCL | 0% (lost) | n/a | 10 | n/a |
| Wayfinder without learned navigation | 0% (stuck at the n4 → n5 obstacle) | n/a | 0 | n/a |
| Wayfinder without the CNN | 30% | 96 mm | 1 | 250 s |
| **Wayfinder (all steps)** | **100%** | **96 mm** | **0** | 196 s |

![mission paths](results/step5_mission_paths.png)

**What this shows, honestly:**
- **In the report's own conditions both stacks complete every mission.** Wayfinder ends 4× closer to n5 (96 vs 416 mm) and finishes 1/3 faster.
- **In the hard mission, every component is necessary; remove any one and the mission fails.**
  - Without learned navigation, the robot is trapped by the obstacle on the n4 → n5 leg (step 1's avoid/go-to-goal deadlock).
  - Without MCL, raw odometry drifts so far on the realistic floor (scrub grows with the learned policy's faster turns) that the robot never "arrives" at n5; it wanders until it brushes a bin.
  - Without the CNN, the colour detector locks onto look-alike bins (30%).
  - Only all of them together completes the mission: 10/10, no collisions, arriving 96 mm from n5. 96 mm is the y_d = 100 mm stop threshold, i.e. the robot's belief is correct.

### Stress test: conditions none of the learned parts were trained or tuned on

![stress test](results/step5_stress_test.png)

| Change (hard mission, 10 runs each) | Missions completed | Notes |
|---|---|---|
| None | 100% | |
| Camera: 66° lens instead of 60°, mounted 4° off | 90% | CNN never saw a different lens |
| Sonar: 3× noise, 5% missed echoes | 100% | MCL and the policy shrug it off |
| Wheels: different scale errors, 1.75× scrub | 80% | outside the calibrated motion model; 1 collision |
| Light: 1.6× harsher than any training frame | 100% | |
| **Map out of date: every movable item shifted 0.5 m** | **20%** | 4 collisions |
| All of the above at once | 20% | 8 collisions; n5 error 1.3 m |

- **Robust to sensor degradation:** sonar noise, harsher light and a mis-mounted camera barely matter.
- **Fragile to an out-of-date map.** That's the price of relying on it: MCL localises against it, and "is that echo the person?" asks it. In two runs a bin moved to within 12 cm of the n5 waypoint, and the robot clipped it on the final approach.
- **A design gap found by this test:** the final 0.4 m to each waypoint uses eqs. 1-3, which have **no obstacle avoidance**. I found it on the test runs, so it's reported rather than patched and re-scored. Step 6 fixes it.
- **Correction (found in step 6):** the "map out of date" scenario was partly unfair. An audit of its runs showed moved furniture often landing on or right next to the person's path (in some runs the person walks through it) or 12-17 cm from a waypoint. No robot could complete those, so the 20% understates the controller. Step 6 tests the two situations separately and fairly.

### Running on a real P3-DX (ROS 2)

`ros2/wayfinder_bridge.py` is an `rclpy` node that runs `MissionController` on a real robot: sonar point cloud, odometry and camera in; `cmd_vel` out; RosAria / ros2aria topic conventions. Its conversions (`wayfinder/ros_conversions.py`) are unit-tested. **The node itself is untested**, because no ROS 2 or robot was available. `ros2/README.md` lists what must be done first: calibrate odometry on your floor, map your room, and fine-tune the CNN on real frames.

## Step 6: safety and an up-to-date map ✅

Step 5's stress test left two gaps: **no obstacle avoidance on the last 0.4 m to a waypoint**, and **a stale map**, which both localisation and "is that echo the person?" depend on. Step 6 closes both.

**Fair testing first.** Step 5's test runs had already been looked at, so step 6 was developed on tuning runs 100-109 only. The design was frozen (commit `4d351cb`) and then evaluated once on **new held-out runs 200-219**. The stale-map scenario was also split into two fair tests (see the correction above):
- *Furniture moved 0.5 m (passable):* every movable item moves, but stays ≥ 450 mm from the person's path, ≥ 300 mm from walls and furniture, and ≥ 600 mm from waypoints (checked in the tests).
- *Blocked waypoint:* a bin left 12 cm from n5, so n5 can't be reached. Success means stopping safely as close as possible and finishing the mission.

**What was built, and why** (each from a diagnosed failure on the tuning runs):
1. **A safety envelope under every behaviour** (`MissionController._envelope`). Forward motion is allowed only if the strip the body would sweep over the next 150 mm is clear of every echo remembered in the last 2 s; obstacles beside or behind the robot don't count. A first version that banned forward motion whenever *anything* was near the flank caused stalls when passing furniture. When the envelope blocks, the robot spins away from the obstacle (always safe for the round P3-DX) and the learned policy gets 3 s to finish the detour.
2. **Safe give-up on blocked waypoints.** Held back by the envelope for 3 s on a final approach, the robot accepts it is as close as it safely can get and moves on.
3. **Map maintenance** (`wayfinder/mapping.py`): a Bayesian **sonar evidence grid** (log-odds, 100 mm cells) built while driving.
   - Furniture whose footprint the grid sees as empty is removed from the map; unexplained occupied clusters are added.
   - Sonar sees only the near face of an object, so a new object's centre is placed one radius *behind* the echoes.
   - The first version used the textbook-wrong shortcut of marking only each beam's centre line as free. It added ~30 phantom obstacles per run and wrecked localisation; marking the whole cone free fixed that.
   - The grid stops collecting occupied evidence while following the person, so a person standing still never becomes "furniture". It also answers "was that echo already there before?" for the person test.
4. **Robust MCL** (`MCL(rot_noise, trans_noise, augment)`). Unfamiliar wheel errors (2.4× the scale error, 1.75× the scrub) pushed the true pose outside the particle cloud during fast turns. Fixes:
   - motion noise proportional to each tick's rotation and translation (the classic odometry motion model);
   - **Augmented MCL** (*Probabilistic Robotics* §8.3): when the sonar match drops sharply, a few low-weight particles are injected around the estimate. A first version injected almost constantly and made the pose jitter, which the envelope then read as obstacles.

### Held-out results: runs 200-219, 20 missions per bar

![step 6](results/step6_evaluation.png)

| Scenario | v0.5 (step 5) | + safety guard | + map maintenance | **v0.6 (+ robust MCL)** |
|---|---|---|---|---|
| Hard mission | 95% (1 collision) | 100% | 100% | **100%** |
| Furniture moved 0.5 m (passable) | 30% (13 collisions) | 55% | 95% | **85%** |
| Blocked waypoint (bin 12 cm from n5) | 0% (20 collisions) | 100% | 100% | **100%** |
| All step-5 stresses, furniture passable | 10% (15 collisions) | 30% (3) | 30% (3) | **85%** |
| Report conditions | 100% | n/a | n/a | **100%** |

**v0.6 had no collisions in any of its 100 held-out missions** (the step 5 controller had 49 in the same runs). Step 5's own stress runs 0-9, re-run with v0.6 (*not held out*: they exposed the gaps): the stale map went from 20% (4 collisions) to 50% (0), and all stresses together from 20% (8 collisions) to 70% (0).

![map maintenance](results/step6_map_maintenance.png)

**What this shows, honestly:**
- **The safety guard is what removes the collisions.** On its own it takes the blocked waypoint from 0% (every run a collision) to 100%: the robot stops about 35 cm from n5, the closest the bin allows, and finishes the mission. It also turns every collision in the moved-furniture runs into either a success or a safe stop.
- **Map maintenance is what lets the robot finish when furniture has moved:** 55% → 95%. Without it, a moved bin near the person's path looks like "an echo the map can't explain = the person", and the robot parks in front of the bin.
- **Robust MCL is what survives the combined stresses:** 30% → 85%, with n5 error falling from 1.2 m to 73 mm. **It has a cost:** on moved furniture alone, v0.6 scores 85% against guard + map maintenance's 95% (2 runs in 20). I shipped the full v0.6 because it's the only version that holds up when everything goes wrong at once, but the trade-off is real.
- **Limits:**
  - Map maintenance only adds new obstacles it saw during the route phase. Furniture that moved only near the person's walk is removed from the map but not re-added (frozen while tracking).
  - The guard assumes the robot can always spin on the spot, which is true for the round P3-DX, not for a rectangular robot.
  - All of this is still simulation.

## Step 7: the robot calibrates itself ✅

**The problem.** Since step 3 the motion model has come from *calibration drives with ground truth*: on a real robot that means a motion-capture lab, and the calibration goes stale as soon as the floor, tyres or load change. Step 6's robust MCL only *tolerates* wheel errors it wasn't calibrated for.

**The idea: self-supervised learning.** The robot already knows where it is from sonar and the map (MCL). Every 3 s, when localisation is confident, it compares how far the encoders say it moved and turned with what MCL says actually happened, and updates a small correction model on top of whatever motion model it started with (`wayfinder/ml/online_calibration.py`). Every term is a physical error, so the learned values can be checked against the truth:

$$\Delta\theta = k_\omega\,\Delta\theta_{enc} + k_s\,\Delta\theta_{enc}\,|\omega| + k_b\,\Delta x_{enc}, \qquad \Delta x = k_v\,\Delta x_{enc}$$

- **turn scale** $k_\omega$;
- **turn-rate scrub** $k_s$ (equals −scrub coefficient in the simulator);
- **heading drift from unequal wheel sizes** $k_b$, in rad per mm;
- **forward scale** $k_v$.

They're estimated by a Kalman filter over the parameters: recursive least squares with a prior and slow forgetting, so a changing floor is tracked.

**How it was developed (tuning runs 100-109), including what went wrong:**
- The first mission tests showed self-calibration **hurting** (moved furniture 80% → 50%). A unit test with a *perfect teacher* (true poses instead of MCL) then exposed a real bug. A 3 s window can turn more than 180°, and comparing *wrapped* heading changes turned a large turn into a small one the other way. With the fix and a perfect teacher, it recovers the simulator's physics almost exactly (scrub −0.0347 vs true −0.035; drift −1.70×10⁻⁵ vs −1.82×10⁻⁵).
- **Self-supervision is only as good as its teacher.** When furniture has moved, MCL's pose is biased by the stale map, and learning from it corrupts odometry. v0.7 therefore learns only from windows where the sonar **agrees with the map** (≥ 80% of informative beams within tolerance).
- "Adaptive noise" (shrinking MCL's extra motion noise as calibration converges) was tried and **dropped**: it gives up the robustness margin step 6 showed is needed.

The design was frozen (commit `97fefd2`) before evaluation on **new held-out runs 300-319**.

### Did it learn the wheels? Held-out runs 300-309

One hard mission with self-calibration on (no ground truth anywhere). Then a *different* 13 m drive with the same wheels, dead-reckoned with no sonar and no map:

![calibration](results/step7_calibration.png)

| Motion model (median end error, 10 runs) | Wheels as calibrated | **Unseen wheels** (2.4× the scale error, 1.75× the scrub) |
|---|---|---|
| Raw odometry | 605 mm | 450 mm |
| Lab-calibrated (steps 3-6) | 113 mm | **948 mm**: a stale calibration is worse than none |
| **Self-calibrated from raw odometry** | 107 mm | **74 mm** |
| Self-calibrated from the lab model | 77 mm | 132 mm |

Learned from raw odometry in one mission, against the true physics:

| Parameter | Wheels as calibrated: learned / true | Unseen wheels: learned / true |
|---|---|---|
| scrub $k_s$ | −0.019 ± 0.004 / −0.020 | −0.037 ± 0.003 / −0.035 |
| wheel-size drift $k_b$ (rad/mm) | 8.8 ± 2 × 10⁻⁶ / 7.6 × 10⁻⁶ | −1.6 ± 0.2 × 10⁻⁵ / −1.8 × 10⁻⁵ |

### Does it help the mission? Held-out runs 300-319, 300 missions, no collisions

![step 7](results/step7_evaluation.png)

| Stack | Hard | Moved furniture | Blocked waypoint | All stresses | Unseen wheels | **Pooled (95% CI)** |
|---|---|---|---|---|---|---|
| v0.6 (lab-calibrated) | 100% | 85% | 100% | 80% | 100% | **93%** (86-97%) |
| v0.7 (lab + self-calibration) | 100% | 75% | 100% | 75% | 100% | **90%** (82-95%) |
| **v0.7 from uncalibrated odometry** | 95% | 95% | 100% | 75% | 100% | **93%** (86-97%) |

**What this shows, honestly:**
- **The robot genuinely learns its own wheels**, without ground truth, from one mission. On a new drive, dead reckoning is 6× better than raw odometry (74 vs 450 mm), and the learned scrub and wheel-size drift match the true values.
- **Lab calibration goes stale; self-calibration doesn't.** When the wheels change, the lab model becomes *worse than raw odometry* (948 mm), while self-calibration adapts.
- **Mission success doesn't measurably change.** The three stacks are statistically indistinguishable (Fisher p = 0.6-1.0). Step 6's robust MCL already hides wheel errors well enough that they aren't what limits the mission, so I don't claim a success-rate gain.
- **The practical win: no lab needed.** Starting from **raw, uncalibrated odometry**, v0.7 matches the lab-calibrated stack (93% vs 93%). On a real P3-DX this removes the hardest setup step (motion capture), so the ROS 2 bridge now runs this stack by default.
- **Limits:**
  - It needs a reasonably correct map to learn from (that's the gate).
  - It learns about 30 windows per mission, so the first minutes run on the starting model.
  - The correction model only has the four physical terms above; anything else, such as a sticking wheel, isn't modelled.

## Step 8: building its own map (SLAM) ✅

**The problem.** Everything since step 3 assumes the robot is **given a map**: MCL localises against it, the person test asks it, and step 7's self-calibration learns from it. Step 8 asks what happens without one.

**What was built** (`wayfinder/slam.py`):
- **`GridMap`**, an occupancy grid with the same `raycast` / `clearance` interface as the hand-made map. MCL's sonar model, the person-versus-furniture test and the search planner work unchanged on a map the robot drew itself.
- **`GridSLAM`**, a **Rao-Blackwellised particle filter** (the FastSLAM / GMapping family). Each of 30 particles is one hypothesis of the robot's path *and its own occupancy grid* built along that path. A wrong path smears its map, predicts later scans badly, and dies out at resampling.
- **Mission integration** (`localisation="slam"`). The controller uses SLAM's best map everywhere it used the given map. While following the person, SLAM only maps free space (step 6's rule), so a person standing still never becomes furniture. The ablation `dr_mapping` maps at dead-reckoned poses, with no particle filter correction.

**The honest constraint:** this is SLAM from **8 sonars**, each a 25° cone. Lidar SLAM sees hundreds of precise rays per scan; here each scan says little. Tuning runs 100-109 showed the consequence clearly:
- SLAM **helps a lot when odometry is poor**: on loops from raw odometry, mean error fell from 558 to 172 mm, a 3.2× improvement in every run.
- It **slightly hurts when odometry is already good** (lab model 119 → 164 mm).
- In the hard mission, SLAM from raw odometry with step 7's self-calibration added didn't help (the robot calibrating against its own map is circular).

The design was frozen (commit `b312fda`) before evaluation on **new held-out runs 400-419**.

### How good are SLAM's poses and maps? Held-out loop drives 400-409

![maps](results/step8_maps.png)

| | Lab odometry: dead reckoning → SLAM | Raw odometry: dead reckoning → SLAM |
|---|---|---|
| Mean position error | 113 → 210 mm (SLAM better in 1/10 runs) | **580 → 314 mm** (SLAM better in 9/10) |
| Map precision / recall | 0.96 / 0.82 → 0.92 / 0.75 | **0.68 / 0.49 → 0.87 / 0.70** |
| *Mapping at the true poses (best possible with these sonars)* | 0.98 / 0.83 | 0.98 / 0.83 |

### Missions with no map: held-out runs 400-419, 300 missions

![step 8](results/step8_evaluation.png)

| Missions completed (median n5 error) | Report conditions | Hard mission | Hard + unseen wheels |
|---|---|---|---|
| v0.7 **given the true map** (reference) | 100% (96 mm) | 95% (98 mm) | 100% (97 mm) |
| **v0.8 SLAM, no map** | 100% (284 mm) | **80%** (176 mm) | 0%, 2 collisions |
| v0.8 SLAM from raw odometry: **no map, no lab** | 100% (189 mm) | 75% (204 mm) | 5%, 9 collisions |
| Dead reckoning + mapping (no map) | 100% (116 mm) | 55% (207 mm) | 0%, 2 collisions |
| Report stack (no map) | 100% (440 mm) | 0% | 0% |

**What this shows, honestly:**
- **The robot can do the mission without being given a map.** In the report's conditions every map-free stack completes every mission. In the hard mission (obstacles, look-alikes, varied light, realistic floor), SLAM completes 80%, against 95% with the true map (p = 0.34) and 55% when mapping with dead reckoning alone (p = 0.18, suggestive rather than proven at 20 runs).
- **No map *and* no lab mostly works:** SLAM from raw, uncalibrated odometry completes 75% of hard missions, and its map is far better than mapping at raw dead-reckoned poses (precision 0.87 vs 0.68). This is SLAM's clearest win: it corrects poor odometry.
- **With good odometry, sonar SLAM adds error** (113 → 210 mm on loops). Eight sonar beams carry less information than a well-calibrated motion model, so SLAM pays off only when odometry is poor.
- **The hard limit: no map plus wrong wheels fails.** With wheels the motion model wasn't calibrated for, every map-free stack fails, some with collisions; with a map, v0.7 handles exactly this case perfectly. A map is what lets the robot notice its odometry is wrong (MCL corrects, step 7 learns). Without one, the map smears along with the path and nothing contradicts it.
  - The collisions also show that the safety envelope assumes odometry is roughly right over 2 s. When the robot is badly lost, its sonar memory is registered at wrong poses.
- **So, in practice:** give the robot a map if you have one (v0.7). Use v0.8 to work without one, but only on wheels whose motion model you trust. A sensible real-robot workflow is to calibrate on a mapped course first (step 7), then explore.

## Step 9: a safety layer that knows when it's lost ❌ (negative result)

**The problem.** Step 8's map-free runs with unseen wheels collided: the swept-path envelope checks the sonar memory, and the memory is registered at poses that are wrong once the robot is lost.

**What was built** (`mission.py`, `lost_aware=True`, stacks `WAYFINDER_V9` and `WAYFINDER_V9_SLAM`):
- **A pose-free guard**: if any of the four front sonars reads under 300 mm, the forward part of the command is removed. It uses raw readings only, so it is right however lost the robot is.
- **A lost detector**: every tick, the sonars are compared with what the map predicts at the believed pose. Only beams where the map predicts an echo count, and a shorter reading (a person, a new obstacle) is neutral. If fewer than half agree over 3 s, the robot is "lost": it slows to 40%, and after 30 s lost it stops and reports a **safe abort** instead of wandering.

The first version of the detector raised false alarms on every SLAM tuning run; the fixed version was frozen (commit `4c096e1`) before evaluation on **new held-out runs 500-519** (240 missions).

![step 9](results/step9_evaluation.png)

| Missions completed | Report conditions | Hard mission | Hard + unseen wheels |
|---|---|---|---|
| v0.7 (map) | 100% | 100% | 100% |
| v0.9 (map, lost-aware) | 100% | 100% | 100% |
| v0.8 SLAM (no map) | 100% | 95% | 0%, 0 collisions |
| v0.9 SLAM (no map, lost-aware) | 100% | 85% | 0%, **1 collision**, 0 safe aborts |

**What this shows, honestly: it didn't work.**
- **The lost detector never fired when it mattered.** With unseen wheels the SLAM robot was 2.8 m from where it thought it was at n5, yet no run aborted. The reason is the step 8 finding in another form: without a given map, the robot compares its sonar against *its own map*, which was drawn at the same wrong poses, so the two agree. **With sonar alone, the robot's own map carries the same drift as its path, so it can't reveal that the robot is lost.** It needs information that doesn't share that drift: a given map, a beacon, a loop closure, or a sensor informative enough that the map constrains the path. Self-referenced checks can work with a good sensor: Roy and Thrun (ICRA 1999) calibrated odometry with no given map by matching consecutive laser scans; steps 10-13 show the lidar doing the same job here.
- **The pose-free guard didn't remove collisions** (1 vs 0; on these seeds even v0.8 didn't collide, so step 8's 2-9 collisions were partly seed luck). Four front sonars at 300 mm don't cover a flank that swings into a table leg while turning.
- **It cost a little**: 85% vs 95% on the hard mission (p = 0.6, not significant), from slowing near obstacles the map did not show.
- With a given map the layer is harmless (identical results) but there was nothing to fix there.
- **So v0.9 is not the recommended stack**; v0.7 (map) and v0.8 (no map, trusted wheels) remain the defaults. The real fix for map-free runs on unknown wheels is better sensing, which is what step 10 measures.

## Step 10: what would a cheap 2-D lidar buy? ✅ (offline)

**The question.** Steps 8 and 9 both ended at the same wall: 8 sonar cones carry too little information for SLAM to correct the robot or to notice it is lost. Before recommending hardware, step 10 measures what a ~$100 2-D lidar (RPLIDAR-A1 class: 360 rays, 1°, 0.15-6 m, 1% range noise) would change.

**What was built** (`wayfinder/lidar.py`):
- **`Lidar2D`**, the simulated scanner, and **`LidarSLAM`**, the step 8 particle filter with a lidar scan model (60 rays for weighting, 180 for mapping) and the textbook narrow-beam inverse sensor model: cells along a ray are free, the hit cell is occupied.
- Each drive is logged once, and lidar scans are generated at the same moments as the sonar readings, so **both sensors see exactly the same drive and the same wheel errors**.
- The one tuning knob (likelihood temper 0.02) was chosen on tuning loops 100-103 and frozen (commit `bdc4b7b`) before running **fresh held-out loops 600-609**.

### Held-out loop drives 600-609 (origin → n1..n6 → origin, realistic floor)

![lidar maps](results/step10_maps.png)
*Drive 600 is shown because it is first, and it is the lidar's worst map of the ten (precision 0.74): a short period of large error early in the loop left smeared walls that the map never forgets.*

| | Dead reckoning | Sonar SLAM (step 8) | **Lidar SLAM** |
|---|---|---|---|
| Mean position error, lab odometry | 128 mm | 184 mm | **76 mm** (better than sonar in 9/10, than DR in 8/10) |
| Mean position error, raw odometry | 595 mm | 364 mm | **94 mm** (better than sonar in 9/10, than DR in 10/10) |
| Map precision / recall, raw odometry | | 0.87 / 0.45 | **0.92 / 0.88** |
| *Mapping at the true poses (sensor ceiling)* | | 0.98 / 0.51 | 1.00 / 0.98 |

Recall is measured on one common reference (the real surfaces a lidar could see from the true path), so sonar's low recall is what it really misses: narrow furniture and anything beyond its cone.

**What this shows:**
- **Lidar turns SLAM from a trade-off into a win.** Sonar SLAM hurt good odometry (128 → 184 mm); lidar SLAM improves it (128 → 76 mm). From raw, uncalibrated odometry it cuts error **6×** (595 → 94 mm), against sonar's 1.6×.
- **The map is close to complete**: recall 0.88 vs 0.45; the sonar ceiling, even at perfect poses, is 0.51.
- **Limits:** this is offline, on loop drives. I did not run full missions with lidar or the unseen-wheels case, and a real lidar has problems the sim lacks (glass, black surfaces, legs of chairs thinner than a ray spacing at range). It is strong evidence for the hardware recommendation, not a closed-loop result.
- **Recommendation for the real robot:** add a 2-D lidar before attempting map-free missions. It is the most direct fix for the failures of steps 8 and 9.

## Step 11: full missions with lidar SLAM ✅

**The question.** Step 10 showed, offline, that a 2-D lidar makes SLAM accurate. Step 11 puts it in the loop: the robot drives the whole mission (route n1..n5, then finds and follows the person to n6) with **no map given**, building its map and localising with the lidar. Obstacle avoidance still uses the sonar, as on the report's robot.

**What was built** (all in `mission.py` / `interface.py`, stacks `WAYFINDER_V11` and `WAYFINDER_V11_RAW`):
- The robot's observation now carries an optional lidar scan, and the controller sends it to the lidar SLAM of step 10 instead of the sonar.
- **Two fixes found on the tuning runs (100-105)**, both from diagnosing failures, not from trial and error:
  - With unseen wheels, every failure looked the same: on the 5.7 m leg to n5 the heading drifted faster than the particle filter's spread could follow, the robot ended up ~0.5 m north of where it believed, and pushed against a bin. The heading noise of the particles was doubled (0.05 → 0.1).
  - The robot then sat there for the rest of the mission because step 6's "give up a blocked waypoint" only applies within 0.4 m. A **progress watchdog** now gives up any waypoint the robot is within 1.5 m of but has not got 10 cm closer to in 30 s. At n5 this hands over to the camera search, which doesn't need an exact position.
- Design frozen (commit `6324cb3`), then evaluated on **new held-out runs 700-719** (300 missions).

![step 11](results/step11_evaluation.png)

| Missions completed (collisions) | Report conditions | Hard mission | Hard + unseen wheels | Position error at n5, unseen wheels |
|---|---|---|---|---|
| v0.7, given the map | 100% | 95% | 100% | 97 mm |
| v0.8 sonar SLAM | 100% | 90% | 5% (1) | 1,952 mm |
| v0.8 sonar SLAM + watchdog | 100% | 90% | 50% (**9**) | 1,415 mm |
| **v1.1 lidar SLAM** | 100% | **100%** | **90%** (0) | 305 mm |
| v1.1 lidar SLAM, raw odometry | 100% | 90% | 85% (0) | 181 mm |

**What this shows:**
- **Map-free missions now survive unseen wheels: 5% → 90%, with no collisions** (Fisher p < 0.0001). This is the case steps 8 and 9 could not fix.
- **It works even without the lab-calibrated motion model** (85% from raw odometry), so with a lidar the robot needs neither a map nor a calibration session.
- **The watchdog alone is not the fix.** On sonar it completes more missions (50%) but causes 9 collisions (p = 0.001 vs 0 for lidar): it lets a robot that is ~1.5 m lost carry on instead of stalling. It is only safe when localisation is good, which is why it ships only with the lidar stack.
- **Without the wheel problem**, lidar matches having the map (100% vs 95% on the hard mission, not a significant difference).
- **Limits:** the lidar is simulated (no glass, dark surfaces or thin chair legs) and the person and furniture are simple cylinders; 20 runs per cell.

## Step 12: the lidar for safety too ✅

**The question.** Step 11's lidar stack (v1.1) only used the lidar to build its map. In the step 6 stress tests, half its tuning missions failed when the furniture had been moved. Two failures, both found by tracing tuning runs 100-105:
- **A standoff.** The robot stopped for an unexplained echo within 0.5 m in the person's direction (the report's eq. 4 stop), but it was moved furniture. The real person, waiting whenever the robot is more than 2.5 m behind, waited too. Map-based stacks avoid this because step 6's evidence grid recognises the furniture.
- **A dead end.** The robot spun in place for minutes in front of a gap narrower than itself. The safety envelope blocked every forward move, and the sonar can't see behind, so it never backed out.

**What was built** (`mission.py`, stack `WAYFINDER_V12`):
- **Stale-echo rule:** the person walks on whenever the robot is close, so an echo that stays at the same range for 10 s while the robot waits behind it is not the person. It is remembered as furniture, and the pilot drives round it.
- **Lidar safety:** the swept-path check uses the live 360° scan, which is exact and doesn't depend on the position estimate, instead of remembered sonar echoes. If the way forward stays blocked for 10 s and the lidar shows the space behind is clear, the robot backs out.
- **Tried and dropped:** an A* path planner over the lidar map. It found sensible routes, but following them meant turning away from the person, and the camera then lost them. It made no difference on the tuning runs, so it isn't included.
- Design frozen (commit `3be0c10`), then evaluated on **new held-out runs 800-819** (240 missions).

![step 12](results/step12_evaluation.png)

| Missions completed (no collisions in any run) | Hard mission | Hard + unseen wheels | Furniture moved 0.5 m | All step-5 stresses |
|---|---|---|---|---|
| v0.7, given the map | 100% | 95% | 90% | 100% |
| v1.1 lidar SLAM | 95% | 90% | 45% | 70% |
| **v1.2 lidar SLAM + lidar safety** | **100%** | **100%** | **90%** | **85%** |

**What this shows:**
- **With moved furniture, success doubles: 45% → 90%** (Fisher p = 0.006), matching the stack that is given the map.
- **Under all the step 5 stresses at once, 70% → 85%.** That is not statistically significant (p = 0.45), and it is still below the given-map stack's 100% (p = 0.23). With wheel errors, sonar noise and moved furniture together, its position error is ~0.4 m, against 0.1 m with a map.
- **Nothing got worse**, and none of the 240 missions collided.
- **So without a map, v1.2 is the stack to use.** With a good map, v0.7 is still slightly better under heavy stress.

## Step 13: tracking the person in the lidar ✅

**The problem.** The camera, which tells the person from a look-alike bin, only sees ±30°. So whenever the robot turned away to get round something it lost the person, and it had to keep turning back to face them. While following, its map could only clear space, or the person would become furniture, so furniture faded from the map (visible in the replay video). That is also why step 12's path planner had to be dropped.

**What was built** (`wayfinder/lidar_person.py`, stack `WAYFINDER_V13`):
- **Finding the person in the scan:** the scan is split at range jumps, and a cluster counts as a person if it is person-sized (120-420 mm across) and stands in front of what is behind it on both sides. Wall fragments fail that test. The simulated person is a 150 mm cylinder; a real robot would look for a pair of legs instead (the classic leg detector).
- **Identity from the camera:** a lidar track starts only after 3 camera sightings agree on the same cluster, and the camera can correct it later. A constant-velocity Kalman filter on the person's (x, y) then follows them all round, through turns and short occlusions.
- **Furniture filter:** a track that stays still within 1.5 m of the robot for 5 s is furniture, since the person always walks on when the robot is that close. It is dropped and remembered. This moves step 12's stale-echo idea into the tracker.
- **Using the track:** the robot follows the person's tracked position without having to face them, stops for them by their measured distance (eq. 4), and **keeps mapping furniture while following**, leaving out only a 0.5 m circle round the person.
- **Developed in shadow mode first:** on tuning runs 100-105 the tracker ran alongside v1.2 without steering. The final version had no wrong locks in 12 runs; its range to the person was within 6 cm in 95% of ticks.
- **Tried again, still not adopted:** an A* planner to the tracked person, a pure-pursuit path follower, and driving to where the person was last seen when they disappear. Each fix moved the one failing tuning run's failure somewhere new without changing any other run, so I stopped rather than overfit. It stays in the code behind `planner=False`.
- Design frozen (commit `669230d`), then evaluated on **new held-out runs 900-919** (160 missions).

![step 13](results/step13_evaluation.png)

**What this shows:**
- **The map is kept:** at the end of the mission the robot's map holds 60-84% of the real surfaces, against 36-40% (p < 0.0001 in every scenario).
- **Missions finish about 30 s sooner** (13-17%; p ≤ 0.001 in three scenarios, p = 0.11 under all stresses), because the robot no longer stops to face the person.
- **Mission success is no worse and may be slightly better:** 72/80 against 67/80 pooled (p = 0.35, not significant).
- **A correction to step 12:** v1.2's 0 collisions in 240 missions does not hold on these new runs. Both stacks collided once, in the same all-stresses run, while following the person by camera. The lidar track had not started yet, so v1.3 behaved exactly like v1.2 up to that point.
- **So v1.3 is the recommended map-free stack:** at least as reliable as v1.2, faster, and it ends the mission with a usable map.

## Roadmap: where AI/ML goes next

| Phase | Improvement | Report weakness it addresses |
|---|---|---|
| 1 ✅ | **Learned navigation policy** (ES neural network) vs subsumption | Reactive behaviours stall in clutter |
| 2 ✅ | **Safe navigation**: sonar memory, safety-aware reward, warm-started fine-tuning (v2); learned safety critic + shield (tested, did not help) | 9.5% → 2.0% collisions, success 81% → 84.5% |
| 2b | Follow-ups: rear-sonar / bumper sensor model, model-based shield that sweeps the robot's footprint through the sonar-memory map, critic trained on many more crash examples (or ensembles) | Remaining 2% flank and reverse contacts |
| 3 ✅ | **Localisation**: learned odometry (linear calibration + NN residual) and Monte Carlo Localisation with sonar on the map | 35-60 cm drift → robot's belief correct to ~5 mm; the report's "wheel slippage and sensor noise" |
| 4 ✅ | **Seeing the target**: rendered camera, NumPy CNN detector, Kalman bearing tracker with gating | Tracking "hampered by sensor and recognition limits": hard-condition success 10% → 100% |
| 5 ✅ | **Integration**: one hardware-agnostic mission controller with every step plugged in, ablations, stress test, ROS 2 bridge (untested on hardware) | Hard mission: report stack 0% → Wayfinder 100% |
| 6 ✅ | **Safety and an up-to-date map**: swept-path safety envelope, safe give-up on blocked waypoints, sonar evidence-grid map maintenance, robust (augmented) MCL | Held-out: blocked waypoint 0% → 100%, moved furniture 30% → 85%, all stresses 10% → 85%; 49 collisions → 0 |
| 7 ✅ | **Self-calibration**: the motion model is learned online, self-supervised by MCL; no ground truth or lab needed | Lab calibration goes stale (948 mm when wheels change) → 74 mm; uncalibrated start matches lab-calibrated (93% vs 93%) |
| 8 ✅ | **SLAM**: occupancy-grid map + Rao-Blackwellised particle filter; the whole mission without a given map | Hard mission without a map: 80% (vs 95% with one); fixes poor odometry (580 → 314 mm); fails with unseen wheels |
| 9 ❌ | **Lost-aware safety**: pose-free sonar guard, sonar-vs-map lost detector, safe abort | Negative result: without a given map the robot can't tell it is lost (0 aborts, 1 collision); not adopted |
| 10 ✅ | **2-D lidar SLAM** (offline): simulated 360-ray lidar, narrow-beam mapping, same drives as sonar | Raw-odometry error 595 → 94 mm (sonar: 364 mm); map recall 0.45 → 0.88; SLAM now helps good odometry too |
| 11 ✅ | **Full missions with lidar SLAM**, heading noise 0.1, progress watchdog | No map + unseen wheels: 5% → **90%**, 0 collisions; 85% even from raw odometry |
| 12 ✅ | **Lidar for safety** (live-scan envelope, backing out) + stale-echo rule; ROS 2 `/scan` input | Moved furniture 45% → **90%**; all stresses 70% → 85%; 0 collisions in 240 missions |
| 13 ✅ | **Person tracking in the lidar**, camera-confirmed; map kept while following | Map recall at the end 37% → 60-84%; missions ~30 s faster; success 84% → 90% pooled (n.s.) |
| next | Real leg detection on real scans; closing the all-stresses gap (80% vs 100% with a map); scan-matching proposals; **real-camera fine-tuning** of the CNN; **PPO / SAC** with a deep-learning framework; run the ROS 2 bridge on a real P3-DX | See "What was not done, and why" |

## What was not done, and why

- **No real P3-DX.** Everything is simulated. The ROS 2 bridge (`ros2/`) compiles against the standard message types and its conversions are unit-tested, but it has never driven real hardware. Expect re-tuning of sonar noise, scrub and timing on a real robot.
- **The CNN was never trained on real camera images.** It learned from rendered frames with varied lighting and look-alikes; real frames (motion blur, auto-exposure, other colours) need fine-tuning on a small labelled set.
- **No PPO / SAC / deep-learning framework.** PyTorch could not be installed in the build environment (its CUDA wheels are ~3 GB and the CPU index was unreachable), so policies are trained with evolution strategies and networks are hand-written NumPy with gradient-checked backprop. ES worked well at this scale; a gradient-based RL comparison is still open.
- **The lidar is simulated** (steps 10-12). The ROS 2 bridge now takes a real `/scan`, and its wiring is tested with fake ROS modules, but it has not run under real ROS 2.
- **Step 9's lost-aware layer did not work** and is kept only as a documented negative result.
- Seeds and sample sizes: mission comparisons use 20 held-out runs per cell, so differences under ~25 points are usually not significant (Fisher p values are quoted where it matters).

## Layout

```
wayfinder/         world, robot, sensors, behaviours (eqs 1-8), stats (eqs 9-11), experiments,
                   estimation (motion models, MCL particle filter), mapping, slam, lidar,
                   interface + mission (hardware-agnostic controller), vision/
wayfinder/ml/     nav_env (Gymnasium), policies (subsumption pilot, NumPy MLP), es (trainer),
                   sonar_memory, safety (risk critic + shield), mlp, odometry_learning
scripts/           reproduce report, train policy / critic, benchmark, safety analysis, plots
tests/             111 tests: report equations and tables, simulator, steps 2-13 (incl. gradient checks)
models/            es_nav_policy.npz (v1, 1,570 params), es_nav_policy_v2.npz (v2, 1,954 params),
                   safety_critic_v2.npz, odometry_default.npz / odometry_realistic.npz (step 3),
                   target_cnn.npz (step 4, 9,994 params)
results/           JSON metrics, training logs and figures
```

## Notes and assumptions

- Eq. (8)'s untrap vector is only partly legible in the report. It is implemented as reverse-then-random-spin, triggered by no forward progress over 5 s. Pure rotations at waypoints don't count as "stuck".
- `hold_steps` (keep an avoid turn for a few ticks) is not in the report; without it eq. (7) dithers in front of flat walls.
- In the tracking reproduction a simulated person carries the blob to n6. Its final distance is to the blob (stand-off ≈ y_a), so it isn't comparable with the report's d column.
- Results are from simulation with a seeded RNG; every number here is regenerated by the scripts above.

## Licence

MIT; see [`LICENSE`](LICENSE).
