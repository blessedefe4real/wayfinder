"""Step 5: the whole report mission, with every step's component plugged in.

Mission (the report's two phases, run back to back):
  1. ROUTE: from the origin visit n1..n5, arriving within y_d = 100 mm (eq. 3)
  2. TRACK: follow the person carrying the card from n5 to n6 and stop in front

`MissionController` is hardware-agnostic: it consumes `Observation`s and returns wheel
speeds. Each component is a switch, so the report's stack, the full Wayfinder stack
and every ablation are the same class with different settings:

  localisation  "odometry" (report) | "mcl"         (step 3: learned odometry + MCL)
  navigation    "subsumption" (report) | "learned"  (step 2: v2 policy, sonar memory)
  detector      "colour" (report) | "cnn"           (step 4)
  tracker       "thirds" (report, eq. 5) | "kalman" (step 4)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .behaviours import OdometryGoTo, Subsumption, euclidean
from .estimation import AXLE, MCL, OdometryEstimator, RawOdometry, expected_sonar
from .ml.cnn import CNNDetector, TargetCNN
from .ml.nav_env import ROOM, SONAR_CLIP, V_MAX
from .ml.odometry_learning import load_models
from .ml.policies import MLPPolicy
from .ml.sonar_memory import SonarMemory
from .robot import Pose, wrap_pi
from .sensors import SONAR_ANGLES_DEG
from .vision.colour_detector import ColourThresholdDetector
from .vision.tracking import KalmanController, ThirdsController
from .world import REPORT_NODES, World

DT = 0.1
Y_A = 500.0
NAV_HANDOVER = 400.0      # learned pilot hands over to the precise eq. 1-3 approach here (mm)
TRACK_CONE_DEG = 25.0     # learned pilot steers only while the target is this close to dead ahead
CONFIRM_FRAMES, LOSE_AFTER = 5, 50
SEARCH_TIMEOUT = 80       # ticks (8 s) to reach the search point before looking around
CLEAR_MM = 350.0
LOST_WINDOW = 30          # step 9: ticks of sonar-map agreement history (3 s)
LOST_BELOW = 0.5          # mean agreement below this -> lost
ABORT_AFTER = 300         # lost this long (30 s) -> stop and abort the mission safely
LOST_SPEED = 0.4          # forward speed scale while lost
FRONT_STOP_MM = 300.0     # pose-free check: a current front sonar reading below this blocks forward motion
SWEEP_AHEAD_MM = 150.0    # step 6: forward motion must leave this much free path ahead...
SWEEP_MARGIN_MM = 40.0    # ...in a strip this much wider than the body on each side
BODY_R = 260.0
SEEK_TICKS = 200           # step 13: at most 20 s going to where the person was last seen
PLAN_EVERY = 10            # step 13: replan once a second
PERSON_SKIP_MM = 500.0     # step 13: lidar hits this close to the tracked person are not mapped
PERSON_R_MM = 150.0        # the person's radius; SONAR_MOUNT_MM: sonar ring radius, for eq. (4)'s y_a
SONAR_MOUNT_MM = 200.0
ESCAPE_AFTER = 100         # step 12: forward blocked this long (10 s) -> back out, if the lidar
ESCAPE_TICKS = 25          #   shows the space behind is clear (the sonar ring can't see behind)
ESCAPE_SPEED = 150.0
STALE_TICKS = 100          # step 12: held back this long by an unchanging close echo...
STALE_RANGE_MM = 100.0     # ...whose range moved less than this -> it's not the (walking) person
STATIC_RADIUS = 350.0      # echoes ending this close to a remembered static point are explained
WATCHDOG_RANGE = 1500.0    # step 11: within this of a waypoint, the pilot must keep making progress...
WATCHDOG_TICKS = 300       # ...at least WATCHDOG_GAIN closer every 30 s, or the waypoint counts as blocked
WATCHDOG_GAIN = 100.0
BLOCKED_TICKS = 30        # held back this long on a final approach -> waypoint is blocked
DETOUR_TICKS = 30         # after the envelope intervenes, the policy keeps control this long          # closer than this to anything (except the person) -> avoidance has priority


@dataclass
class StackConfig:
    localisation: str = "mcl"
    navigation: str = "learned"
    detector: str = "cnn"
    tracker: str = "kalman"
    name: str = "Wayfinder"
    final_guard: bool = False        # step 6: safety envelope + final-approach give-up
    map_maintenance: bool = False    # step 6: evidence grid keeps the map up to date
    robust_mcl: bool = False         # step 6: motion-proportional noise + augmented MCL
    online_calibration: str | None = None   # step 7: None | "lab" | "raw" (model it starts from)
    adaptive_noise: bool = False     # step 7: shrink MCL's extra motion noise as calibration converges
    calib_map_gate: bool = False     # step 7: learn only from windows where sonar agrees with the map
    slam_model: str = "raw"          # step 8 (localisation="slam" or "dr_mapping"): "raw" | "lab"
    slam_rot_noise: float = 0.05     # step 11: SLAM particles' extra heading noise (fraction of turn)
    lidar_person: bool = False       # step 13: track the person in the lidar scan too
    planner: bool = False            # step 13: A* round obstacles to the lidar-tracked person
    lidar_safety: bool = False       # step 12: swept-path check on the live lidar scan + reversing out
    stale_echo: bool = False         # step 12: an unchanging close echo the robot waits behind is furniture
    progress_watchdog: bool = False  # step 11: give up a waypoint the pilot stops making progress towards
    slam_sensor: str = "sonar"       # step 11: what SLAM maps and localises with: "sonar" | "lidar"
    lost_aware: bool = False         # step 9: pose-free safety check + lost detector + safe abort
    colour_params: dict = field(default_factory=lambda: dict(hue_tol=0.02, s_min=0.4, v_min=0.3))


REPORT_STACK = StackConfig("odometry", "subsumption", "colour", "thirds", "Report stack")
WAYFINDER = StackConfig(name="Wayfinder (all steps)")              # v0.5, as published in step 5
WAYFINDER_GUARD = StackConfig(name="v0.6: safety guard only", final_guard=True)
WAYFINDER_MAP = StackConfig(name="v0.6: guard + map maintenance", final_guard=True, map_maintenance=True)
WAYFINDER_V6 = StackConfig(name="Wayfinder v0.6 (guard + map + robust MCL)", final_guard=True,
                           map_maintenance=True, robust_mcl=True)
# step 7 (design frozen after tuning runs 100-109): learn only while the sonar agrees
# with the map; adaptive noise was tried and dropped (it gives up step 6's robustness)
WAYFINDER_V7 = StackConfig(name="Wayfinder v0.7 (+ self-calibration)", final_guard=True, map_maintenance=True,
                           robust_mcl=True, online_calibration="lab", calib_map_gate=True)
WAYFINDER_V7_RAW = StackConfig(name="v0.7 from uncalibrated odometry", final_guard=True, map_maintenance=True,
                               robust_mcl=True, online_calibration="raw", calib_map_gate=True)
# step 8: no map given. SLAM builds it; "dr_mapping" is the ablation that maps with
# dead-reckoned poses only (no particle filter correction)
# (tuning runs 100-109: SLAM from raw odometry gets lost in the hard mission, with or
# without step-7 self-calibration; from the lab motion model it completes it)
WAYFINDER_V8 = StackConfig(localisation="slam", name="Wayfinder v0.8 (SLAM, no map)", final_guard=True,
                           slam_model="lab")
WAYFINDER_V8_RAW = StackConfig(localisation="slam", name="v0.8 from raw odometry (no map, no lab)",
                               final_guard=True, slam_model="raw")
DR_MAPPING = StackConfig(localisation="dr_mapping", name="No map: dead reckoning + mapping", final_guard=True,
                         slam_model="lab")
# step 9: the same stacks with lost-aware safety
from dataclasses import replace as _replace  # noqa: E402
WAYFINDER_V9 = _replace(WAYFINDER_V7_RAW, name="Wayfinder v0.9 (map, lost-aware)", lost_aware=True)
WAYFINDER_V9_SLAM = _replace(WAYFINDER_V8, name="Wayfinder v0.9 SLAM (no map, lost-aware)", lost_aware=True)
# step 11 (design frozen after tuning runs 100-105): step 8's SLAM, but mapping and
# localising with a 2-D lidar (step 10) instead of the sonar ring; obstacle avoidance
# still uses the sonar, as on the report's robot. Unseen wheels drift the heading
# faster than the particles' default spread (0.05) covers, so 0.1; and a progress
# watchdog gives up a waypoint the pilot has stopped approaching (the robot otherwise
# pushed against a bin for the rest of the mission, 0.5 m from where it thought n5 was)
WAYFINDER_V11 = _replace(WAYFINDER_V8, name="Wayfinder v1.1 (lidar SLAM, no map)", slam_sensor="lidar",
                         slam_rot_noise=0.1, progress_watchdog=True)
WAYFINDER_V11_RAW = _replace(WAYFINDER_V11, name="v1.1 lidar SLAM from raw odometry", slam_model="raw")
WAYFINDER_V8_WD = _replace(WAYFINDER_V8, name="v0.8 sonar SLAM + progress watchdog", progress_watchdog=True)
# step 12 (design frozen after tuning runs 100-105): the lidar also guards the robot.
# The swept-path check uses the live scan (exact, all round, independent of the pose
# estimate) and, blocked for 10 s, the robot backs out if the lidar shows the space
# behind clear; and a close echo that stays put while the robot waits behind it for
# 10 s is remembered as furniture (the person walks on whenever the robot is close).
WAYFINDER_V12 = _replace(WAYFINDER_V11, name="Wayfinder v1.2 (lidar SLAM + lidar safety)",
                         lidar_safety=True, stale_echo=True)
WAYFINDER_V13 = _replace(WAYFINDER_V12, name="Wayfinder v1.3 (+ lidar person tracking)", lidar_person=True)
# tried and not adopted (step 13): A* to the lidar-tracked person + pure pursuit, and
# seeking the person's last lidar position when lost. No gain on tuning runs 100-105.
WAYFINDER_V13_PLAN = _replace(WAYFINDER_V13, name="v1.3 + planner (not adopted)", planner=True)
ABLATIONS = [
    StackConfig("odometry", "learned", "cnn", "kalman", "Wayfinder without MCL"),
    StackConfig("mcl", "subsumption", "cnn", "kalman", "Wayfinder without learned navigation"),
    StackConfig("mcl", "learned", "colour", "kalman", "Wayfinder without CNN"),
]


class PolicyPilot:
    """Runs the step-2 v2 navigation policy outside NavEnv: builds the same
    observation (sonar, goal distance/bearing, previous action, sonar memory) from an
    estimated pose."""

    def __init__(self, policy: MLPPolicy):
        self.policy = policy
        self.memory = SonarMemory()
        self.prev = np.zeros(2)

    def reset(self):
        self.memory.reset()
        self.prev = np.zeros(2)

    def act(self, sonar, pose: Pose, goal) -> np.ndarray:
        self.memory.update(pose, sonar)
        d = float(np.hypot(goal[0] - pose.x, goal[1] - pose.y))
        b = float(wrap_pi(np.arctan2(goal[1] - pose.y, goal[0] - pose.x) - pose.th))
        s = np.minimum(sonar, SONAR_CLIP) / SONAR_CLIP * 2 - 1
        obs = np.concatenate([s, [min(d / ROOM, 1.0) * 2 - 1, np.sin(b), np.cos(b)], self.prev,
                              self.memory.features(pose)])
        a = np.clip(self.policy.forward(obs), -1, 1)
        self.prev = a
        return a * V_MAX


class MissionController:
    def __init__(self, cfg: StackConfig, world_map: World, nodes=REPORT_NODES[:5], seed=0,
                 odometry_models="models/odometry_realistic.npz", policy="models/es_nav_policy_v2.npz",
                 cnn="models/target_cnn.npz"):
        self.cfg, self.nodes, self.map = cfg, nodes, world_map
        rng = np.random.default_rng(seed + 1000)
        # localisation (step 3)
        self.calib = None
        if cfg.localisation in ("slam", "dr_mapping"):
            from .slam import GridSLAM
            _, learned, noise = load_models(odometry_models)
            model, key = (learned, "learned") if cfg.slam_model == "lab" else (RawOdometry(), "raw")
            base = np.maximum(1.5 * noise[key], [1.0, 1.0, 0.002])
            if cfg.online_calibration:          # step 7 learning, with SLAM as the teacher
                from .ml.online_calibration import OnlineCalibrator, SelfCalibratedOdometry
                self.calib_base, self.calib = model, OnlineCalibrator()
                model = SelfCalibratedOdometry(model, self.calib)
            if cfg.localisation == "slam" and cfg.slam_sensor == "lidar":
                from .lidar import LidarSLAM
                self.est = LidarSLAM(model, base, seed=seed, rot_noise=cfg.slam_rot_noise)
            elif cfg.localisation == "slam":
                self.est = GridSLAM(model, base, seed=seed)
            else:
                self.est = GridSLAM(model, base, n_particles=1, seed=seed, rot_noise=0.0, trans_noise=0.0)
                self.est.noise_std = np.zeros(3)
                self.est.weighting = False
        elif cfg.localisation == "mcl":
            _, learned, noise = load_models(odometry_models)
            extra = dict(rot_noise=0.05, trans_noise=0.02, augment=True) if cfg.robust_mcl else {}
            model, key = learned, "learned"
            if cfg.online_calibration:
                from .ml.online_calibration import OnlineCalibrator, SelfCalibratedOdometry
                self.calib_base = learned if cfg.online_calibration == "lab" else RawOdometry()
                key = "learned" if cfg.online_calibration == "lab" else "raw"
                self.calib = OnlineCalibrator()
                model = SelfCalibratedOdometry(self.calib_base, self.calib)
            self.est = MCL(model, world_map, np.maximum(1.5 * noise[key], [1.0, 1.0, 0.002]), seed=seed,
                           **extra)
        else:
            self.est = OdometryEstimator(RawOdometry())
        # navigation (step 2)
        self.goto = OdometryGoTo()
        if cfg.navigation == "learned":
            self.pilot = PolicyPilot(MLPPolicy.load(policy))
            self.arb = None
        else:
            self.pilot = None
            self.arb = Subsumption(v=self.goto.v, y_a=400.0, rng=rng)    # report settings
        # perception + tracking (step 4)
        det = (CNNDetector(TargetCNN.load(cnn)) if cfg.detector == "cnn"
               else ColourThresholdDetector(**cfg.colour_params))
        self.maintainer = None
        if cfg.map_maintenance:
            from .mapping import MapMaintainer
            self.maintainer = MapMaintainer(world_map)
        self.tracker = (KalmanController(det, confirm_frames=CONFIRM_FRAMES, lose_after=LOSE_AFTER) if cfg.tracker == "kalman"
                        else ThirdsController(det))

    def reset(self, start: Pose):
        self.est.reset(start)
        self.phase, self.k, self.cmd = "route", 0, np.zeros(2)
        self.tracker.reset(start)
        if self.pilot:
            self.pilot.reset()
        if self.arb:
            self.arb.reset()
        self.arrival_estimate = None
        self.last_bearing, self.search_goal = None, None
        self.held, self.blocked_nodes, self.envelope_stops, self.detour = 0, [], 0, 0
        self.wd_best, self.wd_ticks, self.watchdog_giveups = np.inf, 0, 0
        self.static_pts, self.stale_ticks, self.stale_range, self.stale_marks = [], 0, None, 0
        self.scan, self.blocked_streak, self.reversing, self.escapes = None, 0, 0, 0
        from .lidar_person import LidarPersonTracker
        self.ptrack = LidarPersonTracker()
        self.lidar_person_ticks = 0
        self.path, self.path_age, self.plans, self.planned_ticks = None, 0, 0, 0
        self.last_person, self.seek_ticks = None, 0
        from collections import deque
        self.agree_hist = deque(maxlen=LOST_WINDOW)
        self.lost, self.lost_ticks, self.max_lost, self.aborted, self.posefree_stops = False, 0, 0, False, 0

    @property
    def pose(self) -> Pose:
        return self.est.pose

    def step(self, obs) -> np.ndarray:
        self.scan = getattr(obs, "lidar", None) if self.cfg.lidar_safety else None
        injected = getattr(self.est, "injected", 0)
        if obs.encoders is not None:
            self.est.predict(*obs.encoders, DT)
            if self.calib is not None:
                self.calib.observe_motion(self.calib_base.increment(*obs.encoders, DT))
        if self.cfg.slam_sensor == "lidar" and getattr(obs, "lidar", None) is not None:
            self.est.correct(obs.lidar)
        else:
            self.est.correct(obs.sonar_mm)
        pose = self.est.pose
        if self.cfg.localisation in ("slam", "dr_mapping"):   # step 8: the map is the robot's own
            self.est.map_occupied = self.phase == "route"
            if self.cfg.lidar_person and self.phase == "track" and self.ptrack.valid:
                # step 13: keep mapping furniture while following; only the person is left out
                px, py = self.ptrack.position()
                self.est.map_occupied, self.est.skip_circle = True, (px, py, PERSON_SKIP_MM)
            elif hasattr(self.est, "skip_circle"):
                self.est.skip_circle = None
            self.map = self.est.map
        if self.calib is not None:            # step 7: learn the wheel errors from MCL
            usable = self._confident() and self.est.injected == injected
            if usable and self.cfg.calib_map_gate:
                usable = self._map_agrees(pose, obs.sonar_mm)
            self.calib.observe_pose(pose, usable)
            if self.cfg.adaptive_noise:
                frac = self.calib.rotation_error_fraction()
                if frac is not None:
                    self.est.rot_noise = float(np.clip(2.0 * frac, 0.01, 0.05))
        if self.maintainer is not None and self._confident():
            if self.maintainer.update(pose, obs.sonar_mm, True, allow_add=self.phase == "route"):
                self.map = self.maintainer.world
                if isinstance(self.est, MCL):
                    self.est.world = self.map
        if self.cfg.lost_aware:
            self._update_lost(pose, obs.sonar_mm)
            if self.aborted:
                self.cmd = np.zeros(2)
                return self.cmd
        cmd = self._route(obs, pose) if self.phase == "route" else self._track(obs, pose)
        if self.cfg.final_guard and self.pilot is not None:
            cmd = self._envelope(cmd, pose)
        if self.cfg.lost_aware:
            cmd = self._posefree_guard(cmd, obs.sonar_mm)
        self.cmd = cmd
        return self.cmd

    # ------------------------------------------------------------------ step 9
    def _update_lost(self, pose, sonar_mm):
        """Lost detector without ground truth: over the last 3 s, did the sonar read
        what the map predicts at the estimated pose? (The person is a few beams at
        most; being lost makes almost every beam disagree.)"""
        exp = expected_sonar(self.map, [[pose.x, pose.y, pose.th]])[0]
        # only beams where the map predicts an echo can testify; a reading SHORTER than
        # the map is neutral (the person, or something not yet mapped), a reading
        # LONGER - seeing straight through a mapped wall - is the sign of being lost
        tol = np.maximum(250.0, 0.2 * exp)
        mapped = exp < 3000
        through = sonar_mm > exp + tol
        agree = np.abs(sonar_mm - exp) <= tol
        votes = mapped & (through | agree)
        if votes.sum() >= 3:
            self.agree_hist.append(agree[votes].mean())
        self.lost = len(self.agree_hist) == LOST_WINDOW and np.mean(self.agree_hist) < LOST_BELOW
        self.lost_ticks = self.lost_ticks + 1 if self.lost else 0
        self.max_lost = max(self.max_lost, self.lost_ticks)
        if self.lost_ticks >= ABORT_AFTER:
            self.aborted = True

    def _posefree_guard(self, cmd, sonar_mm):
        """Safety that does not depend on localisation: the CURRENT front sonars (no
        pose involved) veto forward motion; while lost, forward speed is reduced."""
        cmd = np.asarray(cmd, float)
        v = 0.5 * (cmd[0] + cmd[1])
        if v <= 0:
            return cmd
        if sonar_mm[2:6].min() < FRONT_STOP_MM:
            self.posefree_stops += 1
            return cmd - v
        if self.lost:
            return cmd - v * (1 - LOST_SPEED)
        return cmd

    def _follow_lidar(self, obs, pose):
        """Step 13: follow the person's lidar track. Their distance is measured, so
        eq. (4) stops for the person only, and the robot need not keep facing them
        (the lidar sees all round), so the pilot can go round obstacles freely."""
        px, py = self.ptrack.position()
        d = np.hypot(px - pose.x, py - pose.y)
        phi = np.arctan2(py - pose.y, px - pose.x)
        rel = float(wrap_pi(phi - pose.th))
        self.last_bearing, self.search_goal = phi, None
        self.pilot.memory.update(pose, obs.sonar_mm)
        if d - PERSON_R_MM - SONAR_MOUNT_MM < Y_A:          # eq. (4): close enough, face them and stop
            w = float(np.clip(2.0 * rel, -200.0 / AXLE, 200.0 / AXLE)) if abs(rel) > np.deg2rad(3) else 0.0
            return np.array([-w * AXLE / 2, w * AXLE / 2])
        carrot = (pose.x + 1500 * np.cos(phi), pose.y + 1500 * np.sin(phi))
        if self.cfg.planner:                # step 13: plan round what the map shows, then pursue the path
            target = self._planned_target(pose, (px, py))
            if target is not None:
                self.planned_ticks += 1
                return self._pursue(pose, target)
        return self.pilot.act(obs.sonar_mm, pose, carrot) * (100.0 / V_MAX) * 1.5

    def _planned_target(self, pose, goal):
        """A point 0.7 m along an A* path to the person (replanned each second), or None."""
        from .planning import lookahead, plan_path
        self.path_age += 1
        if self.path is None or self.path_age >= PLAN_EVERY:
            self.path = plan_path(self.map, (pose.x, pose.y), goal, radius_mm=BODY_R + 40.0)
            self.path_age, self.plans = 0, self.plans + 1
        return None if self.path is None else lookahead(self.path, (pose.x, pose.y))

    @staticmethod
    def _pursue(pose, target, v_max=150.0):
        """Pure pursuit: turn towards the target, drive once roughly facing it."""
        rel = float(wrap_pi(np.arctan2(target[1] - pose.y, target[0] - pose.x) - pose.th))
        w = float(np.clip(2.0 * rel, -200.0 / AXLE, 200.0 / AXLE))
        v = v_max * np.cos(rel) ** 2 if abs(rel) < np.deg2rad(45) else 0.0
        return np.array([v - w * AXLE / 2, v + w * AXLE / 2])

    def _echo_point(self, pose, angle_deg, r):
        a = pose.th + np.deg2rad(angle_deg)
        return pose.x + r * np.cos(a), pose.y + r * np.sin(a)

    def _near_static(self, pose, angle_deg, r):
        x, y = self._echo_point(pose, angle_deg, r)
        return any(np.hypot(x - sx, y - sy) < STATIC_RADIUS for sx, sy in self.static_pts)

    def _stale_check(self, near, pose, sonar_mm, cand):
        """Step 12: the person walks on whenever the robot is within 2.5 m, so a close
        echo that stays put while the robot waits behind it for 10 s is furniture the
        map doesn't have. Remember it (so the pilot drives round) and stop waiting."""
        if not near:
            self.stale_ticks, self.stale_range = 0, None
            return near
        idx = np.nonzero(cand & (sonar_mm < Y_A))[0]
        r = float(sonar_mm[idx].min())
        if self.stale_range is None or abs(r - self.stale_range) > STALE_RANGE_MM:
            self.stale_ticks, self.stale_range = 0, r
            return near
        self.stale_ticks += 1
        if self.stale_ticks < STALE_TICKS:
            return near
        for i in idx:
            self.static_pts.append(self._echo_point(pose, SONAR_ANGLES_DEG[i], sonar_mm[i]))
        self.stale_ticks, self.stale_range = 0, None
        self.stale_marks += 1
        self.detour = DETOUR_TICKS
        return False

    def _envelope(self, cmd, pose):
        """Step 6 safety envelope under every behaviour: no forward motion into the
        swept path ahead (sonar memory, so the blind gaps are covered). Turning on the
        spot is always allowed: the P3-DX's round body sweeps no new space when it
        spins."""
        if self.reversing > 0:                  # step 12: backing out of a dead end
            self.reversing -= 1
            if self._rear_clear(pose):
                return np.array([-ESCAPE_SPEED, -ESCAPE_SPEED])
            self.reversing = 0
        v = 0.5 * (cmd[0] + cmd[1])
        if v <= 0:
            return cmd
        blocked, side = self._path_blocked(pose, side=True)
        if not blocked:
            self.blocked_streak = 0
        else:
            self.blocked_streak += 1
            if self.scan is not None and self.blocked_streak >= ESCAPE_AFTER and self._rear_clear(pose):
                self.blocked_streak, self.reversing = 0, ESCAPE_TICKS - 1
                self.escapes += 1
                return np.array([-ESCAPE_SPEED, -ESCAPE_SPEED])
        if blocked:
            self.envelope_stops += 1
            self.detour = DETOUR_TICKS          # let the policy finish getting round it
            # spin on the spot away from the side the obstacle is on
            turn = -side if side else 1.0
            return np.array([-turn * 100.0, turn * 100.0])
        return cmd

    # ------------------------------------------------------------------ phase 1
    def _confident(self) -> bool:
        """Only update the map while localisation is sharp (particle spread < 100 mm)."""
        if not hasattr(self.est, "P") or len(self.est.P) < 2:
            return False
        w = self.est.w
        sx = np.sqrt(np.average((self.est.P[:, 0] - np.average(self.est.P[:, 0], weights=w)) ** 2, weights=w))
        sy = np.sqrt(np.average((self.est.P[:, 1] - np.average(self.est.P[:, 1], weights=w)) ** 2, weights=w))
        return max(sx, sy) < 100.0

    def _map_agrees(self, pose, sonar_mm, min_frac=0.8) -> bool:
        """Step 7: is the map a trustworthy teacher right now? True if most informative
        sonar beams read what the map predicts at this pose (moved furniture, the
        person or a stale map region make MCL's pose - the calibrator's training
        signal - unreliable)."""
        exp = expected_sonar(self.map, [[pose.x, pose.y, pose.th]])[0]
        informative = (sonar_mm < 3000) | (exp < 3000)
        if informative.sum() < 4:
            return False
        ok = np.abs(sonar_mm - exp) < np.maximum(150.0, 0.1 * exp)
        return ok[informative].mean() >= min_frac

    def _guarded(self, task, pose):
        """Final approach (eqs. 1-3) with a safety guard: never drive forward into
        something (sonar memory sees all round, including the blind gaps). If held back
        for BLOCKED_TICKS the waypoint is blocked: stop here, as close as is safe."""
        forward = task[0] + task[1] > 0
        if forward and self._path_blocked(pose):
            self.held += 1
            return np.zeros(2), self.held >= BLOCKED_TICKS
        return task, False

    def _path_blocked(self, pose, side=False):
        """Swept-path check: would driving straight ahead for SWEEP_AHEAD_MM bring the
        round body within SWEEP_MARGIN_MM of any echo remembered in the last 2 s?
        Obstacles beside or behind the robot do not count. With side=True also return
        which side the blocking echoes are on (+1 left, -1 right)."""
        xr, yr = self._obstacles_robot_frame(pose)
        if len(xr) == 0:
            return (False, 0.0) if side else False
        ahead = (xr > 0) & (xr < BODY_R + SWEEP_AHEAD_MM) & (np.abs(yr) < BODY_R + SWEEP_MARGIN_MM)
        if side:
            return bool(ahead.any()), (float(np.sign(yr[ahead].mean())) if ahead.any() else 0.0)
        return bool(ahead.any())

    def _obstacles_robot_frame(self, pose):
        """Obstacle points in the robot's frame: the live lidar scan when fitted (step 12:
        exact, all round, independent of the pose estimate), else the sonar memory."""
        if self.scan is not None:
            from .lidar import Lidar2D
            ang = Lidar2D().angles
            hit = self.scan < 3000
            return self.scan[hit] * np.cos(ang[hit]), self.scan[hit] * np.sin(ang[hit])
        P = self.pilot.memory.points()
        if len(P) == 0:
            return np.zeros(0), np.zeros(0)
        dx, dy = P[:, 0] - pose.x, P[:, 1] - pose.y
        c, s_ = np.cos(pose.th), np.sin(pose.th)
        return c * dx + s_ * dy, -s_ * dx + c * dy

    def _rear_clear(self, pose):
        xr, yr = self._obstacles_robot_frame(pose)
        behind = (xr < 0) & (xr > -(BODY_R + SWEEP_AHEAD_MM)) & (np.abs(yr) < BODY_R + SWEEP_MARGIN_MM)
        return not behind.any()

    def _route(self, obs, pose):
        node = self.nodes[self.k]
        task, reached, d = self.goto(pose, node)
        if not reached and self.pilot and self.cfg.final_guard and d <= NAV_HANDOVER:
            self.pilot.memory.update(pose, obs.sonar_mm)
            task, blocked = self._guarded(task, pose)
            if blocked:
                self.blocked_nodes.append(self.k)
                reached = True
            elif not np.allclose(task, 0):
                self.held = 0
                return task
            else:
                return task
        if not reached and self.cfg.progress_watchdog and self.pilot and d <= WATCHDOG_RANGE:
            if d < self.wd_best - WATCHDOG_GAIN:
                self.wd_best, self.wd_ticks = d, 0
            else:
                self.wd_ticks += 1
            if self.wd_ticks >= WATCHDOG_TICKS:      # stalled: as close as it is going to get
                self.blocked_nodes.append(self.k)
                self.watchdog_giveups += 1
                reached = True
        if reached:
            self.held = 0
            self.wd_best, self.wd_ticks = np.inf, 0
            if self.k == len(self.nodes) - 1:
                self.phase = "track"
                self.arrival_estimate = (pose.x, pose.y)
                self.tracker.reset(pose)
                return np.zeros(2)
            self.k += 1
            return self._route(obs, pose)
        if self.pilot and d > NAV_HANDOVER:
            return self.pilot.act(obs.sonar_mm, pose, node)
        if self.pilot:
            self.pilot.memory.update(pose, obs.sonar_mm)
            return task
        return self.arb(obs.sonar_mm, pose, task, self.cmd)

    def _free_point_along(self, pose, bearing, dist, margin=500.0):
        """The furthest point up to `dist` along `bearing` that the map says is free
        (at least `margin` from anything), so a search never aims inside furniture."""
        for d in np.arange(dist, 0, -100.0):
            x, y = pose.x + d * np.cos(bearing), pose.y + d * np.sin(bearing)
            if self.map.clearance(x, y) > margin:
                return (x, y)
        return None

    # ------------------------------------------------------------------ phase 2
    def _track(self, obs, pose):
        cmd = self.tracker.act(obs.image, obs.sonar_mm, pose)
        if self.cfg.lidar_person and getattr(obs, "lidar", None) is not None:
            kf = self.tracker.kf.x
            self.ptrack.update(obs.lidar, pose, None if kf is None else float(kf[0]),
                               kf is not None and self.tracker.misses < 5,
                               is_static=lambda q: self.map.clearance(q[0], q[1]) < 120)
            if self.ptrack.valid and self.pilot:
                self.lidar_person_ticks += 1
                self.last_person, self.seek_ticks = self.ptrack.position(), 0
                return self._follow_lidar(obs, pose)
            if self.cfg.planner and self.last_person is not None and self.pilot:
                # step 13: lost them (hidden behind something): go to where the lidar last
                # saw them, round obstacles, instead of spinning on the spot
                lx, ly = self.last_person
                self.seek_ticks += 1
                if np.hypot(lx - pose.x, ly - pose.y) > 800 and self.seek_ticks < SEEK_TICKS:
                    target = self._planned_target(pose, (lx, ly))
                    if target is not None:
                        return self._pursue(pose, target)
                self.last_person = None
        learned_kalman = self.pilot and isinstance(self.tracker, KalmanController)
        if learned_kalman and self.tracker.kf.x is None:
            # track lost: first go to where the person was last heading (1.5 m out along
            # the last bearing, around obstacles), then search on the spot
            if self.last_bearing is not None:
                self.search_goal = self._free_point_along(pose, self.last_bearing, 1500)
                self.search_ticks = 0
                self.last_bearing = None
            if self.search_goal is not None:
                self.search_ticks += 1
                far = np.hypot(self.search_goal[0] - pose.x, self.search_goal[1] - pose.y) > 300
                if far and self.search_ticks < SEARCH_TIMEOUT:
                    return self.pilot.act(obs.sonar_mm, pose, self.search_goal) * (100.0 / V_MAX) * 1.5
                self.search_goal = None
            self.pilot.memory.update(pose, obs.sonar_mm)
            return cmd
        if not (learned_kalman and self.tracker.kf.x is not None):
            return cmd
        self.last_bearing, self.search_goal = self.tracker.kf.x[0], None
        # learned navigation: chase a "carrot" 1.5 m out along the tracked bearing, so
        # the v2 policy steers around obstacles. Stop (eq. 4) only for the PERSON: an
        # echo within y_a towards the target that the map does not explain. Echoes the
        # map predicts are furniture, and the policy drives round them.
        phi = self.tracker.kf.x[0]
        rel = float(wrap_pi(phi - pose.th))
        beams = np.abs(np.rad2deg(rel) - SONAR_ANGLES_DEG) <= 15
        unexplained = obs.sonar_mm < expected_sonar(self.map, [[pose.x, pose.y, pose.th]])[0] - 150
        if self.maintainer is not None:     # step 6: also ask the evidence grid
            for i in np.nonzero(unexplained & beams)[0]:
                if self.maintainer.explains(pose, SONAR_ANGLES_DEG[i], obs.sonar_mm[i]):
                    unexplained[i] = False
        if self.cfg.stale_echo and self.static_pts:    # step 12: remembered furniture explains its echo
            for i in np.nonzero(unexplained & beams)[0]:
                if self._near_static(pose, SONAR_ANGLES_DEG[i], obs.sonar_mm[i]):
                    unexplained[i] = False
        near = beams.any() and (obs.sonar_mm[beams & unexplained] < Y_A).any()
        if self.cfg.stale_echo:
            near = self._stale_check(near, pose, obs.sonar_mm, beams & unexplained)
        # safety first: with anything within CLEAR_MM of the body (sonar memory sees all
        # round), the policy drives until clear, even if the person drops out of view
        # for a moment (the Kalman filter predicts where they went)
        crowded = self.pilot.memory.sectors(pose).min() < CLEAR_MM
        if self.detour > 0:                 # step 6: committed to getting round an obstacle
            self.detour -= 1
            crowded = True
        # otherwise keep the person in view: the camera sees +/-30 deg, so the policy
        # steers only while they stay within the cone, else turn back to face them
        if near or (abs(rel) > np.deg2rad(TRACK_CONE_DEG) and not crowded):
            self.pilot.memory.update(pose, obs.sonar_mm)
            return cmd                        # Kalman controller: face the target / stop
        carrot = (pose.x + 1500 * np.cos(phi), pose.y + 1500 * np.sin(phi))
        return self.pilot.act(obs.sonar_mm, pose, carrot) * (100.0 / V_MAX) * 1.5


# ------------------------------------------------------------------- scenario
# the person starts 1.5 m in front of the robot's arrival at n5 (in view, as in the
# report's tracking phase), turns a corner beside the second obstacle and ends at n6
PERSON_ROUTE = [np.array([-3415.0, -3740.0]), np.array([-3300.0, -2900.0]), np.array([-2950.0, -1300.0]),
                REPORT_NODES[5]]
MISSION_OBSTACLES = np.array([[1000.0, -3740.0, 350.0],     # blocks the n4 -> n5 leg
                              [-2420.0, -2388.0, 300.0]])    # beside the person's path
#: red/pink look-alike bins for the mission, all >= 0.5 m from the person's path and
#: clear of the robot's route (checked in the tests)
MISSION_LOOKALIKES = np.array([[-2300.0, -3000.0, 220.0], [-2000.0, -1500.0, 220.0], [-3900.0, -700.0, 220.0]])


def report_map_circles():
    from .world import report_map
    return report_map().circles


@dataclass
class MissionResult:
    route_done: bool
    route_time: float
    true_error_at_n5: float | None
    success: bool                      # both phases done: stopped in front of the person at n6
    collided: bool
    time: float
    path: np.ndarray
    person_path: np.ndarray
    phase_at_end: str
    aborted: bool = False              # step 9: stopped safely because it was lost
    map_quality: dict | None = None    # step 13: SLAM stacks: the robot's own map vs the real room at the end


def mission_world(distractors=True, obstacles=True) -> World:
    from .world import report_map
    w = report_map()
    extra = ([MISSION_OBSTACLES] if obstacles else []) + ([MISSION_LOOKALIKES] if distractors else [])
    return World(w.segments, np.vstack([w.circles, *extra]))


#: step-5 stress test: conditions none of the learned parts were trained or tuned on
PERTURBATIONS = {
    "None (hard mission as tested)": {},
    "Camera: 66 deg lens, mounted 4 deg off": {"camera_fov_deg": 66.0, "camera_yaw_deg": 4.0},
    "Sonar: 3x noise, 5% dropouts": {"sonar_noise": 0.03, "sonar_dropout": 0.05},
    "Wheels: new scale errors, 1.75x scrub": {"enc_scale": (0.997, 1.003), "scrub": 0.035},
    "Light: 1.6x harsher than training": {"lighting_strength": 1.6},
    "Map out of date: furniture moved 0.5 m": {"moved_furniture": True},
}
PERTURBATIONS["All of the above"] = {k: v for d in list(PERTURBATIONS.values()) for k, v in d.items()}

#: step 6 scenarios. The step-5 "furniture moved" could put furniture on the person's
#: path or on top of a waypoint (see the README audit), which no robot can handle, so
#: step 6 tests the two situations separately.
BLOCKING_BIN = np.array([REPORT_NODES[4][0], REPORT_NODES[4][1] + 340.0, 220.0])   # 12 cm from n5
STRESS_V6 = {
    "None (hard mission)": {},
    "Furniture moved 0.5 m (passable)": {"moved_furniture": "feasible"},
    "Blocked waypoint (bin 12 cm from n5)": {"blocked_waypoint": True},
    "All step-5 stresses, furniture passable": {**{k: v for k, v in PERTURBATIONS["All of the above"].items()
                                                  if k != "moved_furniture"}, "moved_furniture": "feasible"},
}


def _seg_clearance(c, pts):
    best = np.inf
    for a, b in zip(pts[:-1], pts[1:]):
        ab = b - a
        t = np.clip(np.dot(c - a, ab) / np.dot(ab, ab), 0, 1)
        best = min(best, np.linalg.norm(a + t * ab - c))
    return best


def move_furniture_feasibly(world_map: World, rng, dist=500.0, tries=100):
    """Move every movable item by `dist` in a random direction, rejecting moves that
    would leave no way past: >= 450 mm from the person's path, >= 300 mm from walls
    and other furniture, >= 600 mm from every waypoint. Items with no valid move stay."""
    C = world_map.circles.copy()
    for i in range(len(report_map_circles()), len(C)):
        for _ in range(tries):
            a = rng.uniform(0, 2 * np.pi)
            c = C[i].copy()
            c[:2] += dist * np.array([np.cos(a), np.sin(a)])
            others = np.delete(C, i, axis=0)
            ok = (_seg_clearance(c[:2], PERSON_ROUTE) - c[2] >= 450
                  and World(world_map.segments).clearance(*c[:2]) - c[2] >= 300
                  and (np.hypot(*(others[:, :2] - c[:2]).T) - others[:, 2] - c[2]).min() >= 300
                  and (np.hypot(*(REPORT_NODES - c[:2]).T) - c[2]).min() >= 600)
            if ok:
                C[i] = c
                break
    return C


def run_mission(cfg: StackConfig, seed: int, floor="realistic", lighting_strength=1.0, distractors=True,
                obstacles=True, perturb=None, max_time=500.0, person_speed=60.0) -> MissionResult:
    """`perturb`: a dict from PERTURBATIONS (unseen conditions for the stress test)."""
    from .interface import SimRobot
    from .robot import P3DXParams, realistic_floor
    from .sensors import SonarRing
    from .vision.render import CARD_HSV, Lighting, hsv, make_scene
    DISTRACTORS = MISSION_LOOKALIKES
    perturb = perturb or {}
    rng = np.random.default_rng(seed)
    world_map = mission_world(distractors, obstacles)      # what the robot's map says
    world = world_map
    if perturb.get("moved_furniture") == "feasible":       # step 6: moved, but passable
        world = World(world_map.segments, move_furniture_feasibly(world_map, rng))
    elif perturb.get("moved_furniture"):                    # step 5 version (see README audit)
        C = world_map.circles.copy()
        movable = np.arange(len(report_map_circles()), len(C))
        for i in movable:
            a = rng.uniform(0, 2 * np.pi)
            C[i, :2] += 500 * np.array([np.cos(a), np.sin(a)])
        world = World(world_map.segments, C)
    if perturb.get("blocked_waypoint"):                     # a bin left 12 cm from n5
        C = world.circles.copy()
        C[len(report_map_circles()) + len(MISSION_OBSTACLES)] = BLOCKING_BIN
        world = World(world.segments, C)
    scene = make_scene(world, rng)
    if distractors:
        k = len(DISTRACTORS)
        scene.furniture_rgb[-k:] = [hsv(CARD_HSV[0] + rng.uniform(-0.02, 0.02), rng.uniform(0.7, 0.9),
                                        rng.uniform(0.7, 0.9)) for _ in range(k)]
        scene.furniture_h[-k:] = rng.uniform(800, 1100, k)
    params = realistic_floor() if floor == "realistic" else P3DXParams()
    if "enc_scale" in perturb:
        params.enc_scale_left, params.enc_scale_right = perturb["enc_scale"]
    if "scrub" in perturb:
        params.scrub_coeff = perturb["scrub"]
    light = Lighting.random(rng, perturb.get("lighting_strength", lighting_strength))
    sonar = SonarRing(noise_std_frac=perturb.get("sonar_noise", 0.01), dropout_p=perturb.get("sonar_dropout", 0.0))
    sim = SimRobot(world, scene, params, light, seed=seed, sonar=sonar,
                   camera_fov_deg=perturb.get("camera_fov_deg", 60.0),
                   camera_yaw_deg=perturb.get("camera_yaw_deg", 0.0))
    if cfg.slam_sensor == "lidar":
        from .lidar import Lidar2D
        sim.lidar = Lidar2D()
    sim.reset(0.0, 0.0, 0.0)
    # odometry models are calibrated on the floor the robot actually drives on
    ctrl = MissionController(cfg, world_map, seed=seed, odometry_models=f"models/odometry_{floor}.npz")
    ctrl.reset(Pose(0.0, 0.0, 0.0))
    path, ppath = [], []
    route_time, err_n5, still, success, collided = None, None, 0, False, False
    leg, person = 1, None
    while sim.t < max_time:
        if ctrl.phase == "track" and person is None:      # the person appears at n5
            route_time = sim.t
            p = sim.pose
            err_n5 = euclidean(p.x, p.y, *REPORT_NODES[4])
            person = PERSON_ROUTE[0].copy()
        if person is not None:
            gap = np.hypot(*(person - (sim.pose.x, sim.pose.y)))
            if leg < len(PERSON_ROUTE) and gap < 2500:
                d = PERSON_ROUTE[leg] - person
                n = np.linalg.norm(d)
                person = person + (d / n * min(person_speed * DT, n) if n > 1e-9 else 0)
                if np.linalg.norm(PERSON_ROUTE[leg] - person) < 1e-6:
                    leg += 1
            sim.person = person
        obs = sim.observe()
        cmd = ctrl.step(obs)
        sim.command(*cmd)
        path.append((sim.pose.x, sim.pose.y))
        ppath.append(tuple(person) if person is not None else (np.nan, np.nan))
        if sim.collided():
            collided = True
            break
        if getattr(ctrl, "aborted", False):          # step 9: gave up safely (lost)
            break
        if person is not None and leg >= len(PERSON_ROUTE):
            gap = np.hypot(*(person - (sim.pose.x, sim.pose.y)))
            stopped = abs(cmd[0] + cmd[1]) < 1e-6
            still = still + 1 if (stopped and gap < 1100) else 0
            if still >= 10:
                success = True
                break
    mq = None
    if cfg.localisation == "slam":
        from .slam import map_quality, true_occupancy
        g = ctrl.est.map
        L = ctrl.est.L[ctrl.est.best]
        mq = map_quality(g.occupied, true_occupancy(sim.world, g), np.abs(L) > 0.3)
    return MissionResult(route_time is not None, route_time or float("nan"), err_n5, success, collided,
                         round(sim.t, 1), np.array(path), np.array(ppath), ctrl.phase,
                         aborted=getattr(ctrl, "aborted", False), map_quality=mq)
