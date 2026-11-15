"""Re-runs the report's experimental methodology in simulation.

Phase 1 (odometry): start at the origin and visit nodes n1..n5 using the odometry
model, with the avoid layer active. Phase 2 (tracking): from n5, follow a coloured blob
carried to n6 using eqs. (4)-(5).

Unlike MobileSim logs, the simulator also knows the true pose, so every run reports
how far the odometry estimate has drifted from reality.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .behaviours import OdometryGoTo, Subsumption, euclidean, tracking_vector
from .robot import P3DX
from .sensors import BlobCamera, SonarRing
from .world import REPORT_NODES, World, report_map

DT = 0.1  # ARIA's 100 ms robot cycle


@dataclass
class RunResult:
    time: float
    distance: float           # eq. (2) at the end of the run, from odometry
    final_odom: tuple
    final_true: tuple
    drift: float              # |odometry - ground truth| (mm)
    collided: bool
    path: np.ndarray          # (T, 2) true positions


def run_odometry_phase(seed: int, world: World | None = None, max_time: float = 400.0) -> RunResult:
    rng = np.random.default_rng(seed)
    world = world or report_map()
    robot = P3DX(rng=rng)
    robot.reset(0.0, 0.0, 0.0)
    sonar = SonarRing()
    goto = OdometryGoTo()
    arb = Subsumption(v=goto.v, y_a=400.0, rng=rng)
    nodes = REPORT_NODES[:5]
    k, t, cmd, d = 0, 0.0, np.zeros(2), np.inf
    path, collided = [], False
    while t < max_time:
        task, reached, d = goto(robot.odom, nodes[k])
        if reached:
            if k == len(nodes) - 1:
                break
            k += 1
            continue
        s = sonar.read(robot.pose, world, rng)
        cmd = arb(s, robot.odom, task, cmd)
        robot.step(*cmd, DT)
        t += DT
        path.append((robot.pose.x, robot.pose.y))
        if world.collides(robot.pose.x, robot.pose.y, robot.params.radius):
            collided = True
            break
    o, p = robot.odom, robot.pose
    return RunResult(round(t, 1), d, (o.x, o.y), (p.x, p.y), euclidean(o.x, o.y, p.x, p.y),
                     collided, np.array(path))


def run_tracking_phase(seed: int, world: World | None = None, max_time: float = 400.0,
                       target_speed: float = 50.0, lead: float = 1200.0) -> RunResult:
    """A person carries the blob from just ahead of n5 to n6, waiting whenever the robot
    falls more than 2.5 m behind. The run ends once the robot has stopped in front of
    the blob at n6 (approach vector = 0) for one second."""
    rng = np.random.default_rng(seed)
    world = world or report_map()
    robot = P3DX(rng=rng)
    n5, n6 = REPORT_NODES[4], REPORT_NODES[5]
    heading = np.arctan2(*(n6 - n5)[::-1])
    robot.reset(n5[0], n5[1], heading + rng.normal(0, np.deg2rad(5)))
    sonar, cam = SonarRing(), BlobCamera()
    v, y_a, r_target = 100.0, 500.0, 150.0
    target = n5 + lead * (n6 - n5) / np.linalg.norm(n6 - n5)
    t, stopped, path = 0.0, 0, []
    collided = False
    while t < max_time:
        to_goal = n6 - target
        dist_goal = np.linalg.norm(to_goal)
        gap = np.hypot(*(target - (robot.pose.x, robot.pose.y)))
        if dist_goal > 1e-6 and gap < 2500:
            target = target + to_goal / dist_goal * min(target_speed * DT, dist_goal)
        blob = (*target, r_target)
        s = sonar.read(robot.pose, world, rng, extra_circles=[blob])
        det = cam.detect(robot.pose, blob, world, rng)
        cmd = tracking_vector(det[0] if det else None, cam.width, s, v, y_a)
        robot.step(*cmd, DT)
        t += DT
        path.append((robot.pose.x, robot.pose.y))
        if world.collides(robot.pose.x, robot.pose.y, robot.params.radius, [blob]):
            collided = True
            break
        stopped = stopped + 1 if (np.allclose(cmd, 0) and dist_goal < 1e-6) else 0
        if stopped >= 10:
            break
    o, p = robot.odom, robot.pose
    return RunResult(round(t, 1), euclidean(o.x, o.y, *target), (o.x, o.y), (p.x, p.y),
                     euclidean(o.x, o.y, p.x, p.y), collided, np.array(path))


# ------------------------------------------------------------------ step 3
@dataclass
class EstimatedRun:
    time: float
    reached: bool
    true_arrival_error: float     # |true position - n5| when the robot believes it arrived
    est_error: np.ndarray         # (T,) |estimate - truth| every tick
    path: np.ndarray              # (T, 2) true positions
    est_path: np.ndarray          # (T, 2) estimated positions
    collided: bool
    log: dict                     # encoders, sonar and truth, for offline replay


def run_route_with_estimator(seed: int, estimator, params=None, world: World | None = None,
                             max_time: float = 400.0, nodes=None) -> EstimatedRun:
    """The report's odometry phase (origin -> n1..n5), but the go-to-node behaviour and
    the untrap check use `estimator.pose` instead of raw odometry. Sonar is read at the
    top of each tick, used by the avoid layer and offered to the estimator."""
    from .robot import P3DXParams
    rng = np.random.default_rng(seed)
    world = world or report_map()
    robot = P3DX(params=params or P3DXParams(), rng=rng)
    robot.reset(0.0, 0.0, 0.0)
    estimator.reset(robot.pose)
    sonar = SonarRing()
    goto = OdometryGoTo()
    arb = Subsumption(v=goto.v, y_a=400.0, rng=rng)
    nodes = REPORT_NODES[:5] if nodes is None else np.asarray(nodes, float)
    k, t, cmd = 0, 0.0, np.zeros(2)
    path, est_path, err, collided, reached = [], [], [], False, False
    log = {"enc": [], "sonar": [], "true": []}
    while t < max_time:
        s = sonar.read(robot.pose, world, rng)
        estimator.correct(s)
        est = estimator.pose
        task, at_node, _ = goto(est, nodes[k])
        if at_node:
            if k == len(nodes) - 1:
                reached = True
                break
            k += 1
            continue
        cmd = arb(s, est, task, cmd)
        robot.step(*cmd, DT)
        estimator.predict(*robot.last_encoder, DT)
        t += DT
        p, e = robot.pose, estimator.pose
        log["enc"].append(robot.last_encoder); log["sonar"].append(s); log["true"].append((p.x, p.y, p.th))
        path.append((p.x, p.y)); est_path.append((e.x, e.y))
        err.append(euclidean(p.x, p.y, e.x, e.y))
        if world.collides(p.x, p.y, robot.params.radius):
            collided = True
            break
    p = robot.pose
    return EstimatedRun(round(t, 1), reached, euclidean(p.x, p.y, *nodes[-1]), np.array(err),
                        np.array(path), np.array(est_path), collided,
                        {k: np.array(v) for k, v in log.items()})


def replay(log: dict, estimator, start=(0.0, 0.0, 0.0)) -> np.ndarray:
    """Run an estimator offline on a logged drive; returns |estimate - truth| per tick.
    Every estimator sees exactly the same encoder and sonar data."""
    from .robot import Pose
    estimator.reset(Pose(*start))
    err = np.empty(len(log["enc"]))
    for i, ((eL, eR), s, (x, y, _)) in enumerate(zip(log["enc"], log["sonar"], log["true"])):
        estimator.correct(s)
        estimator.predict(eL, eR, DT)
        e = estimator.pose
        err[i] = np.hypot(e.x - x, e.y - y)
    return err
