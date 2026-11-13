"""Point-goal navigation in randomly cluttered rooms: the task both the report's
subsumption controller and the learned policy are scored on.

Both controllers see the same things the real P3-DX would: 8 sonar ranges and the goal
position relative to the *odometry* estimate. Success is judged on the true pose.
"""
from __future__ import annotations

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
    _Base = gym.Env
except ImportError:  # the env still works without gymnasium installed
    gym, spaces, _Base = None, None, object

from ..robot import P3DX, wrap_pi
from ..sensors import SonarRing
from ..world import World, box_walls
from .sonar_memory import N_SECTORS, SonarMemory

ROOM = 8000.0          # mm, square room side
DT = 0.1
MAX_STEPS = 600        # 60 s
V_MAX = 300.0          # mm/s wheel speed for both controllers
GOAL_RADIUS = 250.0
SONAR_CLIP = 3000.0
OBS_DIM = 8 + 3 + 2                 # v1 observation
OBS_DIM_MEMORY = OBS_DIM + N_SECTORS  # v2: + sonar-memory sectors


def random_room(rng: np.random.Generator, n_obstacles=(5, 10)) -> World:
    h = ROOM / 2
    walls = [box_walls(-h, -h, h, h)]
    # an optional interior wall stub, like a doorway or desk
    if rng.random() < 0.5:
        x = rng.uniform(-h + 1500, h - 1500)
        y0 = rng.choice([-h, h])
        L = rng.uniform(1500, 3500)
        walls.append(np.array([[x, y0, x, y0 - np.sign(y0) * L]]))
    n = rng.integers(*n_obstacles, endpoint=True)
    circles = np.column_stack([rng.uniform(-h + 600, h - 600, n), rng.uniform(-h + 600, h - 600, n),
                               rng.uniform(200, 450, n)])
    return World(np.vstack(walls), circles)


def _free_point(world, rng, margin=500.0):
    h = ROOM / 2 - margin
    for _ in range(1000):
        p = rng.uniform(-h, h, 2)
        if world.clearance(*p) > margin:
            return p
    raise RuntimeError("no free point")


class NavEnv(_Base):
    metadata = {"render_modes": []}

    def __init__(self, seed: int | None = None, memory: bool = False, reward: str = "v1"):
        """memory: append the 12 sonar-memory sectors to the observation (step 2).
        reward: "v1" (step 1) or "safe" (step 2: bigger crash penalty and a penalty on
        true body clearance, which the simulator knows even where the sonars are blind;
        the policy itself never sees ground truth)."""
        self.use_memory = memory
        self.reward_mode = reward
        self.obs_dim = OBS_DIM_MEMORY if memory else OBS_DIM
        self.memory = SonarMemory()
        if spaces is not None:
            self.observation_space = spaces.Box(-1.0, 1.0, (self.obs_dim,), np.float32)
            self.action_space = spaces.Box(-1.0, 1.0, (2,), np.float32)
        self._rng = np.random.default_rng(seed)
        self.sonar = SonarRing()

    # ---------------------------------------------------------------- api
    def reset(self, seed: int | None = None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        rng = self._rng
        self.world = random_room(rng)
        for _ in range(100):
            start, goal = _free_point(self.world, rng), _free_point(self.world, rng)
            if np.linalg.norm(goal - start) > 4000:
                break
        self.robot = P3DX(rng=rng)
        self.robot.reset(*start, rng.uniform(-np.pi, np.pi))
        self.goal = goal
        self.start = start
        self.steps = 0
        self.prev_action = np.zeros(2)
        self.path = [tuple(start)]
        self._sonar = self.sonar.read(self.robot.pose, self.world, rng)
        self.memory.reset()
        self.memory.update(self.robot.odom, self._sonar)
        self._prev_d = self._goal_dist_odom()
        return self._obs(), {}

    def step(self, action):
        a = np.clip(np.asarray(action, float), -1, 1)
        self.robot.step(*(a * V_MAX), DT)
        self.steps += 1
        self.path.append((self.robot.pose.x, self.robot.pose.y))
        self._sonar = self.sonar.read(self.robot.pose, self.world, self._rng)
        self.memory.update(self.robot.odom, self._sonar)

        d = self._goal_dist_odom()
        reward = (self._prev_d - d) / 100.0 - 0.01
        self._prev_d = d
        m = self._sonar.min()
        if m < 400:
            reward -= 0.1 * (1 - m / 400)

        p = self.robot.pose
        clearance = self.world.clearance(p.x, p.y) - self.robot.params.radius
        collided = clearance < 0
        success = np.hypot(p.x - self.goal[0], p.y - self.goal[1]) < GOAL_RADIUS
        terminated = collided or success
        if self.reward_mode == "safe":
            if clearance < 250:
                reward -= 0.5 * (1 - max(clearance, 0) / 250)
            if collided:
                reward -= 50.0
        elif collided:
            reward -= 20.0
        if success:
            reward += 20.0
        truncated = self.steps >= MAX_STEPS
        self.prev_action = a
        info = {"success": success, "collision": collided, "time": self.steps * DT,
                "clearance": float(clearance)}
        return self._obs(), reward, terminated, truncated, info

    # ------------------------------------------------------------ helpers
    def _goal_dist_odom(self):
        o = self.robot.odom
        return float(np.hypot(self.goal[0] - o.x, self.goal[1] - o.y))

    def goal_in_robot_frame(self):
        o = self.robot.odom
        d = self._goal_dist_odom()
        b = float(wrap_pi(np.arctan2(self.goal[1] - o.y, self.goal[0] - o.x) - o.th))
        return d, b

    def _obs(self):
        d, b = self.goal_in_robot_frame()
        s = np.minimum(self._sonar, SONAR_CLIP) / SONAR_CLIP * 2 - 1
        g = [min(d / ROOM, 1.0) * 2 - 1, np.sin(b), np.cos(b)]
        parts = [s, g, self.prev_action]
        if self.use_memory:
            parts.append(self.memory.features(self.robot.odom))
        return np.concatenate(parts).astype(np.float32)

    @property
    def sonar_mm(self):
        return self._sonar
