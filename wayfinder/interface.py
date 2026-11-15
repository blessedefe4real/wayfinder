"""The boundary between controllers and robots (step 5).

A controller only ever sees an `Observation` (what the P3-DX's own sensors give: the
8 front sonars, the wheel encoders, a camera frame) and answers with wheel speeds.
`SimRobot` implements the interface on the simulator; `ros2/wayfinder_bridge.py`
implements it on a real robot through ROS 2. The same controller code runs on both.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .robot import P3DX, P3DXParams, Pose
from .sensors import SonarRing
from .vision.render import PERSON, Lighting, render
from .world import World

DT = 0.1


@dataclass
class Observation:
    t: float
    sonar_mm: np.ndarray                 # (8,) front ring, sonar 0 = left
    encoders: tuple | None               # (eL, eR) mm/s over the last tick; None at start
    image: np.ndarray | None             # (48, 64, 3) float in [0, 1]
    lidar: np.ndarray | None = None      # step 11: (360,) 2-D lidar ranges in mm, if fitted


class RobotInterface:
    def observe(self) -> Observation: ...
    def command(self, vL: float, vR: float) -> None: ...


@dataclass
class SimRobot(RobotInterface):
    """The simulated P3-DX in a world with an optional person carrying the card.
    Ground truth (`pose`, `person`) is available for scoring but never passed to
    controllers."""

    world: World
    scene: object                         # vision.render.Scene
    params: P3DXParams = field(default_factory=P3DXParams)
    lighting: Lighting = field(default_factory=Lighting)
    seed: int = 0
    camera: bool = True
    sonar: SonarRing = field(default_factory=SonarRing)
    camera_fov_deg: float = 60.0
    camera_yaw_deg: float = 0.0
    lidar: object = None                  # step 11: a lidar.Lidar2D, if fitted

    def __post_init__(self):
        self.rng = np.random.default_rng(self.seed)
        self.lidar_rng = np.random.default_rng(self.seed + 7919)   # own stream: fitting a lidar changes nothing else
        self.robot = P3DX(params=self.params, rng=self.rng)
        self.person = None
        self.t = 0.0
        self._enc = None

    def reset(self, x, y, th):
        self.robot.reset(x, y, th)
        self.t, self._enc = 0.0, None

    @property
    def pose(self) -> Pose:
        return self.robot.pose

    def _person_circle(self):
        return None if self.person is None else np.array([[*self.person, PERSON["radius"]]])

    def observe(self) -> Observation:
        s = self.sonar.read(self.robot.pose, self.world, self.rng, extra_circles=self._person_circle())
        img = None
        if self.camera:
            img, _, _ = render(self.scene, self.robot.pose,
                               None if self.person is None else tuple(self.person), self.lighting, self.rng,
                               fov_deg=self.camera_fov_deg, yaw_deg=self.camera_yaw_deg)
        scan = None
        if self.lidar is not None:
            scan = self.lidar.read(self.robot.pose, self.world, self.lidar_rng, extra_circles=self._person_circle())
        return Observation(self.t, s, self._enc, img, scan)

    def command(self, vL, vR):
        self.robot.step(vL, vR, DT)
        self._enc = self.robot.last_encoder
        self.t += DT

    def collided(self) -> bool:
        p = self.robot.pose
        return self.world.collides(p.x, p.y, self.robot.params.radius, self._person_circle())
