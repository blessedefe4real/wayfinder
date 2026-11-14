"""Rendered training and test images for the target detectors (step 4)."""
from __future__ import annotations

import numpy as np

from ..ml.nav_env import random_room
from ..robot import Pose
from ..world import report_map
from .render import FOV, Lighting, W, make_scene, render

N_BINS = 16                     # image columns are grouped into 16 bins of 4 pixels
ABSENT = N_BINS                 # class index for "no target in view"


def label_to_class(label):
    if not label["visible"]:
        return ABSENT
    return int(np.clip(label["xc"] // (W / N_BINS), 0, N_BINS - 1))


def sample_frame(rng, lighting_strength=1.0, distractor_p=0.35, p_target_in_view=0.75):
    world = report_map() if rng.random() < 0.3 else random_room(rng)
    scene = make_scene(world, rng, distractor_p=distractor_p)
    h = 3800
    for _ in range(200):
        x, y = rng.uniform(-h, h, 2)
        if world.clearance(x, y) > 400:
            break
    pose = Pose(x, y, rng.uniform(-np.pi, np.pi))
    target = None
    for _ in range(50):
        if rng.random() < p_target_in_view:
            b = pose.th + rng.uniform(-FOV / 2 - 0.1, FOV / 2 + 0.1)
            r = rng.uniform(700, 6000)
            t = (x + r * np.cos(b), y + r * np.sin(b))
        else:
            t = tuple(rng.uniform(-h, h, 2))
        if world.clearance(*t) > 250 and np.hypot(t[0] - x, t[1] - y) > 500:
            target = t
            break
    light = Lighting.random(rng, lighting_strength)
    img, _, label = render(scene, pose, target, light, rng)
    return img, label


def make_dataset(n, seed, lighting_strength=None, distractor_p=None):
    """If lighting_strength / distractor_p are None they are drawn per image (training);
    fixed values give a test condition."""
    rng = np.random.default_rng(seed)
    X = np.empty((n, 48, W, 3), np.float32)
    y = np.empty(n, int)
    xc = np.full(n, np.nan)
    for i in range(n):
        ls = rng.uniform(0, 1) if lighting_strength is None else lighting_strength
        dp = rng.choice([0.0, 0.35]) if distractor_p is None else distractor_p
        X[i], lab = sample_frame(rng, ls, dp)
        y[i] = label_to_class(lab)
        if lab["visible"]:
            xc[i] = lab["xc"]
    return X, y, xc
