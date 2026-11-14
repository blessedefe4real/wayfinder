"""A small ray-casting camera renderer for step 4.

Steps 1-3 used `BlobCamera`, which "detects" the target without producing an image.
To compare the report's colour thresholding with a learned detector we need actual
camera frames. This renders 64 x 48 RGB images the way 1990s ray-casting games did:
one ray per image column, with walls, furniture (cylinders) and the person carrying the
coloured card drawn back-to-front as vertical slices. Lighting, colour cast, sensor
noise and look-alike red/pink furniture make detection realistically hard.

Every rendered frame also returns its label: which pixels show the target card,
and the card's centre column xc.
"""
from __future__ import annotations

import colorsys
from dataclasses import dataclass, field

import numpy as np

from ..robot import Pose
from ..world import World

W, H = 64, 48
FOV = np.deg2rad(60.0)
FOCAL = (W / 2) / np.tan(FOV / 2)          # pixels
CAM_HEIGHT = 400.0                          # mm, camera on top of the P3-DX
WALL_HEIGHT = 2500.0
PERSON = dict(radius=150.0, height=1700.0, card_z=(650.0, 900.0))   # card held at waist height
CARD_HSV = (348 / 360, 0.85, 0.88)          # the report's coloured target: saturated pink-red

# pixel ownership ids
BG, WALL, FURNITURE, PERSON_ID, CARD = 0, 1, 2, 3, 4


def hsv(h, s, v):
    return np.array(colorsys.hsv_to_rgb(h % 1.0, s, v))


@dataclass
class Lighting:
    gain: float = 1.0                        # overall brightness
    cast: tuple = (1.0, 1.0, 1.0)            # per-channel colour cast (white balance)
    gradient: float = 0.0                    # left-right brightness slope (window light)
    noise: float = 0.01                      # sensor noise std (0-1 scale)

    @staticmethod
    def random(rng, strength=1.0):
        """strength 0 = studio lighting; 1 = the full range used in training/testing."""
        return Lighting(
            gain=float(np.exp(rng.normal(0, 0.35 * strength))),
            cast=tuple(np.exp(rng.normal(0, 0.12 * strength, 3))),
            gradient=float(rng.normal(0, 0.35 * strength)),
            noise=float(0.01 + rng.uniform(0, 0.04) * strength),
        )


@dataclass
class Scene:
    world: World
    wall_rgb: np.ndarray                     # (M, 3)
    furniture_rgb: np.ndarray                # (K, 3)
    furniture_h: np.ndarray                  # (K,) mm
    clothing_rgb: np.ndarray = field(default_factory=lambda: hsv(0.6, 0.4, 0.5))
    card_rgb: np.ndarray = field(default_factory=lambda: hsv(*CARD_HSV))
    floor_rgb: np.ndarray = field(default_factory=lambda: np.array([0.42, 0.38, 0.33]))
    ceiling_rgb: np.ndarray = field(default_factory=lambda: np.array([0.85, 0.85, 0.82]))


def random_colours(rng, n, distractor_p=0.0):
    """Furniture colours: mostly muted or non-red hues; with probability distractor_p a
    piece is red/pink like the target card (the colour-threshold failure case)."""
    out = []
    for _ in range(n):
        if rng.random() < distractor_p:
            out.append(hsv(rng.uniform(-0.04, 0.03) + CARD_HSV[0] + 0.0, rng.uniform(0.6, 0.95),
                           rng.uniform(0.6, 0.95)))
        else:
            h = rng.uniform(0.08, 0.85)       # anything but red/pink
            out.append(hsv(h, rng.uniform(0.1, 0.6), rng.uniform(0.3, 0.8)))
    return np.array(out).reshape(-1, 3)


def make_scene(world: World, rng, distractor_p=0.0) -> Scene:
    M, K = len(world.segments), len(world.circles)
    walls = np.array([hsv(rng.uniform(0.05, 0.15), rng.uniform(0.0, 0.15), rng.uniform(0.7, 0.9))
                      for _ in range(M)]).reshape(-1, 3)
    clothing = hsv(rng.uniform(0.08, 0.85), rng.uniform(0.2, 0.7), rng.uniform(0.2, 0.7))
    return Scene(world, walls, random_colours(rng, K, distractor_p), rng.uniform(450, 1300, K), clothing)


# ------------------------------------------------------------------ geometry
def _ray_segments(ox, oy, ang, seg):
    dx, dy = np.cos(ang)[:, None], np.sin(ang)[:, None]
    if len(seg) == 0:
        return np.full(len(ang), np.inf), np.zeros(len(ang), int)
    x1, y1, x2, y2 = (seg[:, i][None, :] for i in range(4))
    sx, sy, px, py = x2 - x1, y2 - y1, x1 - ox, y1 - oy
    den = dx * sy - dy * sx
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (px * sy - py * sx) / den
        u = (px * dy - py * dx) / den
    t = np.where((np.abs(den) > 1e-12) & (t > 0) & (u >= 0) & (u <= 1), t, np.inf)
    i = t.argmin(1)
    return t[np.arange(len(ang)), i], i


def _ray_circles(ox, oy, ang, circ):
    if len(circ) == 0:
        return np.full(len(ang), np.inf), np.zeros(len(ang), int)
    dx, dy = np.cos(ang)[:, None], np.sin(ang)[:, None]
    cx, cy, r = circ[:, 0][None, :], circ[:, 1][None, :], circ[:, 2][None, :]
    ocx, ocy = ox - cx, oy - cy
    b = ocx * dx + ocy * dy
    disc = b**2 - (ocx**2 + ocy**2 - r**2)
    t = -b - np.sqrt(np.maximum(disc, 0))
    t = np.where((disc >= 0) & (t > 0), t, np.inf)
    i = t.argmin(1)
    return t[np.arange(len(ang)), i], i


# ----------------------------------------------------------------- rendering
COL_ANGLE = np.arctan((W / 2 - (np.arange(W) + 0.5)) / FOCAL)      # left positive
ROWS = np.arange(H)[:, None] + 0.5


def _row(z, d_perp):
    return H / 2 - FOCAL * (z - CAM_HEIGHT) / d_perp


def _shade(d):
    return 1.0 / (1.0 + d / 7000.0)


def render(scene: Scene, pose: Pose, target_xy=None, lighting: Lighting | None = None, rng=None,
           fov_deg: float = 60.0, yaw_deg: float = 0.0):
    """Returns (image float32 (H, W, 3) in [0, 1], ids uint8 (H, W), label dict).
    fov_deg / yaw_deg model a camera that differs from the nominal one (step-5 stress
    test: wrong lens, crooked mounting); the defaults are the nominal camera."""
    lighting = lighting or Lighting()
    rng = rng or np.random.default_rng()
    focal = FOCAL if fov_deg == 60.0 else (W / 2) / np.tan(np.deg2rad(fov_deg) / 2)
    col_angle = COL_ANGLE if fov_deg == 60.0 else np.arctan((W / 2 - (np.arange(W) + 0.5)) / focal)
    ang = pose.th + np.deg2rad(yaw_deg) + col_angle
    cosa = np.cos(col_angle)
    img = np.empty((H, W, 3))
    ids = np.zeros((H, W), np.uint8)
    # background: ceiling and floor (floor darkens towards the horizon)
    img[: H // 2] = scene.ceiling_rgb
    floor_shade = np.linspace(0.6, 1.0, H - H // 2)[:, None, None]
    img[H // 2:] = scene.floor_rgb * floor_shade

    def paint(d, z0, z1, rgb_cols, layer_id, valid):
        dp = np.maximum(d * cosa, 1.0)
        top = H / 2 - focal * (z1 - CAM_HEIGHT) / dp
        bot = H / 2 - focal * (z0 - CAM_HEIGHT) / dp
        m = (ROWS >= top[None, :]) & (ROWS < bot[None, :]) & valid[None, :]
        cols = np.broadcast_to((rgb_cols * _shade(d)[:, None])[None, :, :], (H, W, 3))
        img[m] = cols[m]
        ids[m] = layer_id

    w = scene.world
    d_w, i_w = _ray_segments(pose.x, pose.y, ang, w.segments)
    d_c, i_c = _ray_circles(pose.x, pose.y, ang, w.circles)
    d_t = np.full(W, np.inf)
    if target_xy is not None:
        d_t, _ = _ray_circles(pose.x, pose.y, ang, np.array([[*target_xy, PERSON["radius"]]]))

    face = 0.85 + 0.15 * np.abs(np.cos(ang))                  # cheap directional shading
    paint(np.where(np.isfinite(d_w), d_w, 1e5), 0, WALL_HEIGHT,
          scene.wall_rgb[i_w] * face[:, None] if len(w.segments) else np.ones((W, 3)) * 0.8,
          WALL, np.isfinite(d_w))

    # per column: furniture behind the person, then the person, then furniture in front
    # (furniture is shorter than the person, so the person can show above it)
    has_c = np.isfinite(d_c) & (d_c < d_w)
    if len(w.circles):
        paint(d_c, 0, scene.furniture_h[i_c], scene.furniture_rgb[i_c], FURNITURE, has_c & (d_c >= d_t))
    if target_xy is not None:
        ok = d_t < d_w
        z0, z1 = PERSON["card_z"]
        paint(d_t, 0, PERSON["height"], np.tile(scene.clothing_rgb, (W, 1)), PERSON_ID, ok)
        paint(d_t, z0, z1, np.tile(scene.card_rgb, (W, 1)), CARD, ok)
    if len(w.circles):
        paint(d_c, 0, scene.furniture_h[i_c], scene.furniture_rgb[i_c], FURNITURE, has_c & (d_c < d_t))

    # lighting and sensor
    grad = 1 + lighting.gradient * (np.arange(W) - W / 2) / W
    img = img * lighting.gain * np.array(lighting.cast)[None, None, :] * grad[None, :, None]
    img = img + rng.normal(0, lighting.noise, img.shape)
    img = np.clip(img, 0, 1).astype(np.float32)

    card = ids == CARD
    n = int(card.sum())
    label = {"visible": n >= 3, "card_pixels": n,
             "xc": float(np.nonzero(card)[1].mean() + 0.5) if n else None}
    return img, ids, label


def pixel_to_bearing(xc):
    """Image column (pixels, 0 = left edge) -> bearing (rad, left positive)."""
    return float(np.arctan((W / 2 - xc) / FOCAL))
