"""Step 4: renderer, detectors, CNN gradients and the Kalman tracker."""
import numpy as np
import pytest

from wayfinder.ml.cnn import N_COLS, TargetCNN, conv_backward, conv_forward, pool_backward, pool_forward
from wayfinder.robot import Pose
from wayfinder.vision.colour_detector import ColourThresholdDetector, rgb_to_hsv
from wayfinder.vision.dataset import ABSENT, label_to_class, make_dataset
from wayfinder.vision.render import CARD, H, W, Lighting, make_scene, pixel_to_bearing, render
from wayfinder.vision.tracking import BearingKalman, KalmanController, ThirdsController
from wayfinder.world import World, box_walls

ROOM = World(box_walls(-5000, -5000, 5000, 5000))


def _scene(distractor_p=0.0, seed=0):
    return make_scene(ROOM, np.random.default_rng(seed), distractor_p)


def test_render_shapes_and_label_for_a_target_straight_ahead():
    img, ids, lab = render(_scene(), Pose(0, 0, 0), (2000, 0), Lighting(noise=0), np.random.default_rng(0))
    assert img.shape == (H, W, 3) and img.dtype == np.float32 and 0 <= img.min() and img.max() <= 1
    assert lab["visible"] and lab["xc"] == pytest.approx(W / 2, abs=1)
    assert (ids == CARD).sum() == lab["card_pixels"]


@pytest.mark.parametrize("bearing_deg,side", [(20, "left"), (-20, "right")])
def test_target_to_the_left_appears_in_the_left_of_the_image(bearing_deg, side):
    b = np.deg2rad(bearing_deg)
    _, _, lab = render(_scene(), Pose(), (3000 * np.cos(b), 3000 * np.sin(b)), Lighting(noise=0))
    assert (lab["xc"] < W / 2) == (side == "left")
    assert pixel_to_bearing(lab["xc"]) == pytest.approx(b, abs=np.deg2rad(2))


def test_target_behind_the_robot_or_behind_a_wall_is_not_visible():
    _, _, lab = render(_scene(), Pose(), (-2000, 0), Lighting(noise=0))
    assert not lab["visible"] and label_to_class(lab) == ABSENT
    walled = World(np.vstack([box_walls(-5000, -5000, 5000, 5000), [[1000, -2000, 1000, 2000]]]))
    _, _, lab = render(make_scene(walled, np.random.default_rng(0)), Pose(), (2500, 0), Lighting(noise=0))
    assert not lab["visible"]


def test_colour_detector_finds_the_card_in_clean_light():
    det = ColourThresholdDetector()
    img, _, lab = render(_scene(), Pose(), (2500, 300), Lighting(noise=0.005), np.random.default_rng(1))
    assert det.detect(img) == pytest.approx(lab["xc"], abs=1.5)


def test_colour_detector_is_fooled_by_red_furniture():
    world = World(box_walls(-5000, -5000, 5000, 5000), [[2500, -600, 300]])
    sc = make_scene(world, np.random.default_rng(0), distractor_p=1.0)    # the chair is red
    img, _, lab = render(sc, Pose(), None, Lighting(noise=0))
    assert not lab["visible"] and ColourThresholdDetector().detect(img) is not None


def test_rgb_to_hsv_known_colours():
    h, s, v = rgb_to_hsv(np.array([[1.0, 0, 0], [0, 1.0, 0], [0.5, 0.5, 0.5]]))
    assert h[:2] == pytest.approx([0, 1 / 3]) and s == pytest.approx([1, 1, 0], abs=1e-6)


def test_dataset_labels_are_consistent():
    X, y, xc = make_dataset(60, seed=5)
    assert X.shape == (60, H, W, 3) and set(np.unique(y)) <= set(range(N_COLS + 1))
    vis = y != ABSENT
    assert np.all(np.isfinite(xc[vis])) and np.all(np.isnan(xc[~vis]))
    assert np.all(y[vis] == np.clip(xc[vis] // 4, 0, 15))


def test_conv_and_pool_gradients():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2, 6, 8, 3)); Wk = rng.normal(size=(27, 4)); b = rng.normal(size=4)
    out, cols = conv_forward(X, Wk, b)
    G = rng.normal(size=out.shape)
    dX, dW, _ = conv_backward(G, cols, Wk, X.shape)
    for arr, grad in [(X, dX), (Wk, dW)]:
        idx = tuple(rng.integers(0, n) for n in arr.shape)
        old = arr[idx]
        arr[idx] = old + 1e-6; lp = (conv_forward(X, Wk, b)[0] * G).sum()
        arr[idx] = old - 1e-6; lm = (conv_forward(X, Wk, b)[0] * G).sum()
        arr[idx] = old
        assert grad[idx] == pytest.approx((lp - lm) / 2e-6, rel=1e-5)
    P, mask = pool_forward(X)
    G = rng.normal(size=P.shape)
    dX = pool_backward(G, mask)
    assert dX.shape == X.shape and dX.sum() == pytest.approx(G.sum())


def test_cnn_end_to_end_gradients():
    rng = np.random.default_rng(1)
    m = TargetCNN(channels=(3, 4, 5), seed=2)
    for lst in (m.convW, m.convb):
        for i in range(len(lst)):
            lst[i] = lst[i].astype(np.float64)
    m.w_col, m.b_col, m.w_abs, m.b_abs = (a.astype(np.float64) for a in (m.w_col, m.b_col, m.w_abs, m.b_abs))
    X = rng.uniform(0, 1, (3, H, W, 3)); y = np.array([3, ABSENT, 12])
    _, grads = m.loss_and_grads(X, y)
    for P, G in zip(m.params(), grads):
        idx = tuple(rng.integers(0, n) for n in P.shape)
        old = P[idx]
        P[idx] = old + 1e-5; lp, _ = m.loss_and_grads(X, y)
        P[idx] = old - 1e-5; lm, _ = m.loss_and_grads(X, y)
        P[idx] = old
        assert G[idx] == pytest.approx((lp - lm) / 2e-5, rel=1e-3, abs=1e-6)


def test_kalman_predicts_through_dropouts_and_gates_jumps():
    kf = BearingKalman()
    kf.init(0.0)
    for k in range(1, 40):                     # target sweeping left at 0.3 rad/s
        kf.predict(0.1); kf.update(0.03 * k)
    for _ in range(10):                        # 1 s with no detection
        kf.predict(0.1)
    assert kf.x[0] == pytest.approx(0.03 * 49, abs=0.08)
    nu, S = kf.innovation(kf.x[0] + 1.0)       # a "detection" 57 degrees away
    assert abs(nu) / np.sqrt(S) > kf.gate


class _FixedDetector:
    name = "fixed"
    def __init__(self, xc): self.xc = xc
    def detect(self, img): return self.xc


def test_thirds_controller_turns_towards_the_blob():
    far = np.full(8, 5000.0)
    c = ThirdsController(_FixedDetector(5.0)); c.reset(Pose())
    assert np.allclose(c.act(None, far, Pose()), [-100, 100])          # blob on the left -> turn left


def test_kalman_controller_turns_towards_the_target():
    far = np.full(8, 5000.0)
    c = KalmanController(_FixedDetector(5.0)); c.reset(Pose())
    cmd = c.act(None, far, Pose())
    assert cmd[1] > cmd[0]
