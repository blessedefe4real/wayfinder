"""Step 2: sonar memory, warm start, safe reward and the learned safety critic."""
import numpy as np
import pytest

from wayfinder.ml.es import warm_start
from wayfinder.ml.nav_env import OBS_DIM, OBS_DIM_MEMORY, NavEnv
from wayfinder.ml.policies import MLPPolicy, run_episode
from wayfinder.ml.safety import CANDIDATES, RiskMLP, Shield, roc_auc
from wayfinder.ml.sonar_memory import N_SECTORS, SonarMemory
from wayfinder.robot import Pose
from wayfinder.sensors import SONAR_ANGLES_DEG, SonarRing
from wayfinder.world import World


def test_sonar_ring_has_blind_gaps_where_v1_crashed():
    """An obstacle at 70 degrees falls between the 50 and 90 degree beams."""
    w = World(circles=[[700 * np.cos(np.deg2rad(70)), 700 * np.sin(np.deg2rad(70)), 120]])
    s = SonarRing(noise_std_frac=0).read(Pose(0, 0, 0), w, np.random.default_rng(0))
    assert s.min() == 5000  # invisible right now


def test_memory_keeps_an_obstacle_after_it_slides_into_the_blind_gap():
    mem = SonarMemory()
    ranges = np.full(8, 5000.0)
    ranges[list(SONAR_ANGLES_DEG).index(50)] = 400.0   # seen by the 50 deg sonar
    mem.update(Pose(0, 0, 0), ranges)
    # robot turns right by 20 degrees: the echo point now sits at ~70 deg (blind gap)
    mem.update(Pose(0, 0, np.deg2rad(-20)), np.full(8, 5000.0))
    sec = mem.sectors(Pose(0, 0, np.deg2rad(-20)))
    assert sec.shape == (N_SECTORS,)
    k = int(np.argmin(sec))
    assert k in (2, 3)                                  # 60-90 deg sector, left side
    assert sec[k] == pytest.approx(400 + 200 - 260, abs=1)


def test_memory_forgets_after_horizon():
    mem = SonarMemory(horizon_steps=3)
    r = np.full(8, 5000.0); r[3] = 500
    mem.update(Pose(), r)
    for _ in range(3):
        mem.update(Pose(), np.full(8, 5000.0))
    assert (mem.sectors(Pose()) == mem.clip).all()


def test_env_observation_sizes():
    assert NavEnv().reset(seed=1)[0].shape == (OBS_DIM,)
    assert NavEnv(memory=True).reset(seed=1)[0].shape == (OBS_DIM_MEMORY,)


def test_warm_start_reproduces_the_old_policy_exactly():
    old = MLPPolicy(OBS_DIM).init(np.random.default_rng(3))
    new = warm_start(old, OBS_DIM_MEMORY)
    a = run_episode(NavEnv(), old, 42)
    b = run_episode(NavEnv(memory=True), new, 42)
    assert (a["success"], a["collision"], a["time"]) == (b["success"], b["collision"], b["time"])


def test_safe_reward_punishes_crashes_harder():
    pol = MLPPolicy(OBS_DIM).init(np.random.default_rng(0))
    for seed in range(30):
        a = run_episode(NavEnv(), pol, seed)
        if a["collision"]:
            b = run_episode(NavEnv(reward="safe"), pol, seed)
            assert b["collision"] and b["return"] < a["return"]
            return
    pytest.skip("no crash found in 30 rooms")


def test_roc_auc_known_values():
    assert roc_auc(np.array([0.1, 0.4, 0.35, 0.8]), np.array([0, 0, 1, 1])) == pytest.approx(0.75)
    assert roc_auc(np.array([0.5, 0.5]), np.array([0, 1])) == pytest.approx(0.5)


def test_risk_mlp_gradients_match_finite_differences():
    """The backprop used in training agrees with numerical gradients (with class weights)."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 5)); y = (X[:, 0] > 0).astype(float)
    m = RiskMLP(5, hidden=(6, 4), seed=1)
    grads = m.gradients(X, y, pos_weight=3.0)
    params = m.W + m.b
    for P, G in zip(params, grads):
        idx = tuple(rng.integers(0, n) for n in P.shape)
        old = P[idx]
        P[idx] = old + 1e-5; lp = m.loss(X, y, 3.0)
        P[idx] = old - 1e-5; lm = m.loss(X, y, 3.0)
        P[idx] = old
        assert G[idx] == pytest.approx((lp - lm) / 2e-5, rel=1e-4, abs=1e-8)


def test_risk_mlp_learns_a_separable_rule():
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, (4000, 3)); y = ((X[:, 0] + X[:, 1]) > 0.8).astype(float)
    m = RiskMLP(3, hidden=(16,))
    m.fit(X, y, epochs=15, verbose=False)
    assert roc_auc(m.predict(X), y) > 0.98


class _Const:
    def __init__(self, a): self.a = np.asarray(a, float)
    def reset(self, env): pass
    def act(self, env, obs): return self.a


class _ForwardIsRisky:
    """A fake critic: driving forward fast is risky, anything else is safe."""
    def predict(self, X):
        a = X[:, -2:]
        return np.where((a[:, 0] > 0.8) & (a[:, 1] > 0.8), 0.99, 0.01)


def test_shield_passes_safe_actions_and_replaces_risky_ones():
    env = NavEnv(memory=True); obs, _ = env.reset(seed=0)
    sh = Shield(_Const([0.3, 0.3]), _ForwardIsRisky(), threshold=0.5); sh.reset(env)
    assert np.allclose(sh.act(env, obs), [0.3, 0.3]) and sh.interventions == 0
    sh = Shield(_Const([1.0, 1.0]), _ForwardIsRisky(), threshold=0.5); sh.reset(env)
    a = sh.act(env, obs)
    assert sh.interventions == 1
    assert any(np.allclose(a, c) for c in CANDIDATES)
    assert np.allclose(a, [0.5, 0.5])   # the safe alternative closest to what was asked
