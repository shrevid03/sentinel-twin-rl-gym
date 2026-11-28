"""Verifier for the RL gym: API, determinism, no label leakage, reward accounting, and reward-hacking checks."""
import copy

import numpy as np
import pytest

gym = pytest.importorskip("gymnasium")

from rl_gym import reward as R  # noqa: E402
from rl_gym.baselines import APPROVE_ALL, BLOCK_ALL, REVIEW_ALL, best_fixed_policy, evaluate, fixed  # noqa: E402
from rl_gym.environment import SentinelDefenseEnv, decide  # noqa: E402
from app.twin import DEFAULT_POLICY, Twin  # noqa: E402


@pytest.fixture(scope="module")
def env():
    return SentinelDefenseEnv(split="train")


def test_gymnasium_check_env(env):
    from gymnasium.utils.env_checker import check_env
    check_env(SentinelDefenseEnv(split="train"), skip_render_check=True)


def test_same_seed_same_trajectory(env):
    acts = [env.action_space.sample() for _ in range(env.days)]
    runs = []
    for _ in range(2):
        e = SentinelDefenseEnv(split="train", library=env.lib)
        o, _ = e.reset(seed=7)
        traj = [o]
        for a in acts:
            o, r, *_ = e.step(a)
            traj.append(np.append(o, r))
        runs.append(np.concatenate(traj))
    assert np.array_equal(runs[0], runs[1])


@pytest.mark.parametrize("staffing", ["steady", "variable"])
def test_observation_never_contains_todays_labels(env, staffing):
    """Flip the fraud label of every order that can appear today: the observation after the step must not change
    (only the reward may). Labels reach the defender only later: chargebacks, review outcomes, churn."""
    e = SentinelDefenseEnv(split="train", library=copy.deepcopy(env.lib), staffing=staffing)
    e.reset(seed=3)
    for _ in range(5):
        e.step(e.action_space.sample())
    twin = copy.deepcopy(e)
    for o in twin.traffic:
        o["fraud"] = not o["fraud"]
    for cs in twin.camps.values():
        for c in cs:
            for o in c["orders"]:
                o["fraud"] = not o["fraud"]
    a = e.action_space.sample()
    o1, r1, *_ = e.step(a)
    o2, r2, *_ = twin.step(a)
    assert np.array_equal(o1, o2)
    assert r1 != r2   # the labels did change the money, so the test is not vacuous


def test_reward_is_exactly_the_rupee_ledger(env):
    env.reset(seed=11)
    total, done = 0.0, False
    while not done:
        _, r, done, _, info = env.step(env.action_space.sample())
        assert r == pytest.approx(R.total(info["ledger"]) / R.SCALE, abs=1e-6)
        assert info["reward_inr"] == pytest.approx(sum(v * (1 if k == "revenue" else -1) for k, v in info["ledger"].items()), abs=0.05)
        total += r
    assert np.isfinite(total)


def test_decision_rule_matches_the_app():
    rng = np.random.default_rng(0)
    for _ in range(500):
        p = {**DEFAULT_POLICY, "review_threshold": float(rng.choice([0.3, 0.4, 0.5])), "review_spend_multiple": float(rng.choice([0, 2.5, 4]))}
        risk, amt, nd, sr = float(rng.random()), float(rng.uniform(100, 200000)), bool(rng.random() < .3), float(rng.uniform(0, 6))
        app = Twin.decide(None, risk, amt, nd, p, sr)
        assert ["approve", "review", "block"][decide(risk, amt, nd, sr, p)] == app


def test_degenerate_policies_lose_and_the_queue_cap_bites(env):
    """Reward hacking: approving, blocking or reviewing everything must all score clearly below the best fixed
    policy; reviewing everything overflows the queue (orders time out and fraud goes through)."""
    best, _ = best_fixed_policy(seeds=range(0, 3), env=env)
    seeds = range(500, 505)
    score = lambda p: evaluate(fixed(p), split="test", seeds=seeds)[0]  # noqa: E731
    b = score(best)
    for p in (APPROVE_ALL, BLOCK_ALL, REVIEW_ALL):
        m = score(p)
        assert m["reward_inr"]["mean"] < b["reward_inr"]["mean"] - 1e6
    assert score(REVIEW_ALL)["timeouts"]["mean"] > 100


# ---------------------------------------------------------------- the threshold-probing attacker (attacker="probing")
def test_prober_exploits_a_fixed_policy(env):
    """The prober must actually hurt a fixed policy: the app's default rules earn far less against it."""
    seeds = range(500, 505)
    calm = evaluate(fixed(DEFAULT_POLICY), seeds=seeds, env=SentinelDefenseEnv(split="test", library=env.lib))[0]
    probed = evaluate(fixed(DEFAULT_POLICY), seeds=seeds, env=SentinelDefenseEnv(split="test", attacker="probing", library=env.lib))[0]
    assert probed["reward_inr"]["mean"] < calm["reward_inr"]["mean"] - 2e6


def test_prober_never_reads_the_policy():
    """Its only inputs are the outcomes of its own orders; it holds no reference to the environment or the policy,
    and identical outcome histories give identical plans whatever the policy was."""
    from rl_gym.prober import ProbingAttacker
    plans = []
    for _ in range(2):
        p = ProbingAttacker([0.05, 0.1], np.random.default_rng(1))
        hist = []
        for day in range(8):
            plan = p.plan()
            hist.append(plan)
            p.receive([(a, 0 if a < 12_000 else 1, k) for a, r, k in plan])   # a defender capping at ₹12,000
        plans.append(hist)
        assert all(isinstance(v, (int, float, list, np.ndarray, np.random.Generator)) or v is None for v in vars(p).values())
    assert plans[0] == plans[1]
    assert 10_000 < p.lo < 12_000   # it found the cap from outcomes alone


def test_probing_env_is_deterministic_and_leak_free(env):
    e1 = SentinelDefenseEnv(split="train", attacker="probing", library=env.lib)
    e2 = SentinelDefenseEnv(split="train", attacker="probing", library=env.lib)
    acts = [e1.action_space.sample() for _ in range(e1.days)]
    for e in (e1, e2):
        e.reset(seed=5)
    for a in acts:
        o1, r1, *_ = e1.step(a)
        o2, r2, *_ = e2.step(a)
        assert np.array_equal(o1, o2) and r1 == r2
    e = SentinelDefenseEnv(split="train", attacker="probing", library=copy.deepcopy(env.lib))
    e.reset(seed=3)
    for _ in range(6):
        e.step(e.action_space.sample())
    twin = copy.deepcopy(e)
    for o in twin.traffic:
        o["fraud"] = not o["fraud"]
    for cs in twin.camps.values():
        for c in cs:
            for o in c["orders"]:
                o["fraud"] = not o["fraud"]
    a = e.action_space.sample()
    assert np.array_equal(e.step(a)[0], twin.step(a)[0])


def test_prober_orders_stay_within_the_upi_limit(env):
    from rl_gym.prober import ProbingAttacker
    from rl_gym.baselines import APPROVE_ALL, run_episode
    e = SentinelDefenseEnv(split="train", attacker="probing", library=env.lib)
    _, steps = run_episode(fixed(APPROVE_ALL), e, 1)
    assert max(s["prober"]["stolen_inr"] / max(s["prober"]["orders"], 1) for s in steps) <= ProbingAttacker.MAX_AMOUNT
