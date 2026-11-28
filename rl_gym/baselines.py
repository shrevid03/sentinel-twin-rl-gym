"""Baseline defenders and the shared evaluation loop.

Every agent is a callable: agent(obs, env) -> ("action", MultiDiscrete action) or ("policy", explicit policy dict).
"""
from __future__ import annotations

import itertools

import numpy as np

from app.drill import GRID
from app.twin import DEFAULT_POLICY
from .environment import GRID_KEYS, SentinelDefenseEnv

APPROVE_ALL = {"review_threshold": 1.01, "block_threshold": 1.01, "max_auto_amount": 1e12, "review_new_device_over": 1e12, "review_spend_multiple": 0}
BLOCK_ALL = {"review_threshold": 0.0, "block_threshold": 0.0, "max_auto_amount": 1e12, "review_new_device_over": 1e12, "review_spend_multiple": 0}
REVIEW_ALL = {"review_threshold": 0.0, "block_threshold": 1.01, "max_auto_amount": 1e12, "review_new_device_over": 1e12, "review_spend_multiple": 0}


def fixed(policy):
    return lambda obs, env: ("policy", policy)


def grid_action(policy):
    return np.array([GRID[k].index(policy[k]) for k in GRID_KEYS])


def random_agent(obs, env):
    return ("action", env.action_space.sample())


def adaptive_heuristic(obs, env):
    """A sensible hand-written rule: tighten review when chargebacks or review-found fraud show up, loosen when the
    queue is overflowing, otherwise drift back to the default."""
    a = env.action.copy()
    chargebacks, found, backlog = obs[17], obs[18], obs[15]
    if chargebacks > 0.55 or found > 0.6:
        a[0] = min(a[0] + 1, 2)          # lower review threshold (0.5 -> 0.4 -> 0.3)
        a[2] = min(a[2] + 1, 2)          # lower auto-approve limit
    elif backlog > 0.6:
        a[0] = max(a[0] - 1, 0)
    return ("action", a)


def run_episode(agent, env, seed):
    obs, _ = env.reset(seed=seed)
    done, steps = False, []
    while not done:
        kind, x = agent(obs, env)
        obs, r, done, _, info = env.step(x) if kind == "action" else env.step_policy(x)
        steps.append(info)
    return summarise(steps), steps


def summarise(steps):
    tot = lambda k: sum(s[k] for s in steps)  # noqa: E731
    led = {k: round(sum(s["ledger"][k] for s in steps), 2) for k in steps[0]["ledger"]}
    fraud, good = tot("fraud_inr"), tot("good_orders")
    return {"reward_inr": round(tot("reward_inr"), 2), "fraud_lost_inr": led["fraud_lost"],
            "fraud_recall": round(tot("fraud_intercepted_inr") / fraud, 4) if fraud else None,
            "false_positive_rate": round(tot("good_flagged") / good, 4) if good else None,
            "review_rate": round(tot("held_today") / max(tot("orders"), 1), 4),
            "churned": steps[-1]["churned"], "timeouts": tot("timeouts"), "ledger": led}


def evaluate(agent, split="test", seeds=range(1000, 1020), env=None):
    env = env or SentinelDefenseEnv(split=split)
    rows = [run_episode(agent, env, s)[0] for s in seeds]
    out = {}
    for k in ("reward_inr", "fraud_lost_inr", "fraud_recall", "false_positive_rate", "review_rate", "churned", "timeouts"):
        v = np.array([r[k] for r in rows], dtype=float)
        out[k] = {"mean": float(v.mean()), "ci95": float(1.96 * v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0}
    out["episodes"] = len(rows)
    return out, rows


def best_fixed_policy(seeds=range(0, 10), env=None):
    """The drill's 216-policy grid, each held fixed for whole episodes; tuned on TRAINING seeds only."""
    env = env or SentinelDefenseEnv(split="train")
    best, best_r = None, -1e18
    for combo in itertools.product(*GRID.values()):
        p = {**DEFAULT_POLICY, **dict(zip(GRID_KEYS, combo))}
        r = np.mean([run_episode(fixed(p), env, s)[0]["reward_inr"] for s in seeds])
        if r > best_r:
            best, best_r = p, r
    return best, best_r
