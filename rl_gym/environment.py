"""SentinelDefenseEnv: a sequential fraud-defence environment (Gymnasium API).

One step = one simulated day. The agent picks the decision policy for the day from the drill's own 216-policy grid
(review threshold x block threshold x auto-approve limit x new-device limit x spend-jump rule). Then:

1. the day's orders arrive: genuine traffic from customers who have not churned, plus the attacker's campaigns, all
   scored earlier by the real engine (rl_gym/library.py);
2. the policy decides each order with the same rule as the app (approve / review / block);
3. the review queue (limited capacity) works through orders held on earlier days; orders that wait too long time out
   and go through, fraud included;
4. consequences carry forward: blocked genuine customers may churn, chargebacks for approved fraud arrive DELAY days
   later, and the attacker adapts: a tactic that got caught moves to a quieter variant, one that worked is used more.

The observation contains only what a real defender would know that morning: yesterday's decision mix and risk
profile, the queue, chargebacks that have arrived, review outcomes, churn and the current policy. It never contains the
labels of today's orders (tests/test_rl_environment.py checks this).
"""
from __future__ import annotations

import math

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from app.drill import GRID
from app.twin import DEFAULT_POLICY
from . import reward as R
from .library import load
from .prober import ProbingAttacker

GRID_KEYS = list(GRID)
NVEC = [len(GRID[k]) for k in GRID_KEYS]       # [3, 2, 3, 3, 4] -> 216 policies
OBS_DIM = 26
STAFFING = (0.25, 1.0, 1.75)   # share of normal review capacity on a short-staffed / normal / extra-staffed day


def decide(risk, amount, new_device, spend_ratio, p):
    """The app's decision rule (Twin.decide), inlined for speed; a test checks they agree."""
    if risk >= p["block_threshold"]:
        return 2
    if (risk >= p["review_threshold"] or amount > p["max_auto_amount"] or (new_device and amount > p["review_new_device_over"])
            or (p["review_spend_multiple"] and spend_ratio >= p["review_spend_multiple"])):
        return 1
    return 0


def policy_from_action(a):
    return {**DEFAULT_POLICY, **{k: GRID[k][int(i)] for k, i in zip(GRID_KEYS, a)}}


class SentinelDefenseEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, split="train", days=30, orders_per_day=200, attacks_per_day=0.3, review_capacity=12,
                 max_wait=2, chargeback_delay=2, staffing="steady", attacker="adaptive", library=None):
        super().__init__()
        self.lib = library or load()
        self.split, self.days, self.n_good, self.lam = split, days, orders_per_day, attacks_per_day
        self.cap, self.max_wait, self.delay = review_capacity, max_wait, chargeback_delay
        self.attacker = attacker   # "adaptive" (campaign attacker only) or "probing" (plus a threshold-probing attacker)
        self.staffing = staffing   # "steady": always full capacity; "variable": capacity changes day to day (known each morning)
        self.traffic = self.lib["traffic"][split]
        camps = self.lib["attacks"][split]
        quiet = [o["risk"] for c in camps if c["level"] == 2 for o in c["orders"] if o["fraud"] and o["risk"] < 0.3]
        self.prober_risks = quiet or [0.05]
        self.kinds = sorted({c["kind"] for c in camps})
        self.camps = {(k, lvl): [c for c in camps if c["kind"] == k and c["level"] == lvl] for k in self.kinds for lvl in range(3)}
        self.accounts = sorted({o["account"] for o in self.traffic})
        self.by_account = {}
        for o in self.traffic:
            self.by_account.setdefault(o["account"], []).append(o)
        self.action_space = spaces.MultiDiscrete(NVEC)
        self.observation_space = spaces.Box(low=-1.0, high=5.0, shape=(OBS_DIM,), dtype=np.float32)
        self.typical_margin = R.MARGIN * float(np.mean([o["amount"] for o in self.traffic if not o["fraud"]]))

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        self.policy = dict(DEFAULT_POLICY)
        self.action = np.array([GRID[k].index(DEFAULT_POLICY[k]) if DEFAULT_POLICY[k] in GRID[k] else 0 for k in GRID_KEYS])
        self.churned = set()
        self.churn_seen = 0                  # churn is noticed a day later (no same-day label leak)
        self.staff = 1.0                     # today's review capacity as a share of normal (known in the morning)
        # staffing has its own random stream, so it never depends on what happened to today's orders
        self.staff_rng = np.random.default_rng(int(self.np_random.integers(2**31)))
        self.prober = ProbingAttacker(self.prober_risks, np.random.default_rng(int(self.np_random.integers(2**31)))) if self.attacker == "probing" else None
        self.queue = []                      # [order, day_held]
        self.pending_chargebacks = {}        # day -> ₹
        self.level = {k: 0 for k in self.kinds}
        self.weight = {k: 1.0 for k in self.kinds}
        self.last = {"near_ok": 0.0, "held_above": 0.0, "nd_ok": 0.0, "mix": np.zeros(3), "hist": np.zeros(5), "newdev": 0.0, "high": 0.0, "timeouts": 0,
                     "chargebacks": 0.0, "review_fraud": 0.0, "review_good": 0}
        self.history = []
        return self._obs(), {}

    def step(self, action):
        action = np.asarray(action, dtype=int)
        self.action = action
        return self.step_policy(policy_from_action(action))

    def step_policy(self, policy):
        """Run one day under an explicit policy (also used by baselines outside the 216-policy grid, e.g. block-all)."""
        self.policy = {**DEFAULT_POLICY, **policy}
        rng, led = self.np_random, R.ledger()
        self.churn_seen = len(self.churned)
        info = {"day": self.t, "policy": {k: self.policy[k] for k in GRID_KEYS}}

        # 1. yesterday's queue is worked first (orders held today wait at least until tomorrow)
        rev_fraud, rev_good = 0.0, 0
        cap = max(1, int(round(self.cap * self.staff)))
        reviews_done = min(cap, len(self.queue))
        for item in self.queue[:cap]:
            o = item[0]
            led["review_cost"] += R.REVIEW_COST
            if o["fraud"]:
                rev_fraud += o["amount"]
            else:
                led["revenue"] += R.MARGIN * o["amount"]
                rev_good += 1
        self.queue = self.queue[cap:]
        timeouts, kept = 0, []
        for o, held in self.queue:
            if self.t - held >= self.max_wait:     # waited too long: goes through
                timeouts += 1
                if o["fraud"]:
                    led["fraud_lost"] += o["amount"]
                else:
                    led["revenue"] += R.MARGIN * o["amount"]
                    led["timeout_friction"] += R.TIMEOUT_FRICTION
            else:
                kept.append([o, held])
        self.queue = kept

        # 2. today's orders: genuine traffic from customers who are still here, plus the attacker's campaigns
        # orders are drawn in proportion to how often customers really order (not one per account), excluding churned ones
        pool = self.traffic if not self.churned else [o for o in self.traffic if o["account"] not in self.churned]
        orders = [dict(pool[int(i)], campaign=None) for i in rng.integers(len(pool), size=self.n_good)] if pool else []
        n_camp = int(rng.poisson(self.lam))
        camps = []
        for _ in range(n_camp):
            w = np.array([self.weight[k] for k in self.kinds])
            k = self.kinds[int(rng.choice(len(self.kinds), p=w / w.sum()))]
            options_ = self.camps[(k, self.level[k])]
            c = options_[int(rng.integers(len(options_)))]
            camps.append({"kind": k, "level": self.level[k], "fraud_inr": 0.0, "caught_inr": 0.0})
            orders += [dict(o, campaign=len(camps) - 1) for o in c["orders"]]
        probe_orders = []
        if self.prober is not None:   # it only learned from its own outcomes, delivered a day late (see prober.py)
            for amount, risk, kind in self.prober.plan():
                po = {"risk": risk, "amount": amount, "new_device": True, "spend_ratio": 0.6, "fraud": True, "account": None,
                      "campaign": None, "probe_kind": kind}
                probe_orders.append(po)
            orders += probe_orders

        # 3. decide every order with today's policy
        mix, hist, newdev, high = np.zeros(3), np.zeros(5), 0, 0
        cap = min(self.policy["max_auto_amount"], self.policy["review_new_device_over"])
        near_ok = held_above = nd_ok = 0
        for o in orders:
            d = decide(o["risk"], o["amount"], o["new_device"], o["spend_ratio"], self.policy)
            o["_d"] = d
            if o["new_device"]:
                nd_ok += d == 0
                near_ok += d == 0 and 0.85 * cap <= o["amount"] <= cap
                held_above += d == 1 and cap < o["amount"] <= 1.3 * cap
            mix[d] += 1
            hist[min(4, int(o["risk"] * 5))] += 1
            newdev += o["new_device"]
            high += o["amount"] > 50_000
            if o["campaign"] is not None:
                c = camps[o["campaign"]]
                c["fraud_inr"] += o["amount"] if o["fraud"] else 0
                c["caught_inr"] += o["amount"] if (o["fraud"] and d > 0) else 0
            if d == 0:
                if o["fraud"]:
                    led["fraud_lost"] += o["amount"]
                    self.pending_chargebacks[self.t + self.delay] = self.pending_chargebacks.get(self.t + self.delay, 0) + o["amount"]
                else:
                    led["revenue"] += R.MARGIN * o["amount"]
            elif d == 1:
                self.queue.append([o, self.t])
            elif not o["fraud"] and o.get("account") and rng.random() < R.CHURN_PROB:
                self.churned.add(o["account"])
                led["churn_cost"] += R.CHURN_VALUE_DAYS * R.MARGIN * o["amount"]
        led["ageing_cost"] += R.AGEING_COST * len(self.queue)

        # 4. the attacker adapts to what got caught; chargebacks that arrive today become visible
        for c in camps:
            caught = c["caught_inr"] / c["fraud_inr"] if c["fraud_inr"] else 0
            if caught >= 0.5:
                self.level[c["kind"]] = min(2, self.level[c["kind"]] + 1)
                self.weight[c["kind"]] = max(0.25, self.weight[c["kind"]] * 0.7)
            elif caught < 0.2:
                self.weight[c["kind"]] = min(4.0, self.weight[c["kind"]] * 1.5)
        if self.prober is not None:
            self.prober.receive([(o["amount"], o["_d"], o["probe_kind"]) for o in probe_orders])
        n = max(len(orders), 1)
        self.last = {"near_ok": near_ok / max(nd_ok, 1), "held_above": held_above / 10, "nd_ok": nd_ok / 20, "mix": mix / n, "hist": hist / n, "newdev": newdev / n, "high": high / n, "timeouts": timeouts,
                     "chargebacks": self.pending_chargebacks.pop(self.t, 0.0), "review_fraud": rev_fraud, "review_good": rev_good}
        if self.staffing == "variable":   # staffing persists for a few days, then changes
            if self.staff_rng.random() > 0.7:
                self.staff = float(self.staff_rng.choice(STAFFING))
        r = R.reward(led)
        info.update(ledger={k: round(v, 2) for k, v in led.items()}, reward_inr=round(R.total(led), 2),
                    orders=len(orders), campaigns=[{k: c[k] for k in ("kind", "level")} | {"caught": round(c["caught_inr"] / c["fraud_inr"], 3) if c["fraud_inr"] else None} for c in camps],
                    fraud_inr=sum(o["amount"] for o in orders if o["fraud"]),
                    fraud_intercepted_inr=sum(c["caught_inr"] for c in camps) + sum(o["amount"] for o in orders if o["fraud"] and o["campaign"] is None and decide(o["risk"], o["amount"], o["new_device"], o["spend_ratio"], self.policy) > 0),
                    good_orders=sum(not o["fraud"] for o in orders), good_flagged=sum(1 for o in orders if not o["fraud"] and decide(o["risk"], o["amount"], o["new_device"], o["spend_ratio"], self.policy) > 0),
                    reviews_done=reviews_done, held_today=int(mix[1]), queue=len(self.queue), churned=len(self.churned), timeouts=timeouts,
                    attacker_levels=dict(self.level),
                    prober={"orders": len(probe_orders), "stolen_inr": round(sum(o["amount"] for o in probe_orders if o["_d"] == 0), 2),
                            "volume": self.prober.volume, "estimate_lo": round(self.prober.lo, 2)} if self.prober is not None else None)
        self.history.append(info)
        self.t += 1
        terminated = self.t >= self.days
        return self._obs(), float(r), terminated, False, info

    # ------------------------------------------------------------------ observation: only what the defender knows
    def _obs(self):
        p, L = self.policy, self.last
        o = np.concatenate([
            [p["review_threshold"], p["block_threshold"], p["max_auto_amount"] / 250_000, p["review_new_device_over"] / 170_000,
             p["review_spend_multiple"] / 4],
            L["mix"], L["hist"], [L["newdev"], L["high"]],
            [len(self.queue) / (3 * self.cap), L["timeouts"] / self.cap,
             math.log1p(L["chargebacks"]) / 15, math.log1p(L["review_fraud"]) / 15, L["review_good"] / self.cap,
             1 - self.churn_seen / max(len(self.accounts), 1), self.t / self.days, self.staff / 2,
             L["near_ok"], L["held_above"], L["nd_ok"]],
        ])
        return np.clip(o, -1.0, 5.0).astype(np.float32)
