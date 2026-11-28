"""The merchant's money, per simulated day (window). All amounts in rupees, from the twin's own orders.

reward = revenue - fraud_lost - review_cost - ageing_cost - timeout_friction - churn_cost, then divided by SCALE.

* revenue           MARGIN x value of genuine orders that go through (approved now, or cleared in review)
* fraud_lost        full value of fraudulent orders that go through (approved, or timed out of the review queue)
* review_cost       REVIEW_COST per order a person actually reviews (the drill's ₹336)
* ageing_cost       AGEING_COST per order still waiting in the review queue at the end of the day
* timeout_friction  extra cost when a held genuine order times out (a frustrated customer)
* churn_cost        a blocked genuine customer may leave: their expected future margin is lost

Fraud that is blocked or found in review costs nothing: that is the benefit, counted as money not lost (counting it
again as a bonus would double-count). The per-day ledger is returned in `info` and the tests check that the reward is
exactly this sum.
"""
from __future__ import annotations

from app.drill import REVIEW_COST_INR

MARGIN = 0.20                 # merchant margin on a genuine order
REVIEW_COST = REVIEW_COST_INR  # ₹336 per manual review (analyst time plus checkout friction), as in the drill
AGEING_COST = 50.0            # ₹ per held order per day it waits
TIMEOUT_FRICTION = 200.0      # ₹ when a held genuine order times out and goes through late
CHURN_PROB = 0.5              # chance a wrongly blocked genuine customer stops buying
CHURN_VALUE_DAYS = 10         # expected future days of that customer's margin
SCALE = 1e5                   # reward = rupees / 1e5, so typical rewards are of order 1


def ledger():
    return {"revenue": 0.0, "fraud_lost": 0.0, "review_cost": 0.0, "ageing_cost": 0.0,
            "timeout_friction": 0.0, "churn_cost": 0.0}


def total(led):
    return (led["revenue"] - led["fraud_lost"] - led["review_cost"] - led["ageing_cost"]
            - led["timeout_friction"] - led["churn_cost"])


def reward(led):
    return total(led) / SCALE
