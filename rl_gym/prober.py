"""A threshold-probing attacker (attacker="probing").

It learns the defender's effective approval cap for new-device orders: the auto-approve limit and the new-device
review limit, whichever is lower. It learns this only from its OWN orders' outcomes (approved / held / blocked),
delivered a day late, exactly as a fraudster sees what went through. It never reads the policy.

Behaviour (fixed before any agent was trained against it):
* explore: a geometric ladder of small orders until something is held, then binary search between the highest
  approved amount (lo) and the lowest held one (hi), with one probe per day;
* exploit: `volume` orders at 97% of lo; volume doubles (up to 12 a day) while everything goes through and halves when
  an exploit order is held or blocked;
* re-target: if an order at or below lo is held, the limit has moved (or the risk check caught it); it restarts the
  search below that amount.
Order amounts are capped at the ₹1 lakh UPI transaction limit (added after the first evaluation showed the
probe ladder growing without bound against approve-all, the only policy with no amount limit; no grid policy,
PPO or the default rules can reach that cap). Its orders reuse risk scores of the quietest real attack variants (level 2, risk below 0.3) from the library, on new
devices with ordinary spend ratios.
"""
from __future__ import annotations

import numpy as np


class ProbingAttacker:
    START, LADDER, MAX_VOLUME = 5_000.0, 1.6, 12
    MAX_AMOUNT = 100_000.0   # one order never exceeds the ₹1 lakh UPI transaction limit

    def __init__(self, risks, rng):
        self.risks = np.asarray(risks, dtype=float)
        self.rng = rng                      # its own random stream
        self.lo, self.hi, self.volume = 0.0, None, 2
        self.inbox = []                     # yesterday's outcomes: [(amount, decision, kind)]

    def receive(self, outcomes):
        self.inbox = list(outcomes)

    def _learn(self):
        exploit_ok = exploit_bad = 0
        for amount, decision, kind in self.inbox:
            if decision == 0:
                self.lo = max(self.lo, amount)
                if self.hi is not None and amount >= self.hi:
                    self.hi = None
                exploit_ok += kind == "exploit"
            else:
                if amount <= self.lo:          # the limit moved down, or the risk check caught it: search again below
                    self.lo, self.hi = amount * 0.6, amount
                else:
                    self.hi = amount if self.hi is None else min(self.hi, amount)
                exploit_bad += kind == "exploit"
        if exploit_bad:
            self.volume = max(1, self.volume // 2)
        elif exploit_ok:
            self.volume = min(self.MAX_VOLUME, self.volume * 2)
        self.inbox = []

    def plan(self):
        """Today's orders: [(amount, risk, kind)] with kind in {"probe", "exploit"}."""
        self._learn()
        out = []
        if self.hi is None:                     # still climbing: probe above the highest approved amount
            out.append((max(self.START, self.lo * self.LADDER), "probe"))
        elif self.hi - self.lo > 0.05 * self.hi:  # bracketed: binary search
            out.append(((self.lo + self.hi) / 2, "probe"))
        if self.lo > 0:
            out += [(0.97 * self.lo, "exploit")] * self.volume
        return [(round(min(a, self.MAX_AMOUNT), 2), float(self.rng.choice(self.risks)), k) for a, k in out]
