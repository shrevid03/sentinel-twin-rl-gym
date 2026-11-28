"""Build the order library the environment replays: everything scored once by the real Sentinel Twin engine.

* genuine (and background) traffic: live ticks of the seeded twin, split into train / test halves by account;
* attack campaigns: the red team's own playbooks (app/redteam.py) at three evasion levels, many seeds each, with
  separate seeds for training and testing, and two tactics held out of training entirely.

    python -m rl_gym.library            # writes rl_gym/cache/library.json (a few minutes)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.drill import ADAPT, PROBES  # noqa: E402
from app.money import K  # noqa: E402
from app.redteam import run_attack  # noqa: E402
from app.twin import Twin  # noqa: E402

CACHE = Path(__file__).resolve().parent / "cache" / "library.json"
KINDS = [k for k, _ in PROBES]
HELD_OUT_KINDS = ["synthetic_identity", "mule_fanout"]   # never seen in training: tests generalisation
TRAIN_SEEDS, TEST_SEEDS = list(range(100, 110)), list(range(200, 206))
# level 0: the standard playbook; 1: the red team's own adaptation; 2: a quieter, more evasive variant
EVASIVE = {
    "fraud_ring": {"size": 3, "shared_devices": 1, "amount": 35 * K, "age_days": 300},
    "card_testing": {"probes": 3, "final_amount": 60 * K},
    "account_takeover": {"amount": 120 * K, "foreign": False},
    "synthetic_identity": {"warmup_orders": 10, "bust_amount": 150 * K},
    "device_farm_evasion": {"size": 3, "amount": 40 * K},
    "layering_cycle": {"size": 12, "amount": 50 * K},
    "mule_fanout": {"mules": 3, "amount": 50 * K, "new_hub": True},
    "collusion_ring": {"buyers": 3, "amount": 50 * K, "fresh_sellers": True},
}
LEVELS = [{k: p for k, p in PROBES}, ADAPT, EVASIVE]


def _slim(o, **extra):
    return {"risk": round(float(o["risk"]), 4), "amount": round(float(o["amount"]), 2),
            "new_device": bool(o.get("new_device", False)), "spend_ratio": round(float(o.get("spend_ratio", 0) or 0), 3),
            "fraud": bool(o["fraud"]), "account": o.get("account"), **extra}


def build(n_traffic=3000, seed=3, epochs=120, out=CACHE, log=print):
    t0 = time.time()
    twin = Twin(seed=seed)
    twin.train(epochs)
    f = twin.fork()
    n0 = len(f.orders)
    while len(f.orders) - n0 < n_traffic:
        f.tick(50, fraud_rate=0.02)
    traffic = [_slim(o) for o in f.orders[n0:] if o.get("risk") is not None]
    accounts = sorted({o["account"] for o in traffic})
    test_accounts = set(accounts[1::2])
    split = {"train": [o for o in traffic if o["account"] not in test_accounts],
             "test": [o for o in traffic if o["account"] in test_accounts]}
    log(f"traffic: {len(traffic)} orders ({sum(o['fraud'] for o in traffic)} background fraud) in {time.time() - t0:.0f}s")
    attacks = {"train": [], "test": []}
    for part, seeds in (("train", TRAIN_SEEDS), ("test", TEST_SEEDS)):
        for kind in KINDS:
            if part == "train" and kind in HELD_OUT_KINDS:
                continue
            for lvl, params in enumerate(LEVELS):
                for s in seeds:
                    r = run_attack(twin, kind, params.get(kind, {}), seed=s * 10 + lvl)
                    attacks[part].append({"kind": kind, "level": lvl, "seed": s,
                                          "orders": [_slim(o) for o in r["orders"] if o.get("risk") is not None]})
        log(f"attacks ({part}): {len(attacks[part])} campaigns in {time.time() - t0:.0f}s")
    lib = {"meta": {"seed": seed, "epochs": epochs, "model_version": twin.model_version, "kinds": KINDS,
                    "held_out_kinds": HELD_OUT_KINDS, "levels": 3, "built_s": round(time.time() - t0, 1)},
           "traffic": split, "attacks": attacks}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(lib))
    log(f"saved {out} ({out.stat().st_size // 1024} KB)")
    return lib


def load(path=CACHE):
    if not path.exists():
        build(out=path)
    return json.loads(path.read_text())


if __name__ == "__main__":
    build()
