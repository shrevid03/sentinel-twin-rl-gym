"""Evaluate every defender on episodes no agent trained or tuned on, and write evals/rl_results.md.

Two held-out settings, 30 episodes each:
* "held-out seeds":   the training split (same customers, same tactics), new random seeds;
* "held-out tactics": the test split: other customers, other attack seeds, and two tactics never seen in training.

    python -m rl_gym.evaluate
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .baselines import (APPROVE_ALL, BLOCK_ALL, REVIEW_ALL, adaptive_heuristic, best_fixed_policy, evaluate, fixed,
                        random_agent, run_episode)
from .environment import GRID_KEYS, SentinelDefenseEnv
from .library import load
from .train import EVALS, MODELS, model_name

from app.twin import DEFAULT_POLICY

SETTINGS = {"held-out seeds": ("train", range(2000, 2030)), "held-out tactics": ("test", range(3000, 3030))}


CONFIGS = [("steady", "adaptive"), ("variable", "adaptive"), ("steady", "probing")]


def ppo_agent(seed, staffing="steady", attacker="adaptive"):
    from stable_baselines3 import PPO
    import pickle
    model = PPO.load(MODELS / model_name(staffing, attacker, seed))
    with open(MODELS / f"{model_name(staffing, attacker, seed)}_vecnorm.pkl", "rb") as f:   # VecNormalize statistics from training
        stats = pickle.load(f)

    def act(obs, env):
        a, _ = model.predict(stats.normalize_obs(obs[None]), deterministic=True)
        return ("action", a[0])
    return act


def paired(a, b, env, seeds):
    """Per-episode difference a - b on the same seeds (the fairest comparison), with a 95% CI."""
    d = np.array([run_episode(a, env, s)[0]["reward_inr"] - run_episode(b, env, s)[0]["reward_inr"] for s in seeds])
    return {"mean": float(d.mean()), "ci95": float(1.96 * d.std(ddof=1) / np.sqrt(len(d))), "a_better": int((d > 0).sum()), "n": len(d)}


def staffing_oracle(lib, seeds=range(0, 10)):
    """A separate best grid policy for each staffing level (coordinate search, tuned on training seeds)."""
    import itertools
    from app.drill import GRID
    env = SentinelDefenseEnv(split="train", library=lib, staffing="variable")
    best, _ = best_fixed_policy(env=env)
    per = {lvl: best for lvl in (0.25, 1.0, 1.75)}
    agent = lambda obs, e: ("policy", per[e.staff])  # noqa: E731
    for _ in range(2):
        for lvl in per:
            bp, br = per[lvl], -1e18
            for combo in itertools.product(*GRID.values()):
                per[lvl] = {**DEFAULT_POLICY, **dict(zip(GRID_KEYS, combo))}
                r = np.mean([run_episode(agent, env, s)[0]["reward_inr"] for s in seeds])
                if r > br:
                    bp, br = per[lvl], r
            per[lvl] = bp
    return agent


def main(ppo_seeds=(0, 1, 2)):
    lib = load()
    out = {}
    for staffing, attacker in CONFIGS:
        key = f"{staffing} staffing, {attacker} attacker"
        mk = lambda split: SentinelDefenseEnv(split=split, library=lib, staffing=staffing, attacker=attacker)  # noqa: E731
        best, _ = best_fixed_policy(env=mk("train"))
        agents = {"random": random_agent, "approve-all": fixed(APPROVE_ALL), "block-all": fixed(BLOCK_ALL),
                  "review-all": fixed(REVIEW_ALL), "static rules (app default)": fixed(DEFAULT_POLICY),
                  "best fixed policy (216-grid, tuned on train)": fixed(best), "adaptive heuristic": adaptive_heuristic}
        if staffing == "variable":
            agents["staffing-aware oracle (grid per staffing level)"] = staffing_oracle(lib)
        ppos = {f"PPO seed {s}": ppo_agent(s, staffing, attacker) for s in ppo_seeds if (MODELS / f"{model_name(staffing, attacker, s)}.zip").exists()}
        agents.update(ppos)
        res = {}
        for name, (split, seeds) in SETTINGS.items():
            env = mk(split)
            res[name] = {"agents": {a: evaluate(f, split=split, seeds=seeds, env=env)[0] for a, f in agents.items()}}
            if ppos:
                res[name]["ppo_minus_best_fixed"] = {k: paired(p, fixed(best), env, seeds) for k, p in ppos.items()}
        out[key] = {"staffing": staffing, "attacker": attacker, "best_fixed_policy": {k: best[k] for k in GRID_KEYS}, "results": res,
                    "behaviour": behaviour(next(iter(ppos.values())), best, lib, staffing, attacker) if ppos else {}}
    (EVALS / "rl_results.json").write_text(json.dumps(out, indent=1))
    plot_curves()
    return out


def behaviour(ppo, best, lib, staffing, attacker="adaptive"):
    """What the learned policy does: its review threshold and auto-approve limit by staffing level and queue size,
    plus JSONL rollouts (PPO and the best fixed policy) on held-out tactics for inspection."""
    env = SentinelDefenseEnv(split="test", library=lib, staffing=staffing, attacker=attacker)
    roll = EVALS / "rollouts"
    roll.mkdir(parents=True, exist_ok=True)
    rows = []
    for tag, agent in (("ppo", ppo), ("best_fixed", fixed(best))):
        with open(roll / f"{staffing}_{attacker}_{tag}_test.jsonl", "w") as f:
            for s in range(3000, 3010):
                obs, _ = env.reset(seed=s)
                done = False
                while not done:
                    staff = env.staff
                    kind, x = agent(obs, env)
                    obs, r, done, _, info = env.step(x) if kind == "action" else env.step_policy(x)
                    rec = {k: info[k] for k in ("day", "policy", "reward_inr", "ledger", "campaigns", "queue", "timeouts", "attacker_levels", "prober")}
                    rec["staffing_today"] = staff
                    f.write(json.dumps(rec) + "\n")
                    stolen = (info.get("prober") or {}).get("stolen_inr", 0.0)
                    rows.append((tag == "ppo", staff, info["policy"]["review_threshold"], info["policy"]["max_auto_amount"],
                                 info["policy"]["review_new_device_over"], stolen))
    a = np.array(rows, dtype=float)
    ppo_rows, fix_rows = a[a[:, 0] == 1], a[a[:, 0] == 0]
    by = {}
    for lvl in sorted(set(ppo_rows[:, 1])):
        m = ppo_rows[:, 1] == lvl
        by[str(lvl)] = {"days": int(m.sum()), "mean_review_threshold": round(float(ppo_rows[m, 2].mean()), 3),
                        "mean_auto_approve_limit": round(float(ppo_rows[m, 3].mean())), "mean_new_device_limit": round(float(ppo_rows[m, 4].mean()))}
    out = {"by_staffing_level": by, "distinct_policies_used": int(len({tuple(r[2:5]) for r in ppo_rows}))}
    if attacker == "probing":
        cap_changes = int(np.sum(np.diff(np.minimum(ppo_rows[:, 3], ppo_rows[:, 4])) != 0))
        out["prober"] = {"stolen_per_episode_ppo": round(float(ppo_rows[:, 5].sum() / 10)),
                         "stolen_per_episode_best_fixed": round(float(fix_rows[:, 5].sum() / 10)),
                         "ppo_cap_changes_per_episode": round(cap_changes / 10, 1),
                         "ppo_new_device_limits_used": sorted({int(x) for x in ppo_rows[:, 4]})}
    return out


def plot_curves():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .train import VALID_SEEDS
    path = EVALS / "learning_curve.json"
    if not path.exists():
        return
    runs = json.loads(path.read_text())
    lib = load()
    fig, axes = plt.subplots(1, len(CONFIGS), figsize=(16, 4))
    for ax, (staffing, attacker) in zip(axes, CONFIGS):
        env = SentinelDefenseEnv(split="train", library=lib, staffing=staffing, attacker=attacker)
        best, _ = best_fixed_policy(env=env)
        for r in [r for r in runs if r.get("staffing") == staffing and r.get("attacker", "adaptive") == attacker]:
            ax.plot([c["timesteps"] for c in r["curve"]], [c["val_reward_inr"] / 1e5 for c in r["curve"]], label=f"PPO seed {r['seed']}")
        for (name, ag), style in zip((("best fixed policy", fixed(best)), ("static rules", fixed(DEFAULT_POLICY))), ("--", ":")):
            v = np.mean([run_episode(ag, env, s)[0]["reward_inr"] for s in VALID_SEEDS])
            ax.axhline(v / 1e5, ls=style, color="k", label=name)
        ax.set_title(f"{staffing} staffing, {attacker} attacker")
        ax.set_xlabel("training steps (days)")
        ax.set_ylabel("validation reward / 30 days (₹ lakh)")
        ax.legend(fontsize=7)
    fig.suptitle("Sentinel RL Gym: PPO learning curves (training split, validation seeds)")
    fig.tight_layout()
    fig.savefig(EVALS / "learning_curve.png", dpi=150)


if __name__ == "__main__":
    o = main()
    for key, blk in o.items():
        for setting, res in blk["results"].items():
            print(f"== {key}, {setting}")
            for a, m in res["agents"].items():
                print(f"  {a:46s} Rs {m['reward_inr']['mean']:>12,.0f} +/- {m['reward_inr']['ci95']:>9,.0f}")
            for k, d in res.get("ppo_minus_best_fixed", {}).items():
                print(f"  paired {k} - best fixed: Rs {d['mean']:>10,.0f} +/- {d['ci95']:>8,.0f} (better in {d['a_better']}/{d['n']})")
        print("  behaviour:", json.dumps(blk["behaviour"]))
