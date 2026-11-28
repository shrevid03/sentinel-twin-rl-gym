"""Train a PPO defender (Stable-Baselines3) on the training split.

    python -m rl_gym.train --steps 300000 --seeds 0 1 2

Saves rl_gym/models/ppo_seed{n}.zip (+ VecNormalize stats) and evals/learning_curve.json (mean evaluation reward on
fixed training-split validation seeds during training). The test split is never touched here.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize

from .environment import SentinelDefenseEnv
from .library import load

MODELS = Path(__file__).resolve().parent / "models"
EVALS = Path(__file__).resolve().parent.parent / "evals"
VALID_SEEDS = list(range(900, 910))   # training split, separate from the training rollouts' seeds


def evaluate_model(model, vecnorm, split, seeds, lib, staffing="steady", attacker="adaptive"):
    env = SentinelDefenseEnv(split=split, library=lib, staffing=staffing, attacker=attacker)
    totals = []
    for s in seeds:
        obs, _ = env.reset(seed=s)
        done, tot = False, 0.0
        while not done:
            o = vecnorm.normalize_obs(obs[None]) if vecnorm is not None else obs[None]
            a, _ = model.predict(o, deterministic=True)
            obs, r, done, _, info = env.step(a[0])
            tot += info["reward_inr"]
        totals.append(tot)
    return float(np.mean(totals))


class Curve(BaseCallback):
    def __init__(self, every, lib, out, staffing, attacker):
        super().__init__()
        self.every, self.lib, self.out, self.next, self.staffing, self.attacker = every, lib, out, 0, staffing, attacker

    def _on_step(self):
        if self.num_timesteps >= self.next:
            self.next += self.every
            r = evaluate_model(self.model, self.model.get_env(), "train", VALID_SEEDS, self.lib, self.staffing, self.attacker)
            self.out.append({"timesteps": int(self.num_timesteps), "val_reward_inr": round(r, 2)})
        return True


def model_name(staffing, attacker, seed):
    return f"ppo_{staffing}_seed{seed}" if attacker == "adaptive" else f"ppo_{staffing}_{attacker}_seed{seed}"


def train(steps=300_000, seed=0, n_envs=8, lib=None, staffing="steady", attacker="adaptive"):
    lib = lib or load()
    venv = make_vec_env(lambda: SentinelDefenseEnv(split="train", library=lib, staffing=staffing, attacker=attacker), n_envs=n_envs, seed=seed)
    venv = VecNormalize(venv, norm_obs=True, norm_reward=True, gamma=0.99)
    model = PPO("MlpPolicy", venv, n_steps=240, batch_size=480, n_epochs=10, gamma=0.99, gae_lambda=0.95,
                learning_rate=3e-4, ent_coef=0.01, clip_range=0.2, policy_kwargs={"net_arch": [64, 64]}, seed=seed, verbose=0)
    curve = []
    t0 = time.time()
    model.learn(total_timesteps=steps, callback=Curve(max(steps // 20, 1), lib, curve, staffing, attacker))
    venv.training = False
    MODELS.mkdir(parents=True, exist_ok=True)
    model.save(MODELS / model_name(staffing, attacker, seed))
    venv.save(MODELS / f"{model_name(staffing, attacker, seed)}_vecnorm.pkl")
    return {"staffing": staffing, "attacker": attacker, "seed": seed, "steps": steps, "seconds": round(time.time() - t0, 1), "curve": curve}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=300_000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--configs", nargs="+", default=["steady:adaptive", "variable:adaptive", "steady:probing"],
                    help="staffing:attacker pairs")
    args = ap.parse_args()
    lib = load()
    runs = [train(args.steps, s, lib=lib, staffing=c.split(':')[0], attacker=c.split(':')[1]) for c in args.configs for s in args.seeds]
    for r in runs:
        print(f"{r['staffing']}/{r['attacker']} seed {r['seed']}: {r['steps']} steps in {r['seconds']}s; final validation reward Rs {r['curve'][-1]['val_reward_inr']:,.0f}")
    EVALS.mkdir(exist_ok=True)
    (EVALS / "learning_curve.json").write_text(json.dumps(runs, indent=1))
