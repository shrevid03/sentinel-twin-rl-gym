# Sentinel RL Gym: results

A sequential fraud-defence environment built on the Sentinel Twin, a PPO defender (Stable-Baselines3), and a benchmark against seven baselines on episodes no agent trained or was tuned on. Every number below comes from `python -m rl_gym.evaluate` (`evals/rl_results.json`); rewards are rupees of merchant profit per 30-day episode (₹ L = lakh), mean ± 95% CI over 30 episodes.

## The environment in one paragraph

One step is one day. The defender picks the day's policy from the defense drill's own 216-policy grid (review threshold × block threshold × auto-approve limit × new-device limit × spend-jump rule). About 200 genuine orders a day arrive (about ₹10 lakh of sales), plus attack campaigns from the red team's eight real playbooks (about 0.3 campaigns a day). Every order was scored once by the shipped engine (GAT + known-fraud-neighbour signal + rules) and is replayed, so the environment runs at about 5,800 steps a second without approximating the engine. Consequences carry forward: a review queue with 12 reviews a day (held orders that wait two days time out and go through, fraud included), chargebacks that reveal missed fraud two days later, genuine customers who may leave after a wrong block, and an attacker that moves a tactic to a quieter variant after it gets caught and uses tactics that worked more often. The observation holds only what a real defender knows that morning; a test flips today's fraud labels and checks the observation does not change.

Reward = 20% margin on genuine orders that go through − fraud that goes through − ₹336 per manual review − ₹50 per order waiting a day − ₹200 per genuine order that times out − churned customers' expected margin. Fraud that is blocked or found in review is the benefit (money not lost); it is not counted twice. A test checks reward = this rupee ledger exactly.

Two settings: **steady** reviewer staffing, and **variable** staffing (some days short-staffed at 25% capacity, some extra-staffed at 175%, known each morning), added to give adaptation something to exploit.

## Steady staffing

Best fixed policy (tuned on training seeds): `{"review_threshold": 0.3, "block_threshold": 0.75, "max_auto_amount": 50400.0, "review_new_device_over": 25200.0, "review_spend_multiple": 0}`

### held-out seeds

| Defender | Reward (₹ lakh, 30 days) | Fraud lost | Fraud recall (₹) | Good orders flagged | Review rate |
|---|---|---|---|---|---|
| random | 54.78 ± 0.74 | 3.79 | 0.938 | 0.047 | 0.051 |
| approve-all | -1.30 ± 2.33 | 62.35 | 0.000 | 0.000 | 0.000 |
| block-all | -22.96 ± 1.02 | 0.00 | 1.000 | 1.000 | 0.000 |
| review-all | -12.53 ± 1.69 | 52.01 | 1.000 | 1.000 | 1.000 |
| static rules (app default) | 47.85 ± 0.96 | 12.39 | 0.788 | 0.003 | 0.004 |
| best fixed policy (216-grid, tuned on train) | 59.17 ± 0.48 | 0.27 | 0.995 | 0.028 | 0.033 |
| adaptive heuristic | 57.80 ± 0.57 | 1.45 | 0.975 | 0.031 | 0.035 |
| PPO seed 0 | 58.85 ± 0.49 | 0.63 | 0.989 | 0.026 | 0.031 |
| PPO seed 1 | 58.97 ± 0.48 | 0.60 | 0.990 | 0.024 | 0.029 |
| PPO seed 2 | 58.89 ± 0.52 | 0.44 | 0.992 | 0.032 | 0.037 |

Paired difference, PPO minus best fixed policy on the same 30 episodes:

- PPO seed 0: ₹-32,474 ± 11,297 (PPO better in 5 of 30)
- PPO seed 1: ₹-20,417 ± 8,154 (PPO better in 6 of 30)
- PPO seed 2: ₹-28,222 ± 13,640 (PPO better in 0 of 30)

### held-out tactics

| Defender | Reward (₹ lakh, 30 days) | Fraud lost | Fraud recall (₹) | Good orders flagged | Review rate |
|---|---|---|---|---|---|
| random | 56.55 ± 0.49 | 2.62 | 0.952 | 0.048 | 0.048 |
| approve-all | 3.12 ± 2.18 | 58.18 | 0.000 | 0.000 | 0.000 |
| block-all | -23.24 ± 1.07 | 0.00 | 1.000 | 1.000 | 0.000 |
| review-all | -8.52 ± 1.62 | 48.26 | 1.000 | 1.000 | 1.000 |
| static rules (app default) | 54.62 ± 0.72 | 5.91 | 0.891 | 0.008 | 0.008 |
| best fixed policy (216-grid, tuned on train) | 58.64 ± 0.44 | 1.29 | 0.976 | 0.030 | 0.030 |
| adaptive heuristic | 57.58 ± 0.49 | 2.11 | 0.961 | 0.032 | 0.032 |
| PPO seed 0 | 58.66 ± 0.45 | 1.24 | 0.977 | 0.028 | 0.028 |
| PPO seed 1 | 58.68 ± 0.42 | 1.32 | 0.976 | 0.028 | 0.029 |
| PPO seed 2 | 58.58 ± 0.45 | 1.23 | 0.978 | 0.034 | 0.034 |

Paired difference, PPO minus best fixed policy on the same 30 episodes:

- PPO seed 0: ₹1,935 ± 15,277 (PPO better in 18 of 30)
- PPO seed 1: ₹4,710 ± 9,233 (PPO better in 18 of 30)
- PPO seed 2: ₹-5,986 ± 9,589 (PPO better in 4 of 30)

What PPO does (held-out tactics, 10 episodes): 10 distinct policies used.

- staffing 100%: 300 days, mean review threshold 0.376, auto-approve limit ₹41,944, new-device limit ₹17,920

## Variable staffing

Best fixed policy (tuned on training seeds): `{"review_threshold": 0.4, "block_threshold": 0.75, "max_auto_amount": 50400.0, "review_new_device_over": 25200.0, "review_spend_multiple": 0}`

### held-out seeds

| Defender | Reward (₹ lakh, 30 days) | Fraud lost | Fraud recall (₹) | Good orders flagged | Review rate |
|---|---|---|---|---|---|
| random | 53.08 ± 0.80 | 5.39 | 0.934 | 0.050 | 0.053 |
| approve-all | -1.30 ± 2.33 | 62.35 | 0.000 | 0.000 | 0.000 |
| block-all | -22.96 ± 1.02 | 0.00 | 1.000 | 1.000 | 0.000 |
| review-all | -12.52 ± 1.77 | 51.97 | 1.000 | 1.000 | 1.000 |
| static rules (app default) | 47.85 ± 0.96 | 12.39 | 0.788 | 0.003 | 0.004 |
| best fixed policy (216-grid, tuned on train) | 58.89 ± 0.53 | 1.12 | 0.981 | 0.006 | 0.011 |
| adaptive heuristic | 56.36 ± 0.69 | 2.85 | 0.975 | 0.030 | 0.035 |
| PPO seed 0 | 58.61 ± 0.53 | 1.12 | 0.984 | 0.017 | 0.022 |
| PPO seed 1 | 58.80 ± 0.56 | 1.12 | 0.982 | 0.011 | 0.016 |
| PPO seed 2 | 58.74 ± 0.52 | 1.04 | 0.985 | 0.015 | 0.021 |

Paired difference, PPO minus best fixed policy on the same 30 episodes:

- PPO seed 0: ₹-28,762 ± 16,230 (PPO better in 3 of 30)
- PPO seed 1: ₹-9,859 ± 11,737 (PPO better in 5 of 30)
- PPO seed 2: ₹-15,006 ± 18,022 (PPO better in 4 of 30)

### held-out tactics

| Defender | Reward (₹ lakh, 30 days) | Fraud lost | Fraud recall (₹) | Good orders flagged | Review rate |
|---|---|---|---|---|---|
| random | 55.55 ± 0.68 | 3.62 | 0.955 | 0.047 | 0.047 |
| approve-all | 3.12 ± 2.18 | 58.18 | 0.000 | 0.000 | 0.000 |
| block-all | -23.24 ± 1.07 | 0.00 | 1.000 | 1.000 | 0.000 |
| review-all | -8.46 ± 1.58 | 48.22 | 1.000 | 1.000 | 1.000 |
| static rules (app default) | 54.61 ± 0.72 | 5.91 | 0.891 | 0.008 | 0.008 |
| best fixed policy (216-grid, tuned on train) | 58.79 ± 0.45 | 1.57 | 0.974 | 0.013 | 0.014 |
| adaptive heuristic | 56.47 ± 0.65 | 3.15 | 0.961 | 0.031 | 0.032 |
| PPO seed 0 | 58.59 ± 0.48 | 1.60 | 0.975 | 0.019 | 0.020 |
| PPO seed 1 | 58.63 ± 0.46 | 1.63 | 0.974 | 0.016 | 0.017 |
| PPO seed 2 | 58.44 ± 0.51 | 1.72 | 0.975 | 0.018 | 0.019 |

Paired difference, PPO minus best fixed policy on the same 30 episodes:

- PPO seed 0: ₹-20,470 ± 11,548 (PPO better in 4 of 30)
- PPO seed 1: ₹-15,697 ± 14,285 (PPO better in 2 of 30)
- PPO seed 2: ₹-35,277 ± 25,248 (PPO better in 4 of 30)

What PPO does (held-out tactics, 10 episodes): 7 distinct policies used.

- staffing 25%: 96 days, mean review threshold 0.397, auto-approve limit ₹50,400, new-device limit ₹25,200
- staffing 100%: 116 days, mean review threshold 0.393, auto-approve limit ₹48,517, new-device limit ₹24,331
- staffing 175%: 88 days, mean review threshold 0.374, auto-approve limit ₹40,091, new-device limit ₹13,602

![Learning curves](learning_curve.png)

## What the results say

1. **The gym is not gameable by the obvious tricks.** Approve-all, block-all and review-all all lose heavily (block-all loses customers to churn; review-all overflows the queue and fraud times out into approval). The app's default rules are the weakest sensible policy; the best fixed policy from the 216-grid is strongest.
2. **PPO learns a strong policy from scratch:** in every setting it beats the app's default rules (by about ₹4–11 lakh per 30 days), the hand-written adaptive heuristic and the random policy, and it generalises to the two attack tactics it never saw in training.
3. **PPO does not beat the best fixed policy.** It is within about 0.2–0.6% of it, statistically tied on held-out tactics in steady staffing and slightly but significantly below elsewhere. Under variable staffing it adapts in a sensible direction (stricter, lower limits on extra-staffed days; looser on short-staffed days), but that does not pay here.
4. **Why:** in this environment the optimal policy is close to stationary. A strict fixed policy already intercepts about 98% of attack rupees; the attacker's quieter variants still score high on the graph signal; and daily review volume (about 3% of orders) rarely saturates the queue. We checked this directly: a staffing-aware 'oracle' (a separate best grid policy tuned for each staffing level) also does not beat the single best fixed policy (−₹10k ± 18k on held-out seeds, −₹49k ± 20k on held-out tactics, where it overfits). So the right conclusion is that adaptation has little value in this environment, not that PPO failed to find it.
5. **Training is cheap and stable:** 300,000 days (10,000 episodes) take about 90 seconds per seed on a laptop CPU; three seeds converge to within about ₹10k of each other.

## Limitations and next steps

- Orders are replayed from a library scored once by the engine; the graph itself does not change when the defender blocks accounts, and attack variants are a fixed ladder (three evasion levels), not generated on the fly.
- The attacker adapts per tactic but does not probe the defender's thresholds directly (for example pricing orders just under the auto-approve limit). That is the most promising next scenario: it makes any fixed policy exploitable, which is where a learned, adaptive defender should earn its keep.
- Costs (margin, review cost, churn) are stated assumptions in `rl_gym/reward.py`; results are reported in their rupee terms.
- PPO uses default-ish hyperparameters (64×64 MLP, 300k steps); a longer search was not run because the oracle check shows little headroom.

## Reproduce

```
pip install -r requirements.txt -r requirements-rl.txt
python -m rl_gym.library      # score the order library once with the real engine (~5 min)
python -m rl_gym.train        # PPO: steady and variable staffing, 3 seeds each (~9 min)
python -m rl_gym.evaluate     # this report's numbers, learning_curve.png, rollouts/*.jsonl
pytest tests/test_rl_environment.py
```
