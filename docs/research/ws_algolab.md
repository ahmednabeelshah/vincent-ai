# ws_algolab: training algorithm head-to-head at equal compute

Code: `vincent/training/algolab/{core,preference,rl,continual,data_order,stats,...}.py`. Tests: `tests/test_ws_algolab.py` (33 pass). Experiment: `experiments/ws_algolab.py`. Raw results: `docs/results/ws_algolab.json`.

One 81k-parameter transformer (d=64, 2 layers, 4 heads) on verifiable arithmetic. Every arm in a part gets the same data, the same number of updates and the same seeds (0, 1, 2). Test prompts are disjoint from train prompts (asserted). Numbers are mean and sample std over 3 seeds; `p` is a paired t-test against the stated baseline, with no multiple-comparison correction. With n=3, a p below 0.05 is weak evidence.

## Methods and the objective each optimises

- **SFT** (chosen only): `-log pi(y_w | x)`.
- **DPO**: `-log sigmoid(beta [ (log pi(y_w) - log ref(y_w)) - (log pi(y_l) - log ref(y_l)) ])`.
- **IPO**: squared loss pulling the same log-ratio margin to `1/(2 beta)`.
- **ORPO**: SFT term plus an odds-ratio penalty, no reference model.
- **KTO**: prospect-theory style loss on per-example reward with a batch-mean reference point.
- **SimPO**: length-normalised log-likelihood margin with a target margin, no reference model.
- **REINFORCE, RLOO, GRPO, PPO** with a verifiable exact-match reward (RLVR). REINFORCE uses no baseline, RLOO a leave-one-out baseline, GRPO group-normalised advantages, PPO a clipped ratio objective.
- **Continual**: naive fine-tuning, EWC (diagonal Fisher penalty, lambda=1000) and experience replay (100-item buffer) over the sequence `+` then `-` then `*`.
- **Data order**: random, curriculum (easy to hard), anti-curriculum, plus active-learning acquisitions (entropy, margin, disagreement) against random.

## Results

### A. Preference optimisation (pairs built from the SFT base's own samples; about 250 pairs per seed)

Base accuracy after SFT warm-up is 0.310 (std 0.103), well above the floor.

| Method | Test acc | Std | Diff vs SFT | paired p |
|---|---|---|---|---|
| SFT (chosen only) | 0.422 | 0.133 | reference | |
| ORPO | 0.388 | 0.109 | -0.033 | 0.15 |
| IPO | 0.267 | 0.038 | -0.155 | 0.11 |
| KTO | 0.185 | 0.048 | -0.237 | 0.046 |
| SimPO | 0.160 | 0.033 | -0.262 | 0.046 |
| DPO | 0.143 | 0.034 | -0.278 | 0.042 |

Every preference method is at or below plain SFT on the chosen answers, and DPO, KTO and SimPO are far below even the starting model (0.310). The log-probability shifts show why: DPO lowers the chosen completion's log-probability by 2.3 nats while pushing the rejected one down by 13.6; KTO and SimPO behave similarly. This is the known likelihood-displacement failure mode of margin-based losses. **This is not evidence that DPO is a bad algorithm.** We did not tune beta or the learning rate per method, the model is tiny, and the rejected samples are near-misses of the chosen answer (digit strings), which is the setting where likelihood displacement is strongest. ORPO is close to SFT because its loss contains an SFT term.

### B. RL with verifiable reward (60 iterations, same number of sampled completions)

| Method | Test acc | Std | Diff vs REINFORCE | paired p |
|---|---|---|---|---|
| base | 0.310 | 0.103 | | |
| PPO | 0.303 | 0.076 | +0.023 | 0.23 |
| RLOO | 0.302 | 0.073 | +0.022 | 0.20 |
| GRPO | 0.283 | 0.100 | +0.003 | 0.85 |
| REINFORCE | 0.280 | 0.093 | reference | |

No RL method improves on the base model and no method differs from REINFORCE. Training reward in seed 0 rises for PPO (0.44 to 0.69) but is noisy for the others and does not transfer to the held-out accuracy. The budget (60 iterations of 8 prompts, 8 samples each) is too small to learn anything beyond noise at this scale. **Conclusion: this experiment cannot rank RL algorithms.**

### C. Continual learning (`+` then `-` then `*`, 400 steps per stage)

| Method | Backward transfer | Avg final acc | Max forgetting |
|---|---|---|---|
| naive | -0.268 (0.060) | 0.062 (0.007) | 0.360 (0.085) |
| EWC | -0.212 (0.033), p=0.08 | 0.037 (0.022), p=0.10 | 0.337 (0.059), p=0.34 |
| replay | -0.135 (0.023), p=0.025 | 0.129 (0.013), p=0.007 | 0.247 (0.102), p=0.023 |

Replay is the only method with a nominally significant benefit and it holds on all three metrics. EWC gives a small, non-significant reduction in forgetting and a lower average final accuracy (it also learns the new task less well, see `R_seed0`). Caution: accuracy on each task after training is low (the diagonal of `R_seed0` is 0.44, 0.25, 0.19 for naive), so this part sits closer to the floor than A and B. Absolute numbers are small and the ranking should be read as indicative.

### D. Data order and active learning

| Order | Test acc | Diff vs random | p |
|---|---|---|---|
| random | 0.377 (0.114) | | |
| curriculum | 0.369 (0.055) | -0.008 | 0.94 |
| anti-curriculum | 0.303 (0.040) | -0.074 | 0.46 |

| Acquisition (500 labels) | Test acc | Diff vs random | p |
|---|---|---|---|
| random | 0.144 (0.024) | | |
| entropy | 0.187 (0.018) | +0.043 | 0.055 |
| margin | 0.128 (0.013) | -0.017 | 0.37 |
| disagreement | 0.143 (0.028) | -0.001 | 0.96 |

Curriculum is indistinguishable from random order. Entropy acquisition is the only candidate gain (+4.3 points, p=0.055, not significant) and it is in a low-accuracy regime (about 0.14 to 0.19) where gaps are easy to produce by chance.

## What we can and cannot say

- Reliable: replay reduces forgetting relative to naive fine-tuning in this setup; margin-based preference losses without tuning degrade a tiny model relative to SFT.
- Not established: any ranking among RL algorithms, EWC versus naive, curriculum versus random, entropy-based active learning.
- Seed variance is large (std up to 13 points) and 3 seeds give little power.
- The recorded `git_commit` is 16bf2f4 (the algolab modules); the experiment budgets were recalibrated after it and the script in this commit produced these numbers.

## GPU migration notes

Replace the 81k model by a pretrained 0.5B to 7B model with LoRA, keep the identical arm and seed structure, and tune beta and the learning rate per preference method on a dev split before comparing. For RL use at least 1000 iterations with 64 prompts and 8 samples and report 5 or more seeds. Continual experiments should use real task sequences with held-out evaluation sets and measure forgetting on general benchmarks as well.
