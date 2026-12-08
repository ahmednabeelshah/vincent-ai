# Training strategies: KD, RFT, GRPO (RLVR), competence curriculum, staged recipe

**TINY-MODEL CPU RESULTS. Not evidence for large models.** Student: 81k-parameter TinyLM (algolab `SMALL`). Task: exhaustive `a+b` and `a-b` with operands 0..30. Data per op: 150 test, 400 labelled gold, 411 unlabelled prompts (verifier only). Splits are disjoint (asserted). Accuracy is greedy exact match on the 300 test items. Raw data: `docs/results/training_strategies.json`. Script: `experiments/training_strategies.py`. Run time: 531 s wall, one thread, `nice -n 10`.

## Code (new: `vincent/training/strategies.py`, built on existing algos, algolab and licensing)
- `logit_kd`: `a*T^2*KL(p_T||p_S) + (1-a)*CE` from a frozen local teacher (`algos.multi_teacher_kd_loss`).
- `seq_kd_data`: teacher answers are kept only if the verifier accepts them. `licensing.require_teachers` runs **before any teacher call** and fails closed. `strict=True` also requires a human-set `verified_on`. A verified-solution set counts as a teacher too.
- `pass_rates` + `band_filter` + `grpo_rlvr`: GRPO (`algos.grpo_loss`, k3 KL to the frozen start policy) runs only on prompts whose pass rate is in [0.1, 0.8]. The band is re-estimated every 20 iterations on a 256-prompt probe. The log records reward, KL and frac_pos. Training stops early when `kl > kl_stop` or when the band holds fewer than P prompts.
- `competence_curriculum`: prompts are admitted by `curriculum.pacing` over a static difficulty prior. Difficulty is then **measured** as greedy pass status every 50 steps. Batches are 75% unsolved frontier and 25% replay of solved items.
- `rft`: rejection-sampling fine-tuning (shortest verified of n=8 samples, plus gold).
- Every function returns a `compute` dict (gradient steps, sampled sequences, probes).

## Protocol
`vincent.improve.crossseed.run_family`: 6 pre-registered hypotheses. Metric `acc`, one-sided "greater", min_effect 0.02, alpha 0.05. Seeds 0-4, with Holm correction across the family. Any supported hypothesis would be reproduced on seeds 100-104. None was supported, so no reproduction ran. All student arms get 600 gradient steps (GRPO arms can stop early). Hyperparameters were set once before the run, after a seed-0 calibration that changed only the dataset size and operator set (the first setting sat on the floor at about 0.03 accuracy). Nothing was tuned per arm.

## Results (mean of 5 seeds)
| Arm | acc | delta vs SFT | 95% CI | p (raw) | p (Holm) | Hedges g | CPU s/run | sampled seqs |
|---|---|---|---|---|---|---|---|---|
| SFT, random order (baseline) | 0.093 (sd 0.030) | | | | | | 8.4 | 0 |
| Logit KD | 0.112 | +0.019 | [-0.007, 0.043] | 0.13 | 0.38 | 0.73 | 43.7 incl. 23 s teacher | 0 |
| Seq-KD (verified teacher labels on pool) | 0.122 | +0.029 | [0.001, 0.055] | 0.057 | 0.28 | 1.04 | 8.5 + teacher | 822 |
| SFT 400 + RFT 200 | 0.129 | +0.035 | [0.007, 0.061] | 0.031 | 0.19 | 1.27 | 9.7 | 6576 |
| SFT 400 + band-filtered GRPO | 0.085 | -0.008 | [-0.036, 0.020] | 0.68 | 1.0 | -0.28 | 8.1 | 9011 |
| Competence curriculum + replay | 0.132 | +0.039 | [-0.003, 0.077] | 0.067 | 0.28 | 0.96 | 8.6 | 0 (probes) |
| Staged: curriculum 300 -> RFT 100 -> GRPO | 0.092 | -0.001 | [-0.035, 0.032] | 0.53 | 1.0 | -0.04 | 11.5 | 17558 |

**Verdict: no hypothesis is supported after Holm correction.** RFT is the only arm with raw p < 0.05, and the curriculum has the largest point estimate. Both point the same way as the earlier E7 rejection-sampling result. With 5 seeds and a seed SD of about 0.03 at near-floor accuracy, these runs can only detect effects of roughly 0.05 or more.

## Diagnostics
- **GRPO:** the KL guard (`kl_stop` 0.5) fired in **all 5 seeds** after 38-96 updates (final KL 0.52-0.93). 55-65% of the probed prompts were in band, and mean frac_pos was 0.73-0.81, so the groups did carry signal. The policy drifted fast at lr 5e-4 and stopped before it could help. It replaced 200 SFT steps and ended slightly below SFT. This repeats ws_algolab B: RL does not help at this budget. The staged arm inherits the same problem: its GRPO stage stops early and erases the curriculum and RFT gains (0.092). The monitoring works. The RL settings (lr, beta) were not tuned, and this experiment does not show that GRPO is useless.
- **KD:** the larger "teacher" (d=96, L=3, 800 steps) reached only 0.12 mean accuracy (0.07-0.20), barely above the student. The KD arms therefore test a weak teacher. Teacher training cost about 23 CPU s per seed, almost 3x a student run.
- **RFT** accepted 312-383 verified self-samples out of 822 pool prompts.

## Recommendation for the real model (a hypothesis, to be confirmed by the regression gate at scale)
1. SFT on verified, decontaminated data. A competence curriculum with replay costs almost nothing extra; keep it as an ablation arm.
2. RFT on verified self-samples: cheap and the most consistent positive direction here and in E7.
3. GRPO only with the pass-rate band, KL and frac_pos monitoring, a KL stop, and a regression gate after the stage. Do not chain it blindly: in this experiment an unguarded GRPO stage undid earlier gains.
4. Sequence-level KD only from a licence-verified teacher that is clearly stronger than the student, filtered by the verifier.

Dry-run plan: `configs/staged_recipe_qwen3_32b.yaml` + `scripts/databricks_bench.py staged-prep`. It writes `staged_plan.json` with gates for licence verification (strict), decontaminated data (`verify_prepared`), a regression gate (requires `--regression-evidence` with `pass: true`), human approval (`--approval-token`) and memory preflight. It currently stays `launchable: false` because `verified_on` is null.

## Update: GRPO fixes and sweep
Two GRPO bugs were fixed (an unsampled EOS was trained on truncated rollouts; log-probs ignored the sampling temperature). At lr 1e-4 the KL stop no longer fires (final KL 0.03-0.08 vs 0.52-0.93), but GRPO still does not beat its SFT(400) init on this tiny model (Holm p >= 0.87). A teacher trained longer (2000 steps) was no better (acc 0.185), and two RFT rounds matched one. See `docs/results/training_strategies.md`. The 32B pipeline is in `docs/runbooks/staged_qlora_rtxpro6000.md`.
