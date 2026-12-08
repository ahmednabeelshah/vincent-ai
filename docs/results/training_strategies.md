# Training strategies: results (TINY-MODEL CPU ONLY)

81k-param TinyLM student, +/- arithmetic (operands 0-30), exact verifier, 5 seeds (0-4), Holm across each family,
one-sided, min_effect 0.02. **Not evidence for large models.** Raw data: `training_strategies.json` (before),
`training_strategies_sweep.json` (after the GRPO fixes; 620 s wall, 1 thread).

## GRPO: before / after

Bugs fixed (pinned by `tests/test_grpo_correctness.py`): (1) a rollout truncated at `max_new` never sampled EOS, but
`collate` appended one and the loss trained/penalised it; now masked (TinyCodec and HFCodec). (2) Log-probs are taken
under the rollout's sampling temperature (only matters for T != 1; the old runs used T = 1). Checked and found correct:
k3 KL sign and token-level averaging (KL = 0 when policy == ref), frozen reference, zero-variance groups give zero
advantage, prompt/padding tokens masked, ratio clipping (inert on a single on-policy step, by design). The divergence
was mainly the learning rate.

| arm (SFT 400 then up to 100 GRPO iters) | acc | final KL | KL stop fired | vs SFT400 (0.084), p_holm |
|---|---|---|---|---|
| before: lr 5e-4, beta 0.02 | 0.085 | 0.64 | 5/5 seeds | 1.0 |
| lr 1e-4, beta 0.02 | 0.089 | 0.03 | 0/5 | 1.0 |
| lr 1e-4, beta 0.1 | 0.089 | 0.04 | 0/5 | 1.0 |
| lr 1e-4, beta 0.05, T 0.7 | 0.093 | 0.08 | 0/5 | 0.87 |

The KL stop no longer fires, but GRPO still does not measurably improve its own init on this model: the SFT base is
weak (~8% acc), and any gain is below what 5 seeds resolve. The grid came from a single-seed probe on seed 0, which is
also a discovery seed (disclosed).

## KD / RFT (sweep, vs SFT 600 = 0.093)

| arm | acc | p_holm | note |
|---|---|---|---|
| logit KD, teacher 800 steps (before) | 0.112 | see json | teacher acc 0.19 |
| logit KD, teacher 2000 steps | 0.120 | 0.34 | teacher acc 0.185: longer training did not give a better teacher |
| RFT 1 round (before) | 0.129 | see json | |
| RFT 2 rounds of 100 steps | 0.127 | 0.33 | no change vs 1 round |

No hypothesis survived Holm in either family. KD is limited by teacher quality, which more steps at this size do not
fix. Curriculum was not changed.
