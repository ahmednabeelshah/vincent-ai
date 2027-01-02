# ws_merge: data-aware and searched model merging

Code: `vincent/training/merge_lab/{data,training,methods}.py`. Tests: `tests/test_ws_merge.py` (15 pass). Experiment: `experiments/ws_merge.py`. Raw results: `docs/results/ws_merge.json`.

## Methods

**Fisher merging** (Matena and Raffel 2022). Model i is a diagonal Gaussian posterior N(theta_i, F_i^-1), F_i the diagonal empirical Fisher (mean of per-example squared gradients of the gold-answer NLL). The mode of the product of posteriors with weights w_i is, per parameter k, `theta_k = sum_i w_i F_ik theta_ik / sum_i w_i F_ik`. Where every Fisher is zero we fall back to the plain average.

**RegMean** (Jin et al. 2023). For a linear layer y = xW with input Gram G_i = X_i^T X_i, minimising `sum_i ||X_i W - X_i W_i||_F^2` gives `W* = (sum G_i)^-1 sum G_i W_i`. Off-diagonals of G_i are shrunk by alpha (0.9 here) and a small ridge is added. Non-linear parameters are averaged. Padding tokens are excluded from the Gram.

**Coefficient search.** Task arithmetic with one coefficient per specialist, `theta = base + sum_i c_i (theta_i - theta_base)`, chosen by seeded random search plus local refinement on the DEV split (40 evaluations). Uniform candidates are evaluated first, so the dev score can never be below the best uniform merge.

**Data hygiene.** Splits are keyed by a hash of the operand pair (a, b), independent of the operator, so no pair seen in training appears in dev or test for any operator. Fisher and Gram use 64 TRAIN examples only. Test data is never used for any choice.

## Setup

One 2-layer transformer (d=64, 4 heads, ff=128) per seed. The base is pretrained on a mix of +, - and * (1500 steps). One full fine-tune specialist per operator (400 steps). Each method merges the three specialists, and we score the mean test accuracy over the three operators. Teacher-forced accuracy equals greedy exact match (unit-tested); the experiment also re-measures with real generation. 3 seeds (0, 1, 2), mean and sample std.

## Results (mean test accuracy over 3 operators, 3 seeds)

| Method | Mean | Std | Diff vs uniform TA | paired p |
|---|---|---|---|---|
| base (no specialisation) | 0.316 | 0.046 | -0.019 | 0.33 |
| task arithmetic, uniform c=1/3 | 0.335 | 0.022 | reference | |
| task arithmetic, lambda=1 | 0.232 | 0.032 | -0.102 | 0.048 |
| TIES (density 0.5) | 0.294 | 0.007 | -0.040 | 0.052 |
| DARE (drop 0.3) | 0.331 | 0.026 | -0.004 | 0.42 |
| SLERP chain | 0.333 | 0.019 | -0.002 | 0.42 |
| Fisher | 0.304 | 0.046 | -0.031 | 0.18 |
| RegMean | 0.323 | 0.022 | -0.011 | 0.009 |
| searched coefficients (dev) | 0.338 | 0.017 | +0.003 | 0.55 |
| specialists on own task (upper bound) | 0.417 | 0.032 | +0.083 | 0.006 |

## Honest reading

1. **No method beats uniform task arithmetic.** The best alternative (dev-searched coefficients) is +0.3 points with p=0.55. This is not distinguishable from zero with 3 seeds.
2. **Merging recovers little.** Uniform merging reaches 0.335, between base (0.316) and the specialist ceiling (0.417), so it recovers about 19 percent of the specialist gain. The base to specialist gap is only 10 points in this tiny regime, so all comparisons live inside a narrow band and seed noise (std 2 to 5 points) is comparable to it.
3. **Methods that look worse.** lambda=1 task arithmetic (-10 points) is the only comparison that is large and also nominally significant; summing three task vectors at full weight overshoots. TIES is borderline (p=0.052). RegMean has a very small but consistent deficit (-1.1 points, paired p=0.009, but Welch p=0.56 because the paired differences have tiny variance). With nine comparisons and no multiple-comparison correction, only the specialists-versus-merge gap and lambda=1 should be treated as real.
4. **Fisher merging is the noisiest** (std 4.6 points) and not better than averaging. A likely reason is that Fisher mass from a few examples on a tiny model is nearly flat after fine-tuning; we did not test this.
5. **Teacher-forced and generated accuracy agree** to four decimals in every row. The `tf_equals_gen_everywhere` flag in the JSON is false only because it is checked at 1e-9 tolerance and float32 noise exceeds that; the rounded values are identical.
6. The recorded `git_commit` is 997e2bc, which predates the final budget settings in `experiments/ws_merge.py`; the script in this commit is what produced the numbers.

## Limitations

- One tiny model family, one task family, 3 seeds. Conclusions about Fisher and RegMean do not transfer to billion-parameter LLMs, where RegMean in particular is reported to help.
- Interference between operators here may be low or high in ways that differ from real multi-skill merging.
- Search uses 40 dev evaluations; a richer optimiser could do better but gains over uniform would still need more seeds to detect.

## GPU migration notes

Fisher and Gram collection are embarrassingly parallel over examples. Replace the per-example backward in `fisher_diag` with `torch.func` per-sample gradients, and accumulate Grams in fp32 even if the model is bf16. For real LLMs, run coefficient search on a few hundred dev examples with cached specialist deltas, merging layer by layer to bound memory. Rerun with at least 5 seeds and a paired bootstrap before claiming any gain over uniform merging.
