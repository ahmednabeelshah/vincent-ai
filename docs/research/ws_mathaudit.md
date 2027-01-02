# ws_mathaudit: mathematical correctness audit

Scope: every learning or statistics algorithm already in `vincent/` (training losses, LoRA/NF4, merging, trainer, TinyLM,
curriculum, HPO, estimator, numpy router, reasoning statistics, eval statistics, MinHash, scoring).
Evidence: `tests/test_ws_mathaudit.py` (32 tests, about 5 s, float64 `torch.autograd.gradcheck` plus reference
implementations) and `experiments/ws_mathaudit.py`, which writes `docs/results/ws_mathaudit.json` (about 14 s, fixed seeds).
All of this is mechanics evidence on tiny or synthetic inputs. None of it says anything about large-model quality.

## Findings

Severity: **H** = training crashes or silently goes wrong; **M** = wrong result in a realistic configuration; **L** = an edge
case, precision issue or misleading documentation.

| # | file:line | issue | sev | fix | test |
|---|---|---|---|---|---|
| 1 | training/trainer.py:137-142 | fp16 + `GradScaler`: an overflow step (inf grad norm) was skipped **without** `scaler.update()`. The next `unscale_()` raises `RuntimeError: unscale_() has already been called...`, so the first fp16 overflow killed the run, and the loss scale never backed off. Reproduced with a CPU GradScaler. | H | on a non-finite norm, call `scaler.update()` (found_inf was already recorded by `unscale_`, so the scale halves and the per-step state resets). Scaler creation moved to an overridable `_make_scaler()`. | `test_gradscaler_overflow_step_is_skipped_and_scale_backs_off` |
| 2 | training/trainer.py:161-165, 186-187 | Docs promise "early stopping with best-weights restore", but without `ckpt_dir` nothing was restored: the run returned the last (worse) weights. | M | keep an in-memory copy of the trainable state when there is no ckpt_dir, and restore it on early stop | `test_early_stopping_restores_best_weights[False/True]` |
| 3 | training/hpo.py:56-57 | Successive halving ranks with `sorted(key=score)`. A diverged trial returning NaN compares False and can be **promoted and returned as best** (reproduced: `best_score = nan`). | M | NaN scores rank last (-inf for maximize, +inf for minimize) | `test_hpo_nan_trial_is_never_promoted` |
| 4 | training/tinylm.py:171-174 | `generate` raised `IndexError` once prompt + generated length exceeded `max_len` (the positional table ran out). | L | stop generating at `max_len` | `test_generate_batched_equals_single_and_respects_max_len` |
| 5 | training/tinylm.py:144, algos.py (sft/dml/kd) | `.float()` **down-cast** float64 logits to float32 (precision loss, and float64 gradchecks were impossible). bf16/fp16 KD logits were not up-cast for softmax/KL. | L | `upcast()` promotes half types to fp32 and leaves fp64 alone; KD now up-casts too | every gradcheck test |
| 6 | training/estimator.py:101-103 | LoRA/QLoRA memory counted the fp32 adapter weights twice (in `weights` and again as a "master copy" in `opt`). For Qwen3-32B r=64 that is +2.0 GB (536 M adapter params). | L (conservative) | drop the duplicate term | `test_estimator_param_counts_and_lora_accounting` |
| 7 | training/algos.py:9-14 | The docstring said GRPO uses "mean". The code normalises **per token over the whole batch** (sum_i sum_t / sum_i \|o_i\|, DAPO-style), not the DeepSeekMath per-sequence 1/G sum_i 1/\|o_i\|. The docstring also said rejection sampling breaks ties by logp; the code keeps the first sample. | L (doc) | docstring corrected (the behaviour is a valid choice with no per-sequence length bias) | `test_grpo_hand_example_token_normalisation_and_gradcheck` asserts token-level != per-sequence |
| 8 | training/lora.py:5 | The docstring claimed "optional double-quant of the scales". It is not implemented (scales are fp32, 0.5625 B/param, which the estimator already assumes). | L (doc) | docstring corrected | `test_nf4_codebook_and_quantiser_properties` |
| 9 | training/lora.py:106-109 | `fuse_adapters` is exact only if the fused module's `alpha/r_fused` equals each source `alpha_i/r_i`. With a naive rank-sum module and the same alpha, the delta is silently scaled by r_i/r_fused. | L (doc) | requirement documented (the existing test already uses alpha=16 for r=8 to match) | existing `test_training` fusion test |
| 10 | engine/reasoning.py:75-78 | Calibrator described as "Newton/GD". It is plain GD with lr .1 for 500 iters. On narrow, over-confident inputs (c in [.95,1]) it under-fits: NLL gap 3.5e-4, a=0.50 vs MLE 0.61, b=-0.23 vs -0.63. | L | docstring now states the stability condition (lr < 2/L) and the under-fit regime. No code change: the gap is small and GD is stable for the default lr. | `test_platt_calibrator_reaches_mle`, JSON `reasoning.platt_gd_vs_mle` |
| 11 | datafactory/dedupe.py:47-49 | The comment claimed `(a*x+b) mod p`. The code computes `(a*x+b) mod 2^64` then an xor-shift. | L (doc) | comment corrected. The family is valid in practice: see the MinHash section. | `test_minhash_jaccard_estimate_unbiased_on_random_sets` |
| 12 | training/tinylm.py:70 (MoE aux) | The Switch load-balancing aux loss averages over **all** positions, padding included. For MoE models the total SFT loss (and the router gradient) depends on padding. The CE term does not. | L | not fixed (needs a mask argument in `model.forward`). Documented and pinned by a test. | `test_causal_mask_padding_and_alignment[4]` |

Bugs fixed: 6 code fixes (#1-6). Documentation corrections: #7-11. Documented but not fixed: #12 and the caveats below.

## Verified correct (with evidence)

- **SFT**: equals an explicit masked token-mean NLL (to 1e-12). Passes gradcheck. Padding tokens and padding logits cannot change it.
- **Multi-teacher KD**: equals `T^2 * masked mean KL(P_mix || q_T)` computed with `F.kl_div`, for `static`, `entropy` and `ce` weights. Weights sum to 1. The entropy mode favours the confident teacher. Passes gradcheck (with `ce_weight`). Finite at logits up to 1e4.
- **DML**: equals sum_k [CE_k + alpha/(K-1) sum_{j≠k} KL(sg(p_j)||p_k)]. The gradient on peer k comes only from its own terms (stop-gradient verified). A joint gradcheck *must* fail by design (stop-gradient), so the per-peer objective is gradchecked instead.
- **DPO**: matches the formula, including cDPO label smoothing. The analytic gradient is `-beta*sigmoid(-m)/B`. Passes gradcheck. Policy logprob is the **sum** of completion-token logprobs (`seq_logprob`). The reference runs under `no_grad`: ref params get `grad=None`. Stable at |margin| = 2e4 (logsigmoid). fp16 loss within 5e-3 of fp64.
- **GRPO**: a hand-computed PPO-clip example (one clipped token, one unclipped, a negative-advantage token) matches. On-policy (`old=None`) the gradient equals vanilla REINFORCE `-A grad log p / N_tok`. k3 KL is 0 at ref = policy and > 0 otherwise. Passes gradcheck with KL and clipping. Advantages: z-score uses the population std (eps=1e-4), all-equal rewards give 0, and RLOO = G/(G-1) * mean-centred (identity verified).
- **TinyLM**: causal (changing tokens 6+ leaves logits 0-5 unchanged, dense and MoE). `token_logprobs[t] = log p(ids[t+1] | ids[:t+1])`, checked against prefix-only forwards. Right padding in a batch does not change `seq_logprob` or CE. Batched `generate` equals per-prompt `generate`. MoE with top_k = E equals the exact softmax mixture. Aux = E*sum f_e P_e, and equals 1 for a uniform router. Gradient checkpointing gives bit-identical grads, aux included.
- **LoRA**: B=0 gives the identical function. `y = Wx + (alpha/r) B A x`. `merge()` is output-equivalent. Only A and B are trainable. For quantized layers `merge()` is a documented no-op and the output stays correct.
- **NF4**: the codebook equals Dettmers' `create_normal_map(0.9677083)` rebuilt from scipy normal quantiles (max diff < 1e-6). 16 sorted levels, exact 0, ±1. The per-element error is ≤ scale * max_gap/2. The absmax element is exact. Re-quantization is idempotent. The padding path (numel not a multiple of 64) is correct.
- **SLERP**: endpoints are exact. With equal norms the norm is preserved for all t and the angle to `a` is exactly t·Ω (1e-7). Colinear inputs fall back to LERP.
- **TIES**: a hand example (density 1, worked in the test comments) matches, and an independent loop reference matches at density .5 and .75. **DARE**: the mean over 200 masks equals τ (unbiased 1/(1-p) rescale). **Task arithmetic**: correct.
- **Trainer**: LR schedule values (linear warmup, cosine to `min_lr_frac`, then flat). Grad accumulation with equal-size micro-batches gives the same SGD update as the full batch (1e-6), and the metrics are micro-batch means. Clipping bounds the update norm exactly. `unscale_` runs **before** `clip_grad_norm_`. Best-weights restore works with and without a ckpt_dir.
- **Router (numpy)**: the manual backprop (ReLU MLP, sample-weighted CE, L2 as 0.5·l2·||W||²) matches central finite differences in float64 with **max relative error < 1e-5** over W1, b1, W2, b2. The first Adam step is consistent (m = 0.1 g). The temperature-scaling grid optimum is within one grid step (|Δlog T| < 0.035, NLL gap < 1e-3) of `scipy.optimize`.
- **beta_gt_half**: max |error| vs `scipy.stats.beta.sf` is **1.2e-4** for all n ≤ 40. The adaptive stop needs 2 unanimous samples at tau = .85 and 4 at tau = .95. The docstring's "2-3 samples" holds only for the small-budget tau.
- **Platt**: GD reaches the MLE (NLL gap < 1e-7) on typical confidence ranges.
- **Wilson**: identical to `scipy.stats.binomtest(...).proportion_ci('wilson')`. Exact coverage (binomial sum, p over [.02, .98]): n=10: mean .958, min .924. n=30: .954 / .930. n=100: .949 / .936. n=300: .951 / .942.
- **Expert utilisation**: Gini equals the mean-absolute-difference definition. Normalised entropy equals `scipy.stats.entropy/log E`. One-hot gives Gini (E-1)/E. Uniform gives 0 / 1.
- **Scoring**: Jeffreys difficulty 1-(k+.5)/(n+1). The ridge solution equals the `lstsq` solution of the augmented system (1e-8).
- **Estimator**: parameter counts vs published Qwen3 totals are 0.596/1.72/4.02/8.19/14.77/32.76/30.53 (3.35 active)/235.1 (22.2 active) B, all within 3%. Full FT costs 16 B/param (bf16 w+g, fp32 m, v, master).
- Also correct, reviewed analytically without a dedicated test: curriculum pacing, weakness weights (normalised (e+floor)^γ) and largest-remainder allocation (sums to n for normalised weights); SHA budget schedule.

## Statistical calibration (docs/results/ws_mathaudit.json)

- **Paired bootstrap** coverage (nominal .95, 200 replicates, Bernoulli .6 vs .5): n=10: .91, n=30: .935, n=100: .955. The percentile bootstrap under-covers at small n.
- **Regression gate**, per-domain false-positive rate under H0 (identical models, acc .7, tolerance .02, 400 replicates): n=3: 1.0%, n=5: 3.3%, n=10: 5.8%, n=30: 4.3%. The nominal one-sided rate is 2.5%. There is no multiplicity correction across domains, so with D domains the chance of a spurious failure is about 1-(1-.05)^D. Recommendation (not applied): require n_domain ≥ 30, or Bonferroni at α/D, or a sign test for tiny domains.
- **MinHash** (H=128, 150 trials per cell, |A|=|B|=200). Ideal SD is sqrt(J(1-J)/H). Mean absolute correlation between the collision indicators of different hash functions is about .065, the noise floor for 150 trials (sqrt(2/(π·150)) = .065), so no dependence between permutations is detectable.

  | input | J=.1 | .3 | .5 | .7 | .9 | SD code / ideal (J=.5) |
  |---|---|---|---|---|---|---|
  | random u32: bias code / mod-p ref | -.001/-.001 | -.003/-.003 | -.011/-.003 | -.005/+.002 | -.002/-.002 | .039/.044 |
  | crc32 shingles: bias code / mod-p ref | +.002/+.002 | -.002/+.004 | +.004/-.007 | -.001/-.004 | -.004/+.002 | .042/.044 |
  | consecutive ints from 0: bias code / mod-p ref | +.034/+.038 | +.026/+.029 | -.003/-.003 | -.024/-.031 | -.024/-.040 | .041/.044 |

  Verdict: on real inputs (crc32 shingles) and random keys the mod-2^64 multiply-add plus xor-shift family is statistically indistinguishable from a textbook (a·x+b) mod p family. The bias is about ±.01 against a per-cell standard error of about .0035. The one 3-SE cell (random, J=.5) is not significant across 15 cells. Both linear families are biased (±.03-.04) on adversarially structured keys (consecutive integers). That is a known limitation of 2-universal hashing, and the crc32 shingle hashing never produces such keys. Theoretical note: a and b are drawn from [1, 2^61), so keys x < 8 tend to hash small (top bits zero). Here that would matter only for crc32 values < 8 (probability about 2e-9 per shingle).
- **Estimator activations** (Qwen3-32B, bytes per token per layer). The code uses c_act·2 B = 68·h = 348,160. An analytic count for bf16 + flash-attn + SwiGLU + no dropout (8h + 6q + 6kv + 8f) gives 301,056, so the code is **1.16× over**. Korthikanti's "34" is already in bytes for a GELU-4h MLP with dropout, so the citation is loose but the result stays conservative. The recompute working set is 2.2× over. The time model omits attention FLOPs (about 8% at 4k context on 32B). Calibrate with a profiled dry run.

## Residual caveats and when the assumptions hold

- **Grad accumulation**: each micro-batch loss is a token mean, so the accumulated gradient equals the full-batch gradient only if micro-batches have equal completion-token counts. Otherwise tokens in short micro-batches get more weight (the standard HF caveat). A fix would need a global token count, which the `loss_fn` API does not expose.
- **GRPO**: completions truncated at `max_new` are re-collated **with EOS appended**, so the trained sequence differs from the sampled one in its last token. With `old_logp=None` the ratio is 1 (consistent). With real stored old logprobs the EOS token would be off-policy. KL k3 is an unbiased estimator of KL(π||ref) only under on-policy sampling.
- **DPO / GRPO with dropout models (HF)**: `seq_logprob` runs the policy in train mode. TinyLM has no dropout, but HF models with dropout > 0 would add noise to the margins and ratios. Use `model.eval()` for the logprob passes, or no dropout (Qwen3 has none).
- **SLERP** of exactly antipodal tensors returns about 0 (undefined geometry). DARE with drop=1 divides by zero. `wilson(0, 0)` returns (0, 0) rather than (0, 1). `keep_last=0` keeps all checkpoints.
- **Trainer**: with `grad_clip=0` the non-finite-gradient guard is inactive (gn = 0.0), so NaN gradients reach the optimizer. Bit-exact resume assumes no RNG-consuming layers (the RNG state is not checkpointed).
- **Adaptive consistency**: the Beta posterior is taken over the *plurality* answer's count (selection bias, slightly optimistic). The criterion is "frequency > 1/2", stricter than Aggarwal et al.'s top-1 vs top-2 test.
- **Convergence assumptions**: router Adam and Platt GD act on convex (Platt) or smooth (router) objectives with fixed step sizes. Platt GD is stable for lr < 2/L (see the docstring). No convergence guarantees are claimed for GRPO/DPO beyond standard PPO/DPO assumptions: bounded ratios via clipping, and a reference that is fixed (verified detached).

## GPU migration notes

None of the fixes depend on the device. Finding #1 matters **only on GPU fp16** (bf16 on the RTX PRO 6000 needs no scaler, but V100/T4-class fp16 runs would have crashed at the first overflow). For Qwen3-scale runs the estimator now gives about 2 GB less for LoRA r=64 on 32B. The remaining activation constants are conservative (1.16× in the no-checkpointing case). Re-run `tests/test_ws_mathaudit.py` unchanged on the GPU node: it is CPU-only and model-agnostic.
