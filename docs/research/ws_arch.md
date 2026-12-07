# ws_arch: miniature architecture prototypes

Code: `vincent/research/arch/layers.py` (blocks) and `models.py` (models and presets). Tests: `tests/test_ws_arch.py`
(35 tests). Experiment: `experiments/ws_arch.py`, results `docs/results/ws_arch.json`.

Status: prototypes, tests and a small CPU comparison are done. NOT done: the `bench.effective_flops` helper that
`compute_scale()` was written for does not exist on any branch, so no FLOP-matched comparison is reported.

## What was built

All models share one interface, `model(ids [B,T]) -> logits [B,T,V]`, plus `model.aux_loss` and a `model.c` shim that
`vincent.training.algos.sft_loss` reads, so each trains with the repo's SFT loop and decodes with `tinylm.generate`.

| preset | idea | parameters |
|---|---|---|
| `tinylm_ref` | repo reference (learned positions, LayerNorm, GELU MLP, MHA, untied head) | 286,752 |
| `dense` | Qwen3-style: RoPE, RMSNorm, SwiGLU, GQA (4 query / 2 KV heads), QK-norm, tied embeddings | 314,448 |
| `moe` | 4 top-1 SwiGLU experts plus a shared expert, Switch balance loss plus router z-loss | 481,488 |
| `hybrid` | layers cycle gated-linear-attention, sliding-window attention (w=4), full attention | 333,244 |
| `mod` | Mixture-of-Depths: every 2nd block processes the top 50% of tokens | 324,098 |
| `looped_act` | prelude, one weight-shared core looped up to 4 times with per-token ACT halting, coda | 314,545 |
| `latent_coconut` | 3 latent positions after `=`, each fed the previous hidden state (4 sequential passes) | 314,736 |
| `latent_pause` | 3 learned pause embeddings after `=`, one pass | 314,736 |
| `albert_shared` | factorised embedding (32) plus one block applied 3 times | 107,952 |

## Math that the tests pin down

* RoPE rotates pairs by `pos * base^(-2i/hd)`; `q.k` depends only on the offset `t - s` (tested: shifting both positions by 100
  leaves the score unchanged, changing the offset changes it) and the rotation preserves norm.
* GLA scalar decay: `S_t = a_t S_{t-1} + k_t^T v_t`, `o_t = q_t S_t`, with parallel form `O = ((QK^T) * L) V`,
  `L_ts = exp(c_t - c_s)` for `s <= t`, `c = cumsum(log a)`. The parallel and recurrent implementations agree to 1e-5.
* MoE auxiliary loss is `balance_coef * E * sum_e f_e P_e + zloss_coef * mean(logsumexp(z)^2)`. With a zeroed router the value is
  exactly `0.01 + 1e-3 * (ln 4)^2` (tested).
* ACT: with `max_loops = 1` every token has N=1 and remainder 1, so the ponder cost is exactly `2 * ponder_coef` (tested). With a
  large halting bias the model halts after one loop and its logits equal the one-loop model (tested).
* Mixture-of-Depths trains with expert-choice top-k (non-causal) and an auxiliary BCE, and decodes with the causal rule `r > 0`.
  Tests check that exactly `ceil(0.5 T)` tokens are routed in training and that the eval rule is the sign of `r` (forcing the
  router bias to -50 or +50 gives routed fraction 0 or 1).
* Causality: every non-latent preset is causal in eval (changing token 7 leaves logits at positions < 7 unchanged). The latent models
  are causal around the `=` token, and positions before `=` match a plain decoder with the same weights.

Mutation check (done by hand): removing the GLA causal mask, removing the sliding window, and breaking the ACT remainder each made
the suite fail. Changing the MoD eval threshold did NOT fail the first version of the suite, so that test was tightened.

## Experiment

Task: `a+b=` with a, b <= 30, greedy exact match on 200 held-out prompts that are disjoint from the 761 training prompts.
Same data order, optimiser (AdamW, lr 3e-3, warmup 10, clip 1) and 400 steps of batch 32 for every preset. Seeds 0, 1, 2.
Mean and sample std; the comparison is a paired t-test on seeds against `dense` (no multiplicity correction).

| preset | test accuracy | final train CE | paired diff vs dense | p (paired) |
|---|---|---|---|---|
| tinylm_ref | 0.257 +- 0.060 | 0.551 | -0.272 | 0.14 |
| dense | 0.528 +- 0.195 | 0.415 | | |
| moe | 0.595 +- 0.172 | 0.356 | +0.067 | 0.23 |
| hybrid | 0.473 +- 0.100 | 0.413 | -0.055 | 0.72 |
| mod | 0.635 +- 0.057 | 0.340 | +0.107 | 0.53 |
| looped_act | 0.457 +- 0.125 | 0.448 | -0.072 | 0.70 |
| latent_coconut | 0.485 +- 0.054 | 0.421 | -0.043 | 0.76 |
| latent_pause | 0.628 +- 0.167 | 0.315 | +0.100 | 0.049 |
| albert_shared | 0.270 +- 0.191 | 0.665 | -0.258 | 0.044 |

There is no floor effect (accuracies range 0.16 to 0.73) but the seed variance is large: the std of `dense` alone is 0.195, which is
larger than every between-method difference except the two extremes. With n=3 and 8 comparisons, the two p-values near 0.05 would not
survive a Bonferroni correction (threshold 0.00625). The honest reading is: no architecture is shown to beat `dense` at this scale;
`albert_shared` is probably worse (it has a third of the parameters and the lowest mean accuracy, though one of its three seeds reached 0.49);
`latent_pause` and `mod` are the most promising and need more seeds. The ACT model used 1.22 loops on average of a possible 4, so most of
its compute budget went unused, and `mod` routed 53% of tokens, so both nominally save compute that this experiment does not measure.

## Limitations

* About 0.3M parameters, 400 steps, one arithmetic task. Nothing here supports claims about large-scale behaviour.
* Equal steps, not equal FLOPs: `latent_coconut` took 28 s per run versus 8 s for `dense`.
* The recompute-based `generate` has no KV cache, so latency numbers would not transfer.
* The Coconut variant is simplified (no chain-of-thought curriculum).

## GPU migration notes

Nothing needs a GPU to run. At scale, replace the O(T^2) GLA parallel form with a chunked kernel, use a fused MoE dispatch instead of the
Python loop over experts, and use a real KV cache. The scalar GLA recurrent state is `hd x hd` per head, independent of sequence length.
