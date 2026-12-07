# Cross-seed experiment runner and controlled promotion

**Label: tiny-model mechanics.** The demo below uses TinyLM (d=48, 3 layers) on synthetic arithmetic on CPU. It shows the
runner and the statistics working end to end. It says nothing about LLM training.

Code: `vincent/improve/crossseed.py` (runner), `vincent/improve/promotion.py` (evidence + approval),
`vincent/serve/registry.py` / `vincent/serve/infra/hotswap.py` (enforcement), `scripts/approve_promotion.py` (operator CLI).
Experiment: `experiments/crossseed_demo.py`. Results: `docs/results/crossseed.json`. Tests: `tests/test_crossseed_promotion.py`.

## Runner (rebuild of the lost `autoexp`/`trials`)

- `Hypothesis` pre-registers the metric, direction, min_effect, alpha, discovery seeds, disjoint reproduction seeds and
  both arm configs; its SHA-256 digest is recorded before any trial runs. `analyze` refuses a different metric.
- `BoundedExecutor` limits trial count, total wall time and time per trial. Each trial runs on its own daemon thread, so one
  that hangs is abandoned without blocking the next. Errors, timeouts and missing or non-finite metrics are recorded and
  never imputed. A hypothesis with fewer than `min_seeds` good seeds per arm is `inconclusive`.
- Decisions use one number per seed: a one-sided Welch test, Hedges' g and a bootstrap CI of the difference of seed means,
  with Holm correction across the family. `supported` requires Holm p < alpha, effect >= min_effect and a CI that excludes 0.
- Every supported hypothesis is rerun on new seeds. It is `reproduced` only if p < alpha again and the effect is at least
  half of min_effect. Otherwise it is marked `irreproducible`.
- `seed_level_gate` is the promotion form. It requires the same seeds in both arms and at least 5 of them, and it has a
  superiority mode and a non-inferiority mode.

## Demo results (5 discovery + 5 reproduction seeds, 40 trials, 143 s, 1 thread)

Metric: `easy_macro`, the gate-split accuracy averaged over 4 easy skills (40 items each). Pre-registered min_effect is 0.02.

| Hypothesis | Baseline mean | Treatment mean | Delta [95% CI] | p (Holm) | g | Reproduction delta, p | Final |
|---|---|---|---|---|---|---|---|
| H_lr: lr 3e-3 vs 1e-3, 200 pretrain steps | 0.055 | 0.119 | +0.065 [0.032, 0.097] | 0.006 | 1.9 | +0.043, p=0.033 | reproduced |
| H_replay: 50% replay vs none during add_2d_carry fine-tune | 0.048 | 0.141 | +0.093 [0.063, 0.122] | 0.0005 | 3.2 | +0.092, p=0.015 | reproduced |

Secondary metric for H_replay (reported only, not used to decide): accuracy on the target skill was 0.135 without replay
and 0.095 with it (delta -0.04, CI [-0.085, 0.01]). This is the expected trade-off: replay protects old skills and slows
learning of the new one.

Caveats:
- Absolute accuracy is very low (0.03 to 0.24) because the models are tiny and short-trained. Both effects are real
  mechanics of this toy setup, not general findings.
- n=5 per arm. The reproduction p-values (0.015 to 0.033) are near the threshold.
- For H_lr, 5 seeds per arm leave little power to detect smaller effects.

## Controlled promotion

`ModelRegistry.promote` (and therefore `RolloutController`) refuses any non-test promotion unless both of these hold:

1. **Signed `PromotionEvidence`.** The record holds the candidate and base ids, data manifest SHA-256s, contract and suite
   digests, the pre-registration digest, per-seed scores, the CI, gate verdicts, the verifier pass rate and a
   holdout-leak proof. It is HMAC-signed with `VINCENT_PROMOTION_SIGNING_KEY`. The verifier recomputes the digest, the
   seed-level gate from the per-seed scores and the leak proof from the hash lists. It refuses evidence that is edited,
   signed with the wrong key, stale (too old, or its base is no longer the current stable version) or mismatched (other
   candidate, manifest, suite or contract). It also refuses verdicts that the numbers do not support and a reported CI
   that does not match the scores.
2. **A human `ApprovalToken`.** The token is HMAC-signed with a separate `VINCENT_PROMOTION_APPROVAL_KEY` and bound to the
   evidence digest. It has an expiry and is single-use (its nonce is consumed). Only `scripts/approve_promotion.py` mints
   tokens, and it needs an explicit review flag and an interactive terminal. No agent path mints one. If a key is
   missing, promotion fails closed.

Canary integration: `RolloutController` checks the evidence and the approval before any canary traffic flows. At the
final stage it promotes using the same evidence. If stable moved during the canary, the evidence is stale and the
controller rolls back. `hot_swap` refuses non-test versions that have no accepted evidence; swapping back to the current
stable version is still allowed.

Test exemption: versions served by `mock` are exempt, as are backends named in the code-only `test_backends` argument. A
YAML file cannot grant the exemption. Setting `promotion_policy.require_evidence: always` removes it, and `never` is
refused for real backends.

## Limitations

- HMAC is symmetric. Anyone holding the signing key can forge evidence, so the human approval key is the real control.
  Keep it out of every agent environment. A KMS or asymmetric signature would be stronger.
- Used approval nonces are stored in process memory. A restarted server forgets them, but tokens still expire.
- A trial that times out is abandoned, not killed (Python threads cannot be killed). Trial functions must also respect
  their own budgets.
