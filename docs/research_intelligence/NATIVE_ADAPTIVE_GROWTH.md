# Adaptive native growth controller — 2026-12-20

Branch: `research/native-adaptive-growth-20261220`, based on the independently
validated native migration branch at `4d6e1b65bc0eab1a53f75ca0dcef32d4c82cdc18`.

## Behavior

The existing `NativeResearch.run` calls `propose_growth` after completing its
bounded campaign. With no independent evidence verifier, it returns HOLD.
With verified, current evidence, it constructs a new **development-only
confirmation plan**, not a submission or promotion. The controller uses the
existing native Unified zero-initialized residual rank mechanism, not a
different scheduler or a rewritten expanded checkpoint.

- The 617,426,443 semantic coefficients consist of 73,586,059 parameter
  coefficients and 543,840,384 persistent semantic-buffer coefficients.
  The bias-free residual matrices add exactly 2 × hidden width × rank
  trainable parameters. The control receives a smaller rank; both start from
  the immutable parent. Runtime caches and scales are not counted.
- The protected driver must supply independently verified, signed actual-model
  development receipts scoped to exact parent/source/tokenizer/data/campaign,
  fixed disjoint development panels, at least three independently replicated
  seeds and fresh confirmation seed. Signed resource limits must be respected.
- Positive paired generated coding gains are required in **every** replicate
  (minimum signed effect, exact paired p with Bonferroni threshold across
  replicates); prior learning must not regress beyond the signed plateau
  tolerance. No newly failed reasoning or retention items. Matched examples,
  supervised tokens, update counts, measured CPU within signed tolerance,
  peak memory and snapshot bytes. An increase in size alone is not evidence.
- Rank changes must stay within the already reviewed menu and the pre-existing
  native rank limit. No automatic jumps to a billion coefficients or source
  weight retrieval. A successful larger pilot can be proposed for fresh
  confirmation; the result is deterministic for the same receipt and seed.
- The next plan hash is returned and the original journal is not changed.
  The driver must reconcile duplicates and separately admit the plan, exact
  source and data, fresh private POSIX root, lease and resources. Existing
  scoped snapshot machinery owns optimizer/RNG/parent continuity.
- `execution_allowed` and `promotion_allowed` always remain false. Independent
  sealed acceptance, checkpoint review/custody, and explicit owner-approved
  promotion are outside this development controller. A rejected candidate
  must never replace the parent. Subsequent growth on a newly promoted parent
  requires a reviewed new inventory/policy; this implementation deliberately
  preserves the current V9B invariant and does not implement unlimited growth,
  width/layer/peer-bank changes or production self-modification.

## Trust and operations

`evaluate_growth(plan, evidence, verify_evidence=...)` requires a trusted
callback supplied by the protected driver; it checks the exact canonical
signed payload, bounded validity, strict schema and scientific gates. The
verifier must independently establish the claims and check run receipts,
preregistered controls, membership and correctness of the paired panels,
reviewer/owner authority, non-replayed evidence, data and free private execution.
The included HMAC fixture is **only** synthetic test machinery, never the
production trust root. No such verifier is provisioned by this change.
No production Worker, schedule, authentication, dataset admission, checkpoint,
or Qwen branch is changed. No actual native job or learning experiment was
submitted. The successful read-only diagnostic must not be repeated.

## Contract checks

A branch-only, read-only standard GitHub CPU workflow checks the pure policy and
actual supervisor entry point using a synthetic completed journal. No model
weights, sealed panels, secrets, provider submission or paid resources are used.
Passing these contracts would demonstrate control logic only, not capacity or
intelligence gains. Record exact CI outcome before any review or integration.
