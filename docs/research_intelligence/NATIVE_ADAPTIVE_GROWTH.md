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


## Version 2 — multiple native growth operators (2026-12-20)

The first implementation at `2f8be306190a06dcf81a329d019acc49a2b4783a` passed both exact-source workflows: [growth contracts 50573630166](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50573630166) and [reviewed research 50573630167](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50573630167). This successor adds a versioned architecture menu to the same NativeResearch supervisor.

| Operator | Added trainable coefficients, width d, size n | Behavior |
|---|---:|---|
| readout | 2dn | Zero-output readout branch |
| width | 2dn | Added internal feed-forward channels at a reviewed existing layer |
| depth | 8d²n | n new causal attention + feed-forward transformer blocks at a reviewed layer |
| experts | (2d²+d)n | n new feed-forward experts and an independent learned router at a reviewed layer |

These are trainable, root-owned overlays attached to the disposable graph, not an in-place mutation of the original hidden dimension, the original 27 peer routers, their 56 preserved blocks, or the standalone V9B checkpoint format. New depth blocks are causal and use zero-initialized output projections; width and experts use zero-initialized output projections. Initial generated-logit, auxiliary-loss and routing parity is checked on a bounded parent probe before training. Original tensors remain frozen during the selected adaptive scope. Exact names, specs, architecture, cursor, optimizer and RNG are bound to scoped snapshots; both residual-only legacy identity and the immutable original parent remain preserved.

Version 2 plan: `architecture` contains measured width, heads, layers, parameter_coefficients, persistent_coefficients and reviewed max_added_parameters; each arm has `growth={kind,layer,size}` and `lr`. The growth receipt uses schema `native-growth-evidence-2`, exact architecture, control and candidate specs in place of control_rank/candidate_rank/width. Signed evidence must confirm the exact admitted parent and all original replication and matched-control requirements. The reviewed two-arm confirmation plan is returned with no execution permission. Counts can follow a separately verified future parent inventory; a new immutable parent must first be explicitly admitted by the existing custody and promotion process. No new standalone overlay promotion/loader is installed by this change.

`growth_architecture.estimate` accounts for weight, Adam, gradient and minimum snapshot tensor bytes; bind_plan rejects plans whose minimum cumulative checkpoint bytes exceed their approved storage budget. The supervisor uses remaining storage and the existing private runtime guard before allocating new modules. These are lower bounds, not a guarantee of free resources or total activation memory; measured CPU/RAM/storage receipts and provider admission remain authoritative.

`growth_verifier.make_verifier` implements a two-independent-key Ed25519 verification adapter. A protected owner/evaluator pair must provision distinct raw public keys, and a trusted receipt checker must reconcile run identities, owner authorizations, data/custody and replay state. Neither keys nor signing authority are generated or registered here; test keys are ephemeral fixtures only. Default independent-verifier HOLD remains correct until actual trust is provisioned.

Global d_model resizing and replacement of the original peer routing graph require a separate reviewed function-preserving checkpoint migration (RMS normalization, latent attention shapes, peer bridges, LM head, optimizer layout). Do not imply they are implemented by narrower feed-forward/channel growth. Do not remove genuine data, quota, custody, lease, owner or independent acceptance gates. No production controller deployment or scheduler activation is made.

Version 2 public CI checks the four policy paths, count/resource gating, signed future parent binding, two-signature trust checks, actual NativeResearch follow-up planning, and synthetic 27-bank/56-block graph parity, isolated training scope and scoped checkpoint/optimizer reload for each operator. CI pending for the successor commit. Synthetic tests establish engineering behavior only, not actual-model learning or verified growth.
