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


## Version 3 — global hidden-width migration and external trust adapter (2026-12-20)

V3 adds two implementation commits on `research/native-adaptive-growth-20261220`: `e234630c838da6f4380b39c68970c8bb693fdd0e` and `e9c64882eb01903a658bcddd27c0c05fc705ff68`. The latter corrects the Unified engine import/inventory integration, adds synthetic repeat-expansion/strict-reload/optimizer-migration coverage, and adds a durable external trust verifier. Exact current-head growth CI is [50577222311](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50577222311); it was still in progress when this section was written. The first V3 contract run [50576832062](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50576832062) failed on the initial module import and is superseded by the correction commit, not hidden.

### Global width mechanism

The new native `global_width` operator appends whole attention heads while retaining the existing per-head dimension. It creates append-only parameter segments for token embeddings; Q/K/V/O attention pathways; attention and feed-forward normalization; peer in/out bridges and branch norms; router inputs; final normalization; and LM-head inputs. Legacy parameters keep their names, shapes, values and object identities. New-input blocks into old output rows start at zero; new output rows are trainable. RMSNorm is evaluated independently per original/new hidden segment so the original RMS denominator is preserved. RoPE caches and per-head normalization dimensions remain unchanged because head dimension is held constant.

Before it returns a receipt, the disposable CPU FP32 graph must match pre-expansion logits, the original hidden prefix, auxiliary loss and routing weights within the configured tolerances. Parameter cost is computed from live layer/head/peer/router dimensions, rather than a fixed 617M parent constant. The checkpoint manifest stores hidden segment sizes and deterministic seeds; `VincentNativeLM` reconstructs those segments, expanded peer blocks are rebuilt at their base width and extended, then a strict state-dict load is required. The Unified path rebuilds its paged Adam optimizer and migrates old moment tensors and clocks to their unchanged parent parameters; only the new parameters are selected for adaptive training.

Global expansion explicitly rejects root-level V2 overlay/residual modules and LM-head pre-hooks rather than silently producing incompatible callback dimensions. Optional unified-memory blocks require an explicit extension method. Combined V2-overlay-plus-global-width composition is therefore still unsupported.

### Trust and authorization

`experiments/vincent_unified/trust_registry.py` verifies an externally root-signed versioned registry of Ed25519 owner/evaluator public keys. It checks distinct roles, canonical evidence bytes, signature domains/nonces, key validity/expiry/revocation, monotonic registry version, and a protected external receipt callback. Accepted nonces are committed atomically to an owner-only SQLite ledger with FULL synchronous durability. Registry rotation and revocation are represented by a new root-signed registry version. No private keys, signing APIs, production trust root or substitute approvals are created in this repository. The external root, registry service and receipt/custody verifier are still not provisioned.

### What has and has not been validated

The new automated tests use synthetic native fixtures for repeated expansion, preservation of the 27-bank/56-block topology, exact added-parameter inventory, checkpoint reconstruction, optimizer moment/clock migration, fail-closed overlay composition, Ed25519 dual-role verification, registry rotation/revocation and nonce replay. These are engineering contract tests only. They do not use actual 617M private weights, approved data, training, independent acceptance panels or held-out coding/reasoning/retention measurements.

The known base inventory remains 617,426,443 semantic coefficients, 27 banks and 56 blocks from the already-completed read-only diagnostic `1000977301944774`. No actual model was expanded or trained by V3, so no before/after native parameter inventory or intelligence gain is claimed. The diagnostic must not be repeated.

### Remaining external gates

- Workspace-level Databricks visibility/standing policy, ACL/runner identity, inventory scope and free-compute attestations are still HOLD; the available MCP has no workspace-owner attestation writer.
- All 29 registered datasets remain pending/unapproved; eligible dataset-backed A0–A4 training experiments remain zero.
- The protected independent owner/evaluator trust roots, authoritative run/data/checkpoint receipt service, persistent POSIX/CAS storage and independent lease/custody are not provisioned.
- The GitHub runner used by this contract workflow is standard hosted CPU and free for this repository's CI route; this does not confer Databricks workspace authorization or dataset admission.
- No GPU/paid compute, production activation, main merge or Qwen480 modification has occurred.

Accordingly, V3 is a partial implementation and its claims must stay bounded by the terminal GitHub CI result. Synthetic parity is not neural intelligence improvement.


## V3 terminal validation addendum — 2026-12-20

Initial V3 contract CI `50576832062` failed on the first implementation commit because Unified imported a nonexistent sibling module. The import and coefficient accounting were corrected in `e9c64882eb01903a658bcddd27c0c05fc705ff68`. The exact-source V3 growth workflow [50577222311](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50577222311) and reviewed-research workflow [50577222336](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50577222336) then both completed SUCCESS. Retrieved logs show 3/3 global-width tests and 2/2 trust-registry tests passed, along with the existing integration and architecture suites. V2 recovery CI [50574492860](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50574492860) remains SUCCESS.

Notebook `notebooks/research/cpu_adaptive_growth_v3_contracts.py` was added at `0de2761428620bb43747fcada2e430f315ec18f6`. Its immutable-source hash is `d296b2bf65646a53f1326093a3a64e8841e690eb2f9cdfe042df1459cbb41abb`; review digest is `e8d43e13c879c50feb69f32529dc1bcd4ed6baf23554ef667d6ede6a550202e7`. Owner-push reviewed workflow [50577508885](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50577508885) completed SUCCESS. Databricks read-only CPU admission returned READY for `research-cpu-v1`, with CPU accelerator, no paid compute and no timeout override. The exact reviewed notebook was submitted and completed:
- Job `821769521373609`; run `990475129695682`; task `175544950382583`.
- Terminal state `TERMINATED / SUCCESS`; report `V3_CPU_CONTRACT_PASS`.
- Task execution 38,000 ms; `cpu_only=true`, `a10=false`, `paid_compute=false`, no quota denial.
- Terminal reconciliation `TERMINAL`, `executable=false`.

The CPU notebook runs only synthetic global-width and trust-registry tests. It did not read private model weights, datasets or checkpoints; it created no candidate and made no quality/promotion claim. This independently exercises synthetic contracts on the free Databricks CPU route, not actual 617M intelligence.

All actual-native blockers remain: do not repeat the existing read-only diagnostic; baseline remains 617,426,443 coefficients/27 banks/56 blocks. No V3 actual-model expansion, training, before/after inventory or coding/reasoning/learning/retention score exists. All 29 datasets remain pending/unapproved. Generic Databricks workspace standing-policy/ACL/inventory attestations remain HOLD even though the separate scoped CPU test route was READY. External root-key registry, independent receipt/custody service and protected POSIX/CAS/lease custody remain absent.

V3 remains a PARTIAL implementation: synthetic architecture migration, checkpoint reconstruction, optimizer-state transfer and trust-verification contracts are tested, but actual-checkpoint migration, held-out scientific comparison and autonomous cumulative lifecycle are not complete.
