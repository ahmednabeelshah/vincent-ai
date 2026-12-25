# Native Adaptive Intelligence Audit (2026-12-25)

## Scope and disposition

This is a source-level audit of the current `main` revision `6fbafafdfef2690e5437381f20b1fbf326890299`, not a native-weight experiment. No checkpoint bytes were read, no weights were modified, no Databricks job was submitted, and no candidate was promoted.

The native mechanisms are **IMPLEMENTED as prototypes**, but actual native-weight activation is **NOT LIVE VERIFIED** and scientific acceptance is **NOT ESTABLISHED**.

## Verified access and custody boundary

- Repository `ahmednabeelshah/vincent-ai` is public.
- Issue #86 states that the Databricks OAuth token contains a checkpoint scope claim but lacks the dedicated checkpoint permission. No checkpoint file read was attempted.
- Issue #86 also records synthetic Files API 2.0 concurrency and cross-run restore receipts (runs `51589805017` and `51590262973`). These establish a synthetic storage protocol only, not the presence, lineage, or readability of the immutable 617M native base.
- The registered Claude CPU research run `422269984476165` is now terminal SUCCESS. Its retrieved report explicitly sets `quality_claim_allowed=false` and `promotion_allowed=false`; its results are not evidence of native Vincent weight training.
- The temporary V9B exception in `AGENTS.md` authorizes read-only checkpoint use on the existing GitHub-hosted CPU workflow, forbids checkpoint writes, and excludes Databricks execution. It expires 2027-01-01 00:00 IST.
- No permission diagnostic, synthetic receipt, or successful unrelated run substitutes for a fresh exact native checkpoint custody proof.

## Source-level deficiencies independently confirmed

1. **MSE is mislabeled as intelligence accuracy.** `evaluate_heldout_and_retention` in `vincent/frontier_autonomy/native_coordinator.py` computes MSE for both held-out and retention batches. `heldout_gain_pp = (pre_mse - post_mse) * 100` is then recorded as `intelligence_gain_pp`. This is not reasoning accuracy or percentage-point gain.
2. **Retention is not cross-entropy.** The same evaluator computes retention MSE, despite fields and acceptance language naming it retention CE.
3. **Throughput baseline is self-comparison.** `baseline_tokens_per_sec` and `cpu_tokens_per_sec` are both assigned the same candidate `tokens_per_sec`, forcing an efficiency ratio of 1.0 for positive throughput.
4. **Acceptance is not statistically meaningful.** The coordinator accepts when a single aggregate MSE-derived value is positive and retention delta is at most 0.10. There are no paired multi-seed reasoning accuracy estimates, confidence intervals, prespecified minimum effect, or multiple-comparison control in this path.
5. **Synthetic/local fallback can be mistaken for native execution.** The coordinator defaults to `LocalFixtureStorageAdapter`, initializes a base checkpoint from caller-supplied `model_tensors` when no active version exists, and accepts a caller-supplied `base_model`. The function does not itself establish authenticated native checkpoint provenance or prove that the loaded model's complete native tensors are those being optimized.
6. **Expansion can bypass measured quality gain.** `AdaptiveCapacityAllocator.evaluate_expansion` expands when either the purported intelligence gain reaches threshold **or** a gradient/saturation heuristic exceeds 0.5. The latter can trigger capacity growth without demonstrated held-out task improvement.
7. **Candidate receipt is not independent.** The coordinator fabricates a receipt ID from candidate version and step, sets `scientific_acceptance` from the same weak local metric, and saves a candidate. This is not the independently authenticated, hash-bound receipt required by `promote_candidate`.
8. **Promotion remains fail-closed.** `IncrementalCheckpointSync.live_promotion_enabled` defaults to false, and `promote_candidate` rejects while disabled. This safeguard must remain. The current code must not be changed to enable unconditional promotion.

## Implementation status

| Mechanism | Status | Evidence boundary |
|---|---|---|
| Adaptive functional fusion / capacity allocator | TESTED (synthetic CPU fixtures; no native checkpoint access) | Task-conditioned gates, interference penalty; expansion requires prior paired-seed acceptance and independent RSS |
| INT8-to-FP32 unfreeze and refreeze | IMPLEMENTED | Conversion/parity code exists; no authenticated native training |
| Incremental checkpoint protocol and CAS | IMPLEMENTED | Synthetic storage receipts exist; native base custody and ACL not proven |
| Optimizer/RNG state serialization | IMPLEMENTED | Serialization/restore code exists; native cross-job restoration not proven |
| Native forward/backward/optimizer path | TESTED (synthetic CPU fixtures; no native checkpoint access) | Explicit fixture mode; native mode requires authenticated signed custody manifest and exact architecture |
| Reasoning accuracy and retention CE evaluation | TESTED (synthetic CPU fixtures; no native checkpoint access) | Exact-answer/rubric task scoring plus classification accuracy; independent retention token CE |
| Matched control/treatment throughput, latency and RSS | TESTED (synthetic CPU fixtures; no native checkpoint access) | Five-seed paired arm runner; isolated RSS callback required; single-run coordinator remains diagnostic only |
| Statistical acceptance | TESTED (synthetic CPU fixtures; no native checkpoint access) | Five unique paired seeds, Student-t 95% CI, exact reasoning accuracy option, retention CE/accuracy, throughput and RSS gates |
| 15-minute native research lane | TESTED (synthetic CPU fixtures; no native checkpoint access) | Shared 5M/day and 2M/5h quota checks, lease/campaign gates, 900s cadence, dedup, recovery and Telegram adapter; live adapter binding unverified |
| Native weight training | NOT LIVE VERIFIED | No native checkpoint read or training receipt |
| Scientific acceptance | NOT ESTABLISHED | No valid native matched control/treatment result |

## Required experimental contract before native execution

1. Resolve exact immutable native base identity and lineage through an authorized read-only existence/manifest check. Do not read or transfer checkpoint payloads until the required permission is present.
2. Use the exact native inference/training entrypoint and verify tensor count, frozen/trainable partition, architecture metadata, and base digest against the authenticated checkpoint manifest. Fail closed on mismatch.
3. Freeze a task suite before training: held-out reasoning tasks scored by exact answer / rubric adjudication, plus a disjoint retention suite scored with token-level cross-entropy and retention accuracy. Do not substitute MSE for either.
4. Run matched control and treatment from the same immutable parent, data order, seeds, token budget, optimizer-step budget, and hardware/runtime. Treatment changes one prespecified mechanism only.
5. Use at least five paired seeds where the available CPU budget permits; report per-seed paired deltas, mean, standard deviation, 95% confidence interval, and a prespecified practically meaningful effect. If the interval overlaps zero or the minimum effect is not met, classify INCONCLUSIVE/REJECT.
6. Measure inference tokens/sec with warm-up and repeated timed windows on both arms using the same prompts, batch size, decoding parameters, and runtime. Measure peak RSS independently for each arm. Never derive the baseline from candidate timing.
7. Retention gate: report token-level CE delta and retention-accuracy delta; reject if either exceeds the prespecified non-inferiority margin. Keep task accuracy separate from CE.
8. Keep candidate writes isolated and immutable. Store optimizer, scheduler, scaler, RNG (Python/NumPy/Torch CPU), step, sampler/data cursor, and architecture metadata. Verify exact restore in a second independent job.
9. Require a separately produced, signed acceptance receipt bound to parent and candidate hashes, task-suite version, source commit, metrics, and statistical decision. Promotion remains disabled unless owner approval and independent verification are both present; rollback remains explicit CAS only.

## 15-minute research-lane requirements

The native lane must be distinct from the existing five-minute external coding workflow. It may coordinate every 900 seconds, but compute is conditional on fresh shared-lease, quota, custody, and authorization checks. It must:
- inspect previous native receipts and deduplicate hypothesis fingerprints;
- obtain hypotheses from the existing authorized DeepSeek route while enforcing the same shared Inferaft quota ledger and 900-second claim cooldown;
- exclude Claude-owned active campaigns and any active writer/compute lease;
- run at most one eligible experiment at a time;
- execute only a reviewed, owner-authorized CPU workload;
- independently verify aggregate receipts and adapt the next hypothesis;
- stop on missing permissions, quota telemetry/ledger uncertainty, resource exhaustion, or ambiguous terminal state.

No second scheduler, independent token allowance, Databricks submission, or external provider fallback is authorized by this audit.

## Authorization and remaining live gates

The owner explicitly authorized edits to protected native source, tests, workflows, AGENTS.md and HANDOFF.md on this isolated branch. This authorization is branch-scoped and does not authorize checkpoint payload access, Databricks job submission, live compute, promotion, deployment or merge to main.

- The exact Databricks diagnostic still reports the dedicated checkpoint permission missing. Recovery: have the Databricks workspace/volume administrator grant the exact Vincent checkpoint service principal `READ_VOLUME`, `USE_CATALOG` and `USE_SCHEMA` on the existing dedicated Volume; refresh its scoped OAuth token; rerun the checkpoint authorization diagnostic and require the dedicated permission claim before any payload read. Preserve write privileges as currently configured and do not touch Claude's Volume. Then verify immutable base/manifest identity and lineage using the owner-approved read-only path.
- Live compute still requires the exact owner-reviewed CPU notebook, successful pinned push CI with Vincent-Review trailer/digest, shared lease/quota readiness and the existing CPU prepare READY gate. No submission was made.
- Live DeepSeek adapter binding to this orchestration module remains unverified; no separate scheduler, quota or provider was created.
- Scientific acceptance and promotion remain separate. No native intelligence improvement is claimed.


## Implementation update on isolated PR #107 (2026-12-25)

The branch now adds a dedicated scientific evaluation module and replaces the coordinator's MSE-derived claims with classification accuracy and token-level CE. It adds repeated latency/throughput measurement, an isolated per-arm RSS callback contract, five-seed paired confidence intervals, and fail-closed acceptance. The native coordinator is explicitly fixture-gated unless a signed, custody-verified manifest proves the 617,426,443 coefficients, 27 banks and 56 blocks. Single-run candidates always have `scientific_acceptance=false`; no synthetic receipt is fabricated. Adaptive fusion uses task-conditioned gates and an interference penalty; optimizer policy and complete candidate overlay state are persisted. Expansion now requires held-out accuracy plus resource evidence; gradient pressure alone is insufficient. Checkpoint RNG persistence now includes Python, NumPy and Torch CPU state. The separate 900-second lane has offline orchestration, shared-quota/lease/campaign gates, deduplication, independent evaluation, candidate-only storage and reporting adapters.

**Evidence classification:** implementation and fixture tests verified; GitHub Actions run 51711907799 passed 26 tests at commit 214c4f0643722c64d4b11ecb33572c3578f1bb52; no native weights were accessed or trained; no live DeepSeek binding, Databricks compute, isolated native RSS or native scientific acceptance is claimed. Missing Databricks checkpoint permission remains a hard stop. Recovery procedure is recorded in HANDOFF.md.


## Final offline verification (2026-12-25)

GitHub Actions workflow **Native adaptive research offline validation**, run [51711907799](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51711907799), completed successfully on commit `214c4f0643722c64d4b11ecb33572c3578f1bb52`: **26 passed in 2.56s**. The job installed CPU-only PyTorch 2.6.0, NumPy 2.2.3 and pytest 8.3.5. These are synthetic fixture tests only. The separate reviewed-research workflow run 51711907770 failed at its immutable CPU notebook trailer check and skipped the downstream notebook admission tests; this branch does not submit a Databricks notebook, so that gate was not bypassed.


## CPU training optimization continuation (2026-12-25)

All five Issue #108 archived research files were read. The detailed method matrix, Claude run reconciliation and CPU benchmark contract are in [CPU_NATIVE_TRAINING_IMPLEMENTATION_20261225.md](CPU_NATIVE_TRAINING_IMPLEMENTATION_20261225.md).

Existing exact bridge folding is training-compatible: it reconstructs bridge gradients by the chain rule and keeps the source checkpoint/state_dict unchanged. Persistent compiled artifact caching is content-addressed, integrity-checked and opt-in. New CPU training utilities add bounded thread configuration, foreach AdamW fallback, a BF16 parity/speed gate and a staged four-arm benchmark with exact 50-step screening and at least five matched seeds. The selector optimizes positive reasoning/held-out gain per CPU-hour and gates retention CE, gradient/trajectory parity, RSS and checkpoint integrity. Speed alone cannot win.

Claude run 422269984476165 is terminal SUCCESS but explicitly has `quality_claim_allowed=false`, `promotion_allowed=false`, no completed candidates and one work unit remaining. Actual-parent fold run 986995079637521 measured 3.029x and 7.307x for the fold/gradient operation but performed zero optimizer steps. The separate 2.88x 250-step folded candidate failed preregistered trajectory tolerance. No end-to-end matched training speedup or native scientific acceptance is established.

The current Databricks capability still reports checkpoint scope present and dedicated permission absent after the authorized permission diagnostic. No Unity Catalog ACL grant action is exposed. No checkpoint payload read, native base transfer, delta write or Databricks job was performed. The CPU research workload does not require the checkpoint permission claim, but its owner-reviewed source, CI/review digest, PREPARE READY, shared lease/quota and separate submit authorization remain mandatory.

The five-minute controller remains the external-coding lane. Native research adapter binding is not activated until Claude/AntiGravity/DeepSeek lease state can be independently verified. No controller collision, new scheduler, quota or additional spend.


## Final CPU training integration and validation (2026-12-25)

- `FoldedCPUTrainer` is now integrated into `run_native_coordination_step`. It runs each objective through exact BridgeFolder fold/backward/unfold, validates finite gradients, applies the selected optimizer, and closes the folder before evaluation or checkpoint serialization.
- The native coordinator uses foreach CPU AdamW/SGD. Optimizer restore preserves the current CPU foreach policy instead of silently accepting a scalar policy from an older optimizer state.
- The native coordinator persists derived folded artifacts in the separate `work_dir/compiled-artifacts` content-addressed cache. This is derived compute state, not a checkpoint or weight destination.
- Training duration, sequence-token throughput and process high-water RSS are now reported separately from inference throughput. RSS is labelled `PROCESS_HIGH_WATER_NOT_ISOLATED`; it must not be represented as an isolated per-arm memory measurement.
- The four-arm harness now requires SHA-256 parent and data-order digests, screens all arms for exactly 50 steps, validates at least five matched seeds, applies a Bonferroni familywise 95% confidence interval, compares runtime variants within the same learning objective, and rejects mismatched parents/data order. It selects positive reasoning/held-out gain per measured CPU-hour, not speed alone.
- Offline CPU fixture validation on the latest code: 64 passed in 6.20s (run `51717270950`). Persistent cache contracts: 2 passed (run `51717270969`). Unified continuous research workflow: SUCCESS (run `51717981231`); offline external-coding isolation, admission and publish/receipt passed. Live Inferaft verification and native continuation admission were skipped, not bypassed.
- Reviewed-research workflow `51717154411` remains failed at the required `Vincent-Review` notebook trailer gate. This PR contains no Databricks notebook submission; the gate was not bypassed.
- These tests include synthetic small-model training and scaled full-topology fixtures. They do not constitute live 617,426,443-coefficient training or scientific acceptance.


### Final benchmark safety refinement

The benchmark receipt now requires `rss_scope=ISOLATED_ARM` in addition to positive peak RSS, immutable-parent digest and matched data-order digest. Process high-water RSS from the native coordinator is explicitly rejected as an isolated per-arm measurement. The real tiny CPU fixture executed the four 50-step screening arms but was correctly held before validation because its RSS was process-wide, not isolated. Deterministic synthetic receipts test the matched-seed/familywise selection logic; no native multi-seed benchmark or scientific acceptance is claimed.

Final branch validation: 65 passed in 9.44s (run 51717974884); 2 persistent-cache tests passed in 0.95s (run 51717981287); unified continuous research workflow succeeded (run 51717981231). The reviewed-research notebook trailer gate remains failed because no notebook was submitted and no review trailer was fabricated.
