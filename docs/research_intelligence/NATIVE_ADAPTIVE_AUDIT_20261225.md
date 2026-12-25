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
| Residual expansion bank / capacity allocator | IMPLEMENTED | Source exists; not validated on native weights |
| INT8-to-FP32 unfreeze and refreeze | IMPLEMENTED | Conversion/parity code exists; no authenticated native training |
| Incremental checkpoint protocol and CAS | IMPLEMENTED | Synthetic storage receipts exist; native base custody and ACL not proven |
| Optimizer/RNG state serialization | IMPLEMENTED | Serialization/restore code exists; native cross-job restoration not proven |
| Native forward/backward/optimizer path | TESTED via synthetic fixture | Explicit fixture mode; native mode requires authenticated signed custody manifest and exact architecture |
| Reasoning accuracy and retention CE evaluation | IMPLEMENTED | Classification accuracy and token CE are separate; fixture-tested |
| Independent throughput baseline | IMPLEMENTED (diagnostic) | Pre/post repeated throughput and latency; independent paired-arm acceptance API requires isolated callbacks |
| Statistical acceptance | IMPLEMENTED | Five unique paired seeds, 95% t interval and prespecified accuracy/retention/throughput/RSS gates |
| 15-minute native research lane | IMPLEMENTED / fixture-tested | Adapter orchestration, quota/lease/campaign gates, 900s cadence and dedup; live adapter binding unverified |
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

## Owner-review gates

The following remain protected by `AGENTS.md` and require the existing human review/approval: `vincent/native_expansion.py`, `vincent/progressive_unfreeze.py`, `vincent/checkpoint_sync.py`, `.github/`, `tests/`, native V9B scripts, `HANDOFF.md`, credentials, and checkpoint assets. This branch intentionally changes none of them.

## Next admissible actions

- Obtain a dedicated, narrowly scoped owner-approved checkpoint-read path for the exact native base, without broadening public-runner access or changing Claude's custody.
- Confirm the intended native runtime entrypoint and the existing authorized compute lane owner.
- Obtain owner review for the protected code/workflow changes and a separate exact-source CPU execution authorization.
- Only after the above, implement the evaluator and integration corrections, run regression CI, and prepare a native CPU candidate. No promotion is implied.


## Implementation update on isolated PR #107 (2026-12-25)

The branch now adds a dedicated scientific evaluation module and replaces the coordinator's MSE-derived claims with classification accuracy and token-level CE. It adds repeated latency/throughput measurement, an isolated per-arm RSS callback contract, five-seed paired confidence intervals, and fail-closed acceptance. The native coordinator is explicitly fixture-gated unless a signed, custody-verified manifest proves the 617,426,443 coefficients, 27 banks and 56 blocks. Single-run candidates always have `scientific_acceptance=false`; no synthetic receipt is fabricated. Adaptive fusion uses task-conditioned gates and an interference penalty; optimizer policy and complete candidate overlay state are persisted. Expansion now requires held-out accuracy plus resource evidence; gradient pressure alone is insufficient. Checkpoint RNG persistence now includes Python, NumPy and Torch CPU state. The separate 900-second lane has offline orchestration, shared-quota/lease/campaign gates, deduplication, independent evaluation, candidate-only storage and reporting adapters.

**Evidence classification:** implementation present; synthetic fixture tests are being run in GitHub Actions; no native weights were accessed or trained; no live DeepSeek binding, Databricks compute, isolated native RSS or native scientific acceptance is claimed. Missing Databricks checkpoint permission remains a hard stop. Recovery procedure is recorded in HANDOFF.md.
