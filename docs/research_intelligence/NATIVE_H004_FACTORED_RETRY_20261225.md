# Native H-004 repair: one bounded Factored-RMS retry

Date: 2026-12-25
Branch: `research/native-h004-factored-retry-20261225`
Purpose: repair a completed but inconclusive native optimizer trial without bypassing the existing V9B checkpoint lease or continuation controls.

## Verified native evidence

The immutable native state branch `research/vincent-frontier-autonomy-state` contains:
- H-003 `BASELINE_MATCH` on the exact V9B release ID 484448688, with 617,426,443 semantic coefficients, 27 banks, 56 expansion blocks, verified asset/checkpoint inventory and zero checkpoint writes.
- H-004 Muon result `NAT-H-004-NATIVE`, parent run `51615202611`, `actual_model=true`, 3 seeds × 12 paired tasks per seed, finite, checkpoint writes 0.
- Baseline exact-correct mean 0; candidate exact-correct mean 0; paired deltas [0, 0, 0], 95% CI [0, 0].
- Baseline held-out CE 1.673022; Muon CE 1.897291, delta +0.224269, ratio 1.133959.
- Baseline training time 65.7429 s; Muon 68.2399 s, approximately 3.8% slower.
- Muon optimizer state ratio 0.5 versus FP32 AdamW.

This is an INCONCLUSIVE native result, not evidence that every Muon variant is invalid. It does show that this specific MuonLite configuration failed to establish a quality gain and was slower. The code uses a 0.02 Muon learning rate versus 0.0003 for Adam, normalized momentum for every parameter rank, and three Newton-Schulz iterations for eligible matrices. The learning-rate and parameter-group choices were not independently tuned. The observed quality and time regression are scientific/optimization failures of this formulation, not a checkpoint-integrity failure.

The H-006 workflow attempts after this result returned `PREVIOUS_NATIVE_STAGE_NOT_ACCEPTED`, `actual_model=false`, and zero checkpoint writes. They did not access native weights or run H-006.

## New candidate

The next candidate is the existing Adafactor-style `FactoredAdamW` implementation from `vincent/frontier_autonomy/cpu_engine.py`, adapted to the native Trainer protocol as `FactoredRMSAdapter`.

Important semantic qualification: the underlying implementation stores factored second moments and does not implement a first moment. It is therefore described as factored RMS/Adafactor-style, not claimed to be mathematically equivalent to AdamW.

The adapter:
- uses the existing implementation and its `beta2=0.999`, `eps=1e-8`, and decoupled `weight_decay=0.01`;
- updates only parameters with gradients in the Trainer's active partition;
- reports actual tensor state bytes and a shape-derived state capacity;
- rejects missing/nonfinite gradients and nonfinite updated parameters;
- clears active gradients and optimizer state on close;
- never writes to or modifies the parent checkpoint.

H-003's native constant-gradient mechanics probe measured FactoredAdamW step time 0.1084 s versus FP32 AdamW 0.2241 s, and state 2,442,592 bytes versus 588,690,052 bytes. These are native-shaped optimizer mechanics only, not a training-quality result. The new H-004-FACTORED stage is the first proposed matched learning/retention test of this method on the actual native model.

## Acceptance criteria

Three paired seeds, same immutable checkpoint, training rows, held-out rows, batch order, task prompts and CPU runtime:
- 95% CI lower bound for exact-answer delta >= -1.5 percentage points (non-inferiority; genuine measured improvements are allowed);
- held-out CE delta <= +0.10;
- actual optimizer state <= 10% of FP32 AdamW state;
- candidate training time at least 2% faster than AdamW;
- finite losses, gradients and parameters;
- exact checkpoint provenance and inventory verified, zero checkpoint writes, zero publication.

Reject if finite/integrity checks fail, the exact-answer CI lower bound is below -1.5 pp, retention CE delta exceeds +0.25, state ratio exceeds 0.10, or candidate is slower than baseline. Otherwise leave INCONCLUSIVE unless all acceptance conditions pass. No speed-only acceptance.

## Gate and retry semantics

- Existing H-003 -> H-004 -> H-006 order remains intact.
- Only a complete, integrity-verified, finite, three-seed H-004 result with status INCONCLUSIVE can trigger one H-004-FACTORED attempt.
- H-004-FACTORED must independently pass the strict acceptance criteria before H-006 can run.
- A failed, rejected, or inconclusive H-004-FACTORED attempt is terminal. No recursive retries.
- Each transition is bound to the exact latest parent run ID; stale or cross-run receipts fail closed.
- H-003 must remain accepted; the exact release ID, asset count, coefficient count, bank/block inventory, parent run binding, authorization expiry, checkpoint immutability and ephemeral cleanup checks remain mandatory.
- The existing workflow is reused. No new scheduler, runner, checkpoint, data source, cache, artifact, deployment or Databricks job is introduced.


## Verification receipt

- Code/test commit: `d80a1701a209253b120a22b0094af3890694bcc7`.
- GitHub Actions PR run `51735183380`: SUCCESS.
- Contracts job: SUCCESS. Native continuation suite: 20/20 tests; H-003/native budget suite: 8/8 tests. All other repository contract suites in that job passed.
- Offline isolation, output, admission, publish and receipt jobs: SUCCESS.
- Native continuation admission and native checkpoint work were correctly skipped on the PR event. This run is not a native-weight experiment.
- Push-side reviewed-research run `51735178678` stopped at the required “exactly one immutable CPU notebook review trailer” gate; frozen regression and authorization checks were skipped. No review trailer was fabricated.
- Main remains at `17398418c3261cb3055dd06bd778d9bb35cb638b`; native state remains at stage index 2 with H-004 `INCONCLUSIVE`. No native H-004-FACTORED receipt exists yet.
- The PR remains draft and unmerged. Native execution can occur only after protected-path review/merge, through the existing authorized main workflow and the existing V9B lease.

## Implementation and verification

Files changed on this branch:
- `experiments/v9b_r3/native_factored_optimizer.py`
- `scripts/vincent_native_v9b.py`
- `scripts/vincent_native_v9b_continuation.py`
- `scripts/vincent_native_v9b_diagnostics.py`
- `tests/test_vincent_native_v9b_continuation.py`

The PR validation must verify the adapter's active-partition behavior, state accounting, cleanup, exact script-digest-bound partial progress, one-shot retry, and accepted-only H-006 transition.

This branch is not merged. Until the protected-path PR is reviewed and merged, the existing main workflow will continue to block H-006 after the current H-004 INCONCLUSIVE receipt. No new native run has been claimed or dispatched by this change.
