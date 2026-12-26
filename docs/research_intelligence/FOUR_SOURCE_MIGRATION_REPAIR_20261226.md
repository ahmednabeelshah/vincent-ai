# Four-source migration — independent PR #143 continuation (2026-12-26)

Base: 42de0d416f8e5303e8f9fa7839680966cce1c712. Isolated research branch; no main merge, deployment or private checkpoint modification.

## Verified offline changes
- Require exact slot and physical tensor/scale coverage derived from parent metadata; verify actual parent and overlay bytes, shape/dtype, pinned-source receipts, and disjoint source ranges. Reject missing, extra, duplicate, unclassified and forged coverage; reject partial publication and overlapping paths. Non-default unmapped SSM state fails closed rather than being relabeled.
- Verify candidate in temporary directory before rename; preserve hash-bound full stage receipt and validate published tensor bytes. Rollback requires the unpromoted candidate receipt and intact parent.
- Resume allocator from hash-verified per-slot receipts, not a possibly stale allocator checkpoint; roll back in-memory reservations for failed slots.
- Separate slot routing identity from source repo and restore expanded banks by slot. Stream shard tensors into fresh graph, checking exact key, shape and dtype. Native validation uses the actual graph rather than an embedding/head proxy.
- Nine synthetic/stdlb regression tests passed locally, including 27-slot/56-metadata-block cross-job resume, allocator crash recovery, missing/forged/duplicate receipts, unsafe publish and rollback. Original V9B not available; PyTorch/safetensors absent locally. Native graph changes are syntax-checked only; require actual CPU runtime and acceptance tests. Synthetic fixture does not prove 56 real expansion tensors, actual source extraction, fidelity, retention, or intelligence.

## Admission and custody
Read-only Vincent MCP capability/connection checks: OAuth verified; standing policy invalid (reviewed, cpu_tests_passed, runner_acl_verified, free_compute_verified, legacy_launches_retired, inventory_scope_attested missing). Parent vault listing returned native_sampled_recovery_v9b and native_unification_inputs_v2; sync inventory/manifest requests returned INVALID_ARGUMENT. Checkpoint read scope is not write authority. No remote jobs, GPU, paid fallback, grants, or checkpoint writes were made. Dedicated writer and durable staging location remain unverified. A shape-compatible slice is not evidence of semantic equivalence or native improvement. Require strict real inventory, independently validated source/license evidence, full CPU graph restoration, untouched-parent checks, controlled retention and held-out evaluation before promotion.

## Follow-up receipts
- Repair commit 9cfb3e8ab16469b3d59e98b459f64c1a2868942f, draft PR #145. All nine changed files independently read back. Reviewed-research CI 51909275185 and CPU-contract CI 51909275206 both passed.
- Reviewed migration notebook digest 46da8919152f0f810701f9be12d8f0c05abdf5c7d34b6f860efe5235d9faafff; CPU prepare READY, paid_compute=false, both timeouts zero, no existing job, no compute submitted. This is not execution: default mode attempts publication, so it was not submitted.
- The Databricks Free Edition console showed the existing dedicated service principal vincent-checkpoint-sync with READ VOLUME and WRITE VOLUME on vincent_checkpoint_sync; it then explicitly refused automated browser control. No grants changed. Parent access by this identity and actual job Run As remain unverified.
- Separate read-only preflight notebook inspects pinned actual parent inventory without extraction, external model downloads or file writes; missing physical blocks/non-default unmapped SSM state/count mismatches produce HOLD. Ten local synthetic tests now pass. Request new exact-commit CI and read-only CPU admission separately.
