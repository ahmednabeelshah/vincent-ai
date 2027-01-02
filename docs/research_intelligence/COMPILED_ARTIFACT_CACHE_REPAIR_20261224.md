# Compiled artifact cache repair, 2026-12-24

## Recovery evidence

Read the recovery report, current branch handoff, PRs #66 and #67, and workflow run 51493577944. The rejected candidate from run 51493577944 was not re-inferred or republished. Its preserved failure modes were: malformed/truncated unified-diff hunk, cache keys that ignored tensor values, incomplete put_artifact, and no BridgeFolder integration.

PR #66 (merge 8cb99844f3d978d39798291e7badc7dd0a7ee609) fixed the explicit candidate-ready output consumed by the CPU-test job. PR #67 (merge 0bcdfd663da68ec943106ddc6840d94f4b47f939) added hunk-body count validation and its regression test. Run 51493577944 showed the original proposal/review succeeded, CPU test skipped, and publish step did not publish.

## Repair implementation

Draft PR [#68](https://github.com/ahmednabeelshah/vincent-ai/pull/68), branch research/compiled-artifact-cache-repair-20261224, based on research/cpu-bridge-folding-20261223.

- Added vincent/neural_fusion/compiled_artifact_store.py.
- Cache keys hash sorted tensor names, dtype, shape, every tensor byte, and canonical build metadata. BridgeFolder identity includes bridge matrices, frozen matrices or quantized weights and scales, branch kind, compute dtype and cache format.
- Cache payloads use one self-contained file with a schema manifest and SHA-256 payload checksum. Reads validate source-key binding, schema, requested metadata, payload checksum and tensor dtype/shape manifest. Deserialization uses torch.load(weights_only=True).
- Writes use a same-directory temporary file, flush/fsync, atomic os.replace, and best-effort directory fsync. A partial entry is never visible as a completed cache file.
- BridgeFolder(..., artifact_store=...) is explicitly opt-in. Default operation remains in-memory only. Cache contains derived folded CPU tensors only; original parameters, buffers, state_dict, optimizer state and checkpoints are not modified.
- Added synthetic tensor tests, corruption tests, dtype round trips, source-content key tests and a synthetic BridgeFolder reuse/invalidation test.
- Added an isolated GitHub Actions CPU-only workflow with read-only repository permissions and no provider credentials.

## Independent CPU verification

GitHub Actions PR run [51511023050](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51511023050), head d3289db1038582e9eb47fc7ed34dc0352075e040, completed SUCCESS on ubuntu-24.04, CPU-only, pinned PyTorch 2.11.0+cpu:

- tests/test_compiled_artifact_store.py: 9 passed.
- tests/test_bridge_fold.py: 12 passed.
- Total: 21 passed, including the complete existing synthetic bridge-fold contract suite and new persistent-cache integration.

This is synthetic CPU software validation only. It is not evidence of actual Vincent model inference, native quality improvement, production readiness or cost coverage for Databricks inference.

## Gates and preservation

- PR #68 remains DRAFT and unmerged for human review.
- No Databricks inference, task claim, correction call, candidate artifact publication, or recurring workflow activation.
- Databricks billing/free-inference coverage remains unverified; ₹0 budget is unchanged.
- Original model, checkpoints, 27 neural banks, 56 expansion blocks, Claude controller/watcher, provider routing/quotas, existing schedules, production and main remain untouched.
- Next gate: human review of PR #68 and any requested changes. Any later Databricks inference requires separate renewed authorization and verified no-cost coverage before a request is sent.


## PR #68 review fixes (2026-12-24)

Addressed all three requested review areas on the same draft PR branch.

1. **Warm-cache training parity:** Added cold-populate/warm-load tests for FP32 and FP64. They cover forward outputs, every named parameter gradient (including None parity), BridgeFolder.unfold(), two AdamW optimizer steps, content-driven cache refresh after parameter updates, and mixed requires_grad states across slice and matrix_proj. The slice case explicitly checks that the folded matrix retains gradients when only the output bridge is trainable.
2. **Path and symlink safety:** The store pins its cache directory using a directory file descriptor opened with O_DIRECTORY|O_NOFOLLOW. Entry reads use openat semantics with O_NOFOLLOW|O_NONBLOCK, then fstat regular-file validation. Writes reject existing symlink/nonregular entries, create exclusive no-follow temporary files relative to the pinned directory, fsync, and use descriptor-relative atomic rename. A raced symlink is replaced as a directory entry, never followed. Tests cover a symlink to an outside file, FIFO entries, and a symlinked root.
3. **Non-pickle serialization:** Replaced torch.save/torch.load with safetensors.torch.save/load. The existing dependency lock already pins safetensors==0.7.0; no dependency or compute spend was added. The schema manifest, source-content key binding, SHA-256 payload checksum, dtype/shape manifest, and malformed-payload rejection remain in place. No pickle serialization/deserialization remains in the cache store.

### Final independent CPU CI

GitHub Actions PR run [51512555442](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51512555442), head eece37830295033d8646196152dc2eaf9ce563d3, completed SUCCESS on ubuntu-24.04, Python 3.12, pinned PyTorch 2.11.0+cpu:

- tests/test_compiled_artifact_store.py: **13 passed**.
- tests/test_bridge_fold.py: **14 passed**.
- Total: **27 passed**.

The first CPU attempt exposed two test-fixture mistakes (the symlink/FIFO test used an arbitrary key inconsistent with the synthetic tensor). The fixture keys were corrected to valid content hashes, then the complete PR workflow passed. No implementation failure remained in the final run.

PR #68 remains DRAFT and unmerged pending independent reviewer re-review. No Databricks inference, task claim, candidate publication, schedule activation, checkpoint mutation, original-model modification, Claude controller/watcher change, provider quota/routing change, or production/main change occurred. Additional expenditure remains ₹0.
