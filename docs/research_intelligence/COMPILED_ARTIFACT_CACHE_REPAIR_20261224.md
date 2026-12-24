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
