# Databricks shared checkpoint protocol v2.0.0

Date: 2026-12-24 IST  
Status: Retained regional Files API 3.0 adapter contract; offline-only, not the active or approved workspace sync path.


## Current integration status (2026-12-24 IST)

This document describes the separate regional Files API 3.0 adapter implemented in `vincent/checkpoint_sync.py`. It is **not** selected by the active native coordinator factory and is not verified/authorized for this workspace or proven zero-cost. Do not configure or invoke it for checkpoint synchronization.

The active factory path is `run_native_coordination_step` -> `checkpoint_storage_from_environment` in `vincent/delta_checkpoint_store.py`, which selects the dedicated service-principal Files API 2.0 `DeltaVolumeStorageAdapter` when all required M2M settings are present. See `DATABRICKS_DELTA_CHECKPOINT_FALLBACK_20261224.md` for that path and the two synthetic live receipts. Neither adapter has synchronized the native 617.43M checkpoint, and the immutable base is not proven present in the dedicated Volume.

## Purpose and ownership

This protocol is a storage-integration layer around AntiGravity's existing native expansion, progressive-unfreezing and signed scientific-acceptance work. It must not replace the native controller or weaken its mandatory HMAC-bound `AcceptanceReceipt`. The shared Unity Catalog Volume is intended to hold one immutable base plus versioned incremental training state, with a single active pointer.

## Object layout

```text
/Volumes/<catalog>/<schema>/<volume>/
  active_pointer.json
  versions/
    <version>/
      weights.pt       # only for the immutable original base
      delta.pt         # changed and newly expanded tensors
      optimizer.pt     # changed/persisted optimizer state
      rng_state.pt     # continuation RNG state
      manifest.json    # immutable lineage and integrity record
      promoted.json    # non-authoritative audit receipt when promoted
```

The original 617.43M-coefficient checkpoint is a protected immutable reference. It is not uploaded or overwritten by this PR. Once the base exists in the Volume, new versions contain only deltas and state needed for exact continuation.

## Conditional storage contract

The adapter uses Databricks Files API 3.0 at `/api/3.0/fs/files`:

- Immutable object creation is `PUT` with `If-None-Match: *`.
- Active-pointer replacement is `PUT` with the exact ETag returned by the preceding `GET`, in `If-Match`.
- A failed precondition (HTTP 412) is a hard concurrency conflict. A missing target (HTTP 404) during an `If-Match` write is also normalized to a compare-and-swap conflict. Callers must re-read and reconcile; never retry with a stale or fabricated ETag.
- Upload requests include `Content-Length`; storage ETags are read from the service response.
- Files API 3.0 requests use the workspace regional storage hostname (for example, `<workspace-id>.storage.<region>.<databricks-domain>`) via `DATABRICKS_FILES_API_HOST`, not the ordinary workspace `DATABRICKS_HOST`.
- Before a nested immutable upload, the adapter creates its parent with idempotent `PUT /api/3.0/fs/directories/Volumes/<catalog>/<schema>/<volume>/<parent>/`.
- Files are addressed only below the configured `/Volumes/<catalog>/<schema>/<volume>` root.

This is the documented conditional-write contract for Databricks Files API 3.0. The code's local HTTP server exercises the request contract, but it is not a substitute for a live Unity Catalog workspace test. A live adapter must use a separate dedicated Volume for Vincent shared synchronization, not the candidate Volume used by Claude. Claude's `controller_v1` ledger, `inflight.json`, and cumulative chain states are explicitly excluded and must never share the active pointer.

Files API 3.0 is Beta as of 2026-12-24. A workspace admin must enable the **Files API V3 with Large File Upload Support** preview from the workspace **Previews** page if it is not already enabled.

## Credential boundary

Production access requires a dedicated least-privilege `DATABRICKS_CHECKPOINT_TOKEN` with the required Volume read/write privileges. It is intentionally distinct from `DATABRICKS_TOKEN`, which may authorize inference. The checkpoint adapter fails closed if the dedicated token is missing; no fallback is allowed. Model-generated code never receives the credential. Files API 3.0 uses the regional host from `DATABRICKS_FILES_API_HOST`, validated as HTTPS with the `.storage.` hostname marker, and the Volume root is fixed at adapter construction.

## Integrity, lineage and recovery

- Base weights are create-only. Repeating initialization is accepted only for the same active base version and exact tensor hash.
- Candidate versions are immutable and parent-linked. The manifest records model tensor inventories, expanded keys, optimizer/RNG hashes, architecture metadata, training step and protocol version.
- Reconstruction checks each parent hash, delta hash, key inventory and reconstructed tensor hash. Training restoration checks optimizer and RNG payload digests.
- A candidate records the active parent's generation at creation. Promotion requires its direct parent, parent hash, parent generation and current active pointer ETag all to match.
- Active-pointer updates use service-side compare-and-swap. Concurrent contenders cannot both replace the same pointer. Monotonic generation counters prevent an old candidate from being re-promoted after rollback (ABA).
- Interrupted immutable writes can resume only when the existing artifact is byte-identical or its tensor payload hash matches. A conflicting artifact fails closed.
- Rollback remains disabled unless the live-promotion feature flag is explicitly enabled; rollback targets must be verified ancestors and the pointer generation increases.


## Exact serialized artifact integrity

The manifest records `base_blob_sha256` and `delta_blob_sha256` for the exact serialized `.pt` object bytes. Reconstruction verifies those digests before calling the tensor deserializer, in addition to per-tensor hashes and key inventories. This was added after CI demonstrated that trailing bytes could be accepted by the deserializer while leaving the reconstructed tensors unchanged.

## Version compatibility and acceptance

Protocol 2 reads legacy 1.1 manifests with an explicit legacy version default. Legacy candidates without a parent-generation fence cannot be promoted under v2; create a new child candidate from the verified active parent instead. Promotion still requires the current mandatory HMAC-signed acceptance receipt and signing key. This protocol does not independently authorize promotion and does not enable production promotion.

## CI coverage

`tests/test_checkpoint_sync_v2.py` adds 17 CPU contracts for immutable base behavior, exact fresh-adapter restoration, optimizer/RNG state, scalar/BF16/quantized hashing, interrupted writes, corruption rejection, HMAC receipt binding, competing candidates, ABA rollback and a local Files API 3.0 ETag HTTP fixture. The unified workflow also runs AntiGravity's `tests/test_native_expansion_and_sync.py`. Verified 2026-12-24: run 51575942273 passed all 17 checkpoint-v2 tests and the 3 native checkpoint tests. The run covered a local Files API-compatible HTTP fixture, not a live Databricks workspace. A subsequent documentation/history rebase onto main 829425e075a80fc0715f66b4fda79c7cafd67564 requires a fresh PR CI run.

## Live verification state and blockers

As of 2026-12-24, the connected Databricks identity reports checkpoint scope present but checkpoint file permission absent. The authorization diagnostic reports no file access attempted. No dedicated checkpoint token, Volume ACL confirmation, approved storage plan, genuine Databricks upload/download, cross-run restoration or cross-agent access was available. No temporary access was revoked.

The one-shot external coding candidate was independently exercised via Databricks model serving and network-disabled CPU validation, but that is a separate task-level result, not checkpoint-store verification. Its provider billing status is unverified. The separate external-coding standing policy passed the task-004 live-validation predicate and is enabled for policy-admissible public research; this does not grant checkpoint storage access or authorize checkpoint promotion.

Before production use, obtain the scoped Volume ACL and dedicated token, then independently verify real GitHub-to-Volume writes, a separate execution's exact reconstruction, authorized cross-agent reads, conditional-write conflict behavior and rollback. Verify that the runner/compute path is genuinely free. Only then consider retiring temporary V9B checkpoint access.


## Final CI receipt (2026-12-24)

Source/test head `51e124f6645b455a8c15b0f32b2ec8688b07720b` passed run [51576917429](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51576917429). The contract log records 17/17 checkpoint-v2 tests and 3/3 AntiGravity native checkpoint tests, including missing If-Match target behavior (HTTP 404). This is local-fixture and GitHub CI evidence only; no live Databricks Volume access was available.
