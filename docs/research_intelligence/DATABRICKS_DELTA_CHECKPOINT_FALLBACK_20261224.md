# Vincent Delta checkpoint pointer fallback

Date: 2026-12-24 IST  
Status: isolated Files API 2.0 implementation with two successful live synthetic receipts; native base/caller integration remain unverified; promotion remains disabled.

## Dedicated storage and identity

- Service principal: \`vincent-checkpoint-sync\`.
- Volume: \`/Volumes/workspace/default/vincent_checkpoint_sync\`.
- Required Volume grants already reported by owner: \`USE CATALOG\`, \`USE SCHEMA\`, \`READ VOLUME\`, \`WRITE VOLUME\`.
- GitHub Actions secret: \`DATABRICKS_CHECKPOINT_CLIENT_SECRET\`.
- GitHub Actions variables: \`DATABRICKS_CHECKPOINT_CLIENT_ID\`, \`DATABRICKS_CHECKPOINT_VOLUME\`, and the existing \`DATABRICKS_HOST\`.
- OAuth uses workspace M2M client credentials at \`/oidc/v1/token\`, requesting only the \`files\` API scope. The client secret is never passed to generated code, written to artifacts, or logged. The inference credential is never read.
- Files API 3.0 is not used. The adapter uses Files API 2.0 on the existing workspace host.

## Storage protocol

Immutable checkpoint payloads remain in the dedicated Volume under the existing protocol layout (\`versions/<version>/weights.pt\`, \`delta.pt\`, \`optimizer.pt\`, \`rng_state.pt\`, and \`manifest.json\`). Every upload uses Files API 2.0 \`PUT /api/2.0/fs/files/<absolute-volume-path>?overwrite=false\`. A collision is never overwritten; callers read back and verify the exact serialized or tensor hash.

The active pointer is virtual to the existing \`CheckpointStorageAdapter\` interface and stored in a path-based, metadata-only Delta table rooted at:

\`\`\`
/Volumes/workspace/default/vincent_checkpoint_sync/_delta_pointer/
  _delta_log/
    00000000000000000000.json
    00000000000000000001.json
    ...
\`\`\`

This is deliberately not a registered Unity Catalog table and contains no data rows. The pointer JSON and its request hash are held in Delta \`metaData.configuration\` table properties. Each generation is an immutable Delta transaction-log commit containing a full metadata action and commitInfo. The Delta log's next version filename is the serialization point.

The protocol uses Delta's normal versioned transaction log rather than a read-then-overwrite:
1. Read the latest commit and derive an opaque expected token as SHA-256 of its exact bytes.
2. Validate the expected token, active generation, and \`previous_version\` parent against the caller's pointer.
3. Prepare the next Delta commit with generation + 1, pointer JSON, and deterministic request hash.
4. Create the next numbered commit file with Files API 2.0 \`overwrite=false\`.
5. If another writer created that version first, re-read the latest commit. Accept only an exact pointer payload match (idempotent retry); otherwise return a CAS conflict.
6. Readers resolve only the latest committed Delta metadata and validate the pointer hash before reconstructing immutable manifest ancestry and payloads.

No mutable pointer file, ETag, SQL warehouse, Spark job, Jobs API, scheduler, or compute is used. The Volume privileges already granted are sufficient for this path; no extra Delta table grants are requested. If a registered Unity Catalog table is later required, that is a separate design and requires an existing zero-cost SQL endpoint plus explicit table-level grants. Do not create or start a warehouse.

## Controller integration

\`checkpoint_storage_from_environment()\` selects the Delta Volume adapter only when all four required variables are present: \`DATABRICKS_HOST\`, \`DATABRICKS_CHECKPOINT_CLIENT_ID\`, \`DATABRICKS_CHECKPOINT_CLIENT_SECRET\`, and \`DATABRICKS_CHECKPOINT_VOLUME\`. Partial configuration fails closed instead of silently using local storage. With none present, existing local fixture behavior remains available for offline tests.

The existing \`run_native_coordination_step\` uses this factory when no adapter is injected. Its \`live_promotion_enabled\` default remains false. The original 617.43M checkpoint is not uploaded, copied, or modified by this integration. Candidate creation and exact restoration do not authorize promotion. The existing HMAC-signed AntiGravity acceptance receipt and promotion gate remain mandatory.

## Validation

- Offline HTTP fixture tests cover M2M token exchange (scope \`files\`), immutable create-only writes, Delta-log concurrent writer fencing, incremental tensor reconstruction, optimizer state, RNG state, and a fresh adapter instance.
- The existing unified PR contracts job includes a guarded live probe step for this exact same-repository branch, after offline tests, and performs a small synthetic checkpoint write/read against the dedicated Volume. It uses a unique \`verification/\` namespace and never touches the production pointer or original checkpoint.
- The Files API 2.0 directory-list response is parsed from its documented `contents` array. The live probe is intended to run twice in separate PR workflow runs: the first execution seeds a tiny synthetic base + delta; the next independent PR workflow run restores it from the same Volume and verifies exact tensor/optimizer/RNG state. Each run also races two writers in its own unique namespace and expects one commit and one conflict.
- This is not a full 617.43M checkpoint restore. It is a storage-protocol proof using small synthetic tensors. No model training, Databricks compute, SQL warehouse, CPU research job, GPU, or inference call is part of the probe.
- The workflow emits a redacted execution receipt only. No OAuth token, secret, authorization header, or model checkpoint bytes are printed.

## Explicit exclusions and remaining review

- Claude's Volume and paths are not read, listed, mounted, or modified.
- Existing native CPU and independent research workloads are not queried or submitted.
- Live promotion, rollback, production pointer mutation, and original checkpoint upload remain disabled.
- AntiGravity must independently confirm that a metadata-only Delta table and its \`metaData.configuration\` pointer property are compatible with the existing controller and acceptable under its checkpoint schema. If it requires a registered UC Delta table or row-based pointer, do not silently switch to SQL or provision compute.
- Files API 2.0 supports create-only uploads but not conditional overwrite. The correctness of pointer concurrency therefore depends on the service's atomic \`overwrite=false\` create behavior for the same Delta commit path. The local fixture is not proof of remote behavior; the live two-writer test is mandatory before integration.


Implementation validation status: live seed receipt is recorded below; the next independent PR workflow run must verify cross-run restoration.


## Live seed receipt (2026-12-24 IST)

- GitHub Actions run `51589805017` completed successfully: https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51589805017 . Head `e745035de4c549233f9176b6629d0a0cdff30dd5`.
- Authenticated service-principal M2M OAuth using the checkpoint client ID and the narrow `files` scope succeeded. Files API 2.0 Volume read/write succeeded on `/Volumes/workspace/default/vincent_checkpoint_sync`.
- Remote Delta pointer seed/readback succeeded. Two concurrent writers produced exactly one commit and one conflict; winning pointer generation 1. The race used a unique `verification/concurrency-<run>-<attempt>` namespace.
- A tiny synthetic base + incremental delta was written to `verification/cross-run`; a fresh adapter reconstructed 3 tensors, optimizer state, RNG state and training step 17 exactly. Reconstructed SHA-256: `c631e7e2049e063d59a2f4bc32bdfaf2148cee79d6f6d841f30c5b62b617f941`; optimizer SHA-256: `b2d1c65c25d0de06742b7c2df76b283b7437daaca8be58cfde238721cd0e0300`; RNG SHA-256: `0a60494e5393ad6912e64f366be72a1e8a8f9057515c21d8fc7606f0d9da2c63`.
- The receipt confirms active version remains `v0`, live promotion is disabled, original checkpoint untouched, Claude Volume not accessed, and zero CPU jobs submitted. This is a live seed + fresh-adapter round-trip; a separate workflow-run restore passed in run 51590262973 (`CROSS_RUN_RESTORE_PASS`).
- Offline checkpoint contracts passed 22/22; native sync suite passed 3/3. Existing external-coding offline CI lanes also passed; native continuation admission was skipped, and no independent Databricks research job was submitted.


Cross-run verification passed: run `51590262973` detected the existing v1 manifest and restored it in a separate GitHub Actions workflow execution, returning `CROSS_RUN_RESTORE_PASS`. It did not seed, overwrite, or promote the fixture.


## Independent workflow-run restore receipt

- Run: https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51590262973 (contracts job SUCCESS; a later PR workflow execution).
- The run found the existing `verification/cross-run/versions/v1/manifest.json` and restored it without reseeding. Verdict: `CROSS_RUN_RESTORE_PASS`.
- Exact match: reconstructed SHA-256 `c631e7e2049e063d59a2f4bc32bdfaf2148cee79d6f6d841f30c5b62b617f941`; optimizer SHA-256 `b2d1c65c25d0de06742b7c2df76b283b7437daaca8be58cfde238721cd0e0300`; RNG SHA-256 `0a60494e5393ad6912e64f366be72a1e8a8f9057515c21d8fc7606f0d9da2c63`; 3 tensors; training step 17.
- Remote writer race repeated: 2 writers, 1 commit, 1 conflict. Promotion false; active v0; zero CPU jobs submitted.


## Reconciled live synthetic receipts (2026-12-24 IST)

- Run [51589805017](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51589805017): Files API 2.0 M2M authenticated; isolated `verification/` namespace; two concurrent writers yielded one commit and one conflict; verdict `CROSS_RUN_SEED_PASS`.
- Run [51590262973](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51590262973): separate workflow restored the three-tensor synthetic fixture at training step 17 with recorded optimizer/RNG/reconstructed-state hashes; same one-commit/one-conflict behavior; verdict `CROSS_RUN_RESTORE_PASS`.
- Both receipts report zero CPU jobs, no Claude Volume access, no original checkpoint access, and promotion disabled. These receipts verify remote synthetic storage, not native base presence or native 617.43M synchronization.

The function-level factory is present, but the exact existing native-controller call site is still unverified. The immutable base path/manifest in this Volume is unverified, and no native base/delta upload or production pointer mutation is permitted until the base lineage, sole writer, controller boundary and ₹0 transfer route are independently confirmed.
