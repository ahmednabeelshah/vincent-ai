# Native custody administrator actions — 2026-12-20

This is the consolidated minimum-action runbook. No native training, candidate write, registry seed, or checkpoint mutation is authorized by this document.

## A. Remove only the completed public 4 KiB fixture

Exact file:
`/Volumes/workspace/default/vincent_research_state/vincent-custody-fixture-20261220-331094190489110/public-fixture.bin`

The fixture is in the existing `workspace.default.vincent_research_state` Unity Catalog volume. In a Databricks notebook with the Databricks SDK and default notebook authentication, inspect before deleting. Unity Catalog volume files should be managed through WorkspaceClient.files (not dbutils.fs):

```python
from databricks.sdk import WorkspaceClient

w = WorkspaceClient()
root = "/Volumes/workspace/default/vincent_research_state/vincent-custody-fixture-20261220-331094190489110"
target = root + "/public-fixture.bin"

entries = list(w.files.list_directory_contents(root + "/"))
assert len(entries) == 1, [(e.name, e.file_size, e.is_directory) for e in entries]
assert entries[0].name == "public-fixture.bin"
assert entries[0].is_directory is False
assert entries[0].file_size == 4096

meta = w.files.get_metadata(target)
assert meta.content_length == 4096

# Re-list immediately before the single-file delete.
entries = list(w.files.list_directory_contents(root + "/"))
assert len(entries) == 1
assert entries[0].name == "public-fixture.bin"
assert entries[0].is_directory is False
assert entries[0].file_size == 4096

w.files.delete(target)
remaining = list(w.files.list_directory_contents(root + "/"))
assert all(e.name != "public-fixture.bin" for e in remaining)
print("EXACT_FIXTURE_FILE_REMOVED")
```

If the SDK is not installed in the admin notebook, use the Databricks-supported Catalog Explorer volume browser: open the exact volume, browse to the named folder, verify the single file and 4,096-byte size, select only `public-fixture.bin`, choose **Delete**, and confirm. Do not use a shell or `dbutils.fs` workaround for Unity Catalog volumes.

Do not use recursive deletion. Do not remove the volume. Do not delete the directory unless it is independently confirmed empty and the admin explicitly wants it removed. Stop on any mismatch. The notebook's prior CPU PREPARE returned `HOLD_SOURCE`; do not resubmit it or bypass that hold. This manual admin operation is separate from the rejected job.

Minimum principal permissions: `USE CATALOG` on `workspace`, `USE SCHEMA` on `workspace.default`, and `WRITE VOLUME` on `workspace.default.vincent_research_state`. Use an existing authorized workspace admin/volume owner to execute; do not grant `MANAGE`, `ALL PRIVILEGES`, or catalog-wide write access to the research worker. The Databricks Files API also supports exact file deletion with `DELETE /api/2.0/fs/files/Volumes/workspace/default/vincent_research_state/vincent-custody-fixture-20261220-331094190489110/public-fixture.bin`; it requires the `files` API scope and a workspace identity with volume write permission. Never place a PAT in chat, notebook source, or GitHub.

## B. Establish real private-volume capacity and complete ACL evidence

1. Run `DESCRIBE VOLUME workspace.default.vincent_research_state` and record the returned volume type, storage location, owner and comment. Do not infer managed/external from an earlier partial flag.
2. Run `SHOW GRANTS ON VOLUME workspace.default.vincent_research_state`, `SHOW GRANTS ON SCHEMA workspace.default`, and `SHOW GRANTS ON CATALOG workspace`; inspect inherited grants and workspace/account principals. The existing runner-visible grant list is not proof of globally complete ACLs.
3. Have the cloud-storage account owner identify the actual backing bucket/container and obtain provider-side byte usage, quota/limit (if the provider defines one), retention/versioning/soft-delete overhead, lifecycle behavior and region. Export a dated provider console/API report tied to that exact storage location. Databricks UC object-count limits, a successful 4 KiB write, directory scans, `df`, and `statvfs` are not remaining-byte quota evidence.
4. Measure the full checkpoint/candidate/optimizer/RNG/snapshot envelope from immutable manifests. Include simultaneous old+new generations, temporary upload parts, metadata, rollback retention and safety headroom. Provider must explicitly reserve/attest a private allocation at least this large. A 151,552-byte minimum reservation is not enough for the 872,249,716-byte six-asset private release, let alone the approximately 960.3 GB Qwen BF16 model.
5. Provide a signed capacity statement with volume identity, provider resource ID, byte ceiling, currently used bytes, reserved bytes, measurement time, retention policy, ACL completeness and expiry. Revalidate before each allocation.

Minimum runtime volume grants: `USE CATALOG`, `USE SCHEMA`, `READ VOLUME`, `WRITE VOLUME` on this exact volume. Evaluator gets read-only access only. Do not grant the worker `MANAGE`, ownership, `CREATE VOLUME`, storage credentials, or broad catalog/schema grants. Provider admin retains control of the backing bucket/container and allocation.

## C. Seed and prove a transactional root/CAS fence

Use a dedicated Delta table in the same private workspace catalog, not a file or a worker-created table. Admin creates and seeds exactly one row per namespace:

```sql
CREATE TABLE IF NOT EXISTS workspace.default.vincent_custody_root (
  namespace STRING NOT NULL,
  root_uri STRING,
  root_sha256 STRING,
  revision BIGINT NOT NULL,
  fence BIGINT NOT NULL,
  allocation_bytes BIGINT NOT NULL,
  used_bytes BIGINT NOT NULL,
  lease_id STRING,
  lease_expires_at TIMESTAMP,
  writer_principal STRING,
  updated_at TIMESTAMP
)
USING DELTA
TBLPROPERTIES ('delta.isolationLevel' = 'Serializable');

-- Admin only: insert exactly one initial row after verifying no row exists.
INSERT INTO workspace.default.vincent_custody_root
VALUES ('native-v9b', NULL, NULL, 0, 0, <SIGNED_ALLOCATION_BYTES>, 0,
        NULL, NULL, NULL, current_timestamp());
```

Replace the allocation placeholder only with the provider-signed byte ceiling. Admin must assert exactly one row for `native-v9b` before enabling any writer. Delta does not enforce a primary key; prevent duplicate rows through owner-only table creation/insert/delete and a single administrator seed.

The admitted writer's CAS operation must be one conditional `UPDATE` against that one row, with expected revision and fence, a live lease, and the signed capacity ceiling in the same statement. Example shape (values come from a validated signed receipt, never user-supplied flags):

```sql
UPDATE workspace.default.vincent_custody_root
SET root_uri = '<new-immutable-root-uri>',
    root_sha256 = '<64-char-sha256>',
    revision = revision + 1,
    fence = fence + 1,
    used_bytes = <new-total-bytes>,
    updated_at = current_timestamp()
WHERE namespace = 'native-v9b'
  AND revision = <expected_revision>
  AND fence = <expected_fence>
  AND lease_id = '<signed_lease_id>'
  AND writer_principal = current_user()
  AND lease_expires_at > current_timestamp()
  AND <new-total-bytes> <= allocation_bytes;
```

The caller must verify exactly one affected row and read back the committed root/revision/fence. Zero affected rows means stale revision/fence, expired lease, wrong principal or capacity rejection; stop and obtain a fresh signed lease. A commit conflict is not a success and must not be retried with the stale token.

Before any training, run a two-independent-session race test from the same expected revision/fence: exactly one conditional update may commit; the loser must receive a Delta conflict or affect zero rows after a fresh snapshot. Verify a strictly increasing fence, one root hash, no duplicate namespace rows, and recovery/readback from a separate job. Test lease expiry, stale writer replay, uncertain commit reconciliation, and capacity overflow. Record Delta history/version and sanitized receipts. If the workspace cannot provide the documented `UPDATE` privilege or its concurrent conflict behavior fails this test, do not broaden grants to `MODIFY`; provision an independently administered CAS service instead.

Minimum table grants: writer `SELECT` plus fine-grained `UPDATE` on this exact table (where enabled); evaluator `SELECT` only. Admin alone retains `CREATE`, `INSERT`, `DELETE`, ownership and `MANAGE`. After creation, verify with `SHOW GRANTS ON TABLE workspace.default.vincent_custody_root`; confirm the writer has only `SELECT` and fine-grained `UPDATE`, evaluator has only `SELECT`, and no other principal has write or manage rights. If fine-grained `UPDATE` is unavailable in the workspace, the writer must not receive broad `MODIFY`; no worker table seeding or DDL.

## D. Provision independent Ed25519 authority

The public Vincent repository is not a safe signing authority for its own admission receipts. Do not store a private key in this repository, Actions artifacts, ordinary repository secrets, notebook source or Databricks volume. GitHub OIDC/workflow attestations identify a workflow; they do not prove a provider's capacity, custody, or CAS lease.

Cloudflare is currently unavailable because the connected account authorization is missing. No Cloudflare resource has been inspected or changed. Do not assume R2, Workers, Durable Objects or a signer exists.

Secure free-tier fallback design: a separate, private, owner-controlled GitHub authority repository, isolated from Vincent source and writable only by designated authority administrators. Pin its Ed25519 public root fingerprint in the reviewed verifier. Use separate protected GitHub Environments for owner and evaluator signing; restrict deployments to the authority repository's protected default branch; require independent human approvers; keep owner and evaluator private keys in their respective environment-scoped secrets; keep provider lease signing under the storage administrator's distinct identity/key. The authority workflow must sign canonical, schema-validated payload bytes and emit only public signatures/certificates and sanitized receipts. Require branch protection, CODEOWNERS on workflow/key policy, no pull-request secret exposure, no self-approval, short-lived leases, monotonic fencing, revocation and append-only replay ledger. Validate signatures in Vincent against pre-pinned public keys and role separation. GitHub Actions free minutes are subject to account quotas; this is not a provider lease or a substitute for cloud-side CAS.

This alternative is a design, not yet provisioned: no private authority repository, environments, independent approvers, keys, provider signer or trust root is currently connected. Do not create test keys or mark the signer live. Cloudflare may be reconsidered only after its account admin restores the intended connector scope and separately verifies a free plan/resource configuration.

## E. Dataset admission — per-item owner packet

Keep all 29 entries quarantined. For each immutable dataset revision and intended phase/split, require:
- upstream dataset/source list and source revisions;
- exact license/terms text for every source component, teacher/model terms, commercial training permission, redistribution and derivative-work conditions;
- itemized attribution/share-alike/noncommercial obligations and row-level license mapping;
- data subject/privacy/security review, provenance and integrity hashes;
- deduplication and contamination check against protected evaluation material;
- suitability and split/retention decision;
- independent owner signature and evaluator signature under distinct Ed25519 keys.

Public card license labels alone are insufficient for mixed-source or model-generated reasoning traces. The current card-level evidence does not support admission. No data download or training is authorized by this runbook.

## F. Native adaptation release gate

Only after B, C and D are independently evidenced, at least one E packet is admitted, and the owner signs a bounded immutable plan may the native CPU route be prepared. Require an independent evaluator and exact checkpoint restore/readback of model topology, parent, optimizer moments/clocks, RNG and manifest before any training. Current approved-plan registry is empty. Until all gates pass, do not run an optimizer step, write candidate/checkpoint state, promote, or enable autonomous scheduling.


## Official Databricks references

- [Manage files in Unity Catalog volumes](https://docs.databricks.com/aws/en/volumes/volume-files) — Catalog Explorer deletion, Files API and SDK methods.
- [Databricks SDK for Python](https://docs.databricks.com/aws/en/dev-tools/sdk-python) — WorkspaceClient.files for Unity Catalog volume operations.
- [Unity Catalog privileges reference](https://docs.databricks.com/aws/en/data-governance/unity-catalog/access-control/privileges-reference) — minimum volume privileges.
- [Delta Lake concurrency control](https://docs.delta.io/concurrency-control/) — optimistic concurrency, validation and commit conflicts.
