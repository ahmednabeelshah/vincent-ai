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

# Verify exact reviewed fixture contents, not size alone.
import hashlib
expected = hashlib.sha256(b"vincent-public-custody-fixture-v1-20261220").digest() * 128
with w.files.download(target).contents as stream:
    actual = stream.read(4097)
assert len(actual) == 4096 and actual == expected
assert hashlib.sha256(actual).hexdigest() == "3f9baa68854deea6ad059cf29f360eb349b594ff00d092e25e1090ddde01dff0"
# Admin must first confirm no writers can alter this fixture before deletion.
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

## D. Provision compliant Cloudflare custody and independent Ed25519 authority

### Read-only findings (2026-12-20)

- Existing production Workers: vincent-general-mcp and vincent-gpu-mcp. The General Worker binds the existing VincentGpuJournal Durable Object; source uses storage transactions and the lifecycle journal. This object is already coupled to production CPU/lifecycle coordination. Do not change it or repurpose it.
- Existing KV namespace: vincent-advisory-staging-reports. Do not use KV as the CAS root: it is a staging-report store and does not provide the required transactional compare-and-swap semantics.
- Existing D1 database: vincent-task-controller, currently zero tables. Do not create custody tables in it.
- R2 is disabled; account API returned 403 / 10042 (enable R2 in Dashboard). No bucket exists.
- Supabase exposes the unrelated Rupaiyya project, with app Edge Functions and user/auth data. Vault secrets are empty. Do not use or modify this project for Vincent.
- No Ed25519 root, owner/evaluator public keys, provider signer key or signing route was found in the deployed Worker source.

### Free-tier fit — hard limits

- Cloudflare R2 Standard currently includes 10 GB-month, 1 million Class A operations and 10 million Class B operations free per month; egress is free. Infrequent Access is not included. Above-free Standard storage is billable. The 960.3 GB Qwen BF16 model is far beyond this allowance. R2 is therefore not an option for Qwen model custody; it may only hold a native checkpoint generation if the entire retained/rollback envelope stays within the 10 GB-month free allowance with headroom. Confirm the current dashboard billing view before enabling.
- Workers Free supports only SQLite-backed Durable Objects; key-value-backed DO namespaces are not eligible for a new Free-plan deployment. Published SQLite limits include 5 GB total DO storage per Free account, 10 GB per object, and an 8 MB combined key/value or SQL row limit. This is sufficient for small lease/fence/manifest metadata, not large checkpoint blobs. The backend type of the existing VincentGpuJournal namespace was not established, so do not assume it is Free-compatible. Free-plan limits cause writes to fail when exceeded; they must not silently fall back to paid usage.
- Workers KV Free includes 1 GB storage but is not a transactional CAS service. Do not use it for root fencing.

Official limits/pricing:
- [R2 pricing and free tier](https://developers.cloudflare.com/r2/pricing/)
- [Durable Objects limits](https://developers.cloudflare.com/durable-objects/platform/limits/)
- [Durable Objects pricing](https://developers.cloudflare.com/durable-objects/platform/pricing/)
- [Workers plan limits](https://developers.cloudflare.com/workers/platform/limits/)

### Target architecture

1. **Checkpoint bytes:** retain Databricks private UC volume as the primary checkpoint store if the provider proves quota, allocation and ACLs in section B. R2 Standard may be a secondary encrypted immutable-object store only when the complete retained set is demonstrably below 10 GB-month; never use it for Qwen weights. No public bucket, public custom domain or unauthenticated object access.
2. **One authoritative CAS fence:** create a *new* SQLite-backed Durable Object class in a dedicated Worker, with its own namespace and binding. Use it only for root revision/hash, monotonic fence, lease id/expiry, writer identity, allocation ceiling and append-only transition receipt. Its storage transaction is the single authoritative CAS. Do not dual-write competing Delta and DO roots; if this DO is chosen, it replaces the Delta root table as the authority. Existing production DOs remain untouched.
3. **Independent signer:** a separate signer Worker verifies distinct owner and evaluator Ed25519 signatures over canonical, schema-validated bytes, then signs the provider lease/receipt using a provider-only Ed25519 private key. The signer must run under a separate security-admin identity, with a separate Cloudflare Access service-auth policy and no source-repository write access. Owner, evaluator and provider keys must be controlled by distinct principals; the signer is not independent if one person controls every key and deployment.
4. **Trust pinning:** publish only public keys, key IDs, role, validity and revocation state in the reviewed verifier. Pin the root public-key fingerprint in the verifier release. Keep private keys out of Vincent, Actions logs/artifacts, Databricks notebooks/volumes and chat. Do not create test keys or self-sign.
5. **Blob integrity:** checkpoint payloads remain client-side encrypted before object upload; immutable object key includes run id, revision and content hash. The DO commits only after object metadata/readback confirms exact ciphertext size/hash. Preserve previous root until evaluator-signed restore/readback passes.

### Minimum manual Cloudflare administrator actions

These are the only Cloudflare actions that cannot be completed with the current read-only connector. Do not start them until the account admin confirms a zero-cost configuration.

1. In Cloudflare Dashboard, confirm the account is on Workers Free and that no Workers Paid subscription or billable add-on is active. Set/verify spending controls where available. If free plan is not confirmed, stop.
2. Check the measured native checkpoint + rollback envelope. If it exceeds 10 GB-month, do not enable R2 for checkpoint bytes. If it fits, enable R2 in Dashboard, choose Standard storage only, and create a private bucket named `vincent-checkpoint-custody`; keep public access/custom domains disabled. Confirm expected storage and operation totals remain within the free allowance. Do not create a Qwen bucket.
3. Deploy a new, isolated Worker/DO pair only after the reviewed implementation is committed. Wrangler SQLite binding shape:
   ```toml
   [[durable_objects.bindings]]
   name = "CUSTODY_FENCE"
   class_name = "VincentCustodyFence"

   [[migrations]]
   tag = "v1"
   new_sqlite_classes = ["VincentCustodyFence"]
   ```
   Use a new SQLite-backed class and binding (Workers Free supports SQLite only); do not migrate or alter VincentGpuJournal or VINCENT_LEGACY_REGISTRY.
4. Have three independent principals generate Ed25519 keypairs outside this repository: owner, evaluator and provider lease signer. Exchange only public keys for verifier pinning. The security admin injects the provider PKCS#8 private key into the dedicated Worker using the Cloudflare Dashboard secret manager or interactive `wrangler secret put VINCENT_PROVIDER_ED25519_PKCS8_B64`; never place the value in a command argument, shell history, source file or GitHub. Owner/evaluator private keys stay with their respective principals.
5. Configure a Cloudflare Access Service Auth policy for the signer endpoint; only the approved owner/evaluator signing workflows and the custody coordinator may invoke it. Use separate credentials for each role, short expiry and rotation. Do not expose signer routes publicly.
6. After deployment, run the two-session CAS race, stale fence replay, lease expiry, duplicate idempotency, object hash mismatch, evaluator readback and signer key-rotation/revocation tests. Export sanitized receipts and verify the free-plan usage dashboard. Any missing/ambiguous test is HOLD.

### Supabase disposition

No administrator action is requested for Supabase. The only connected project is Rupaiyya and it contains unrelated application data. Leave it unchanged. If a dedicated Supabase project is later provisioned for Vincent, reassess it from a clean project boundary; do not use the current project or its Vault as a shortcut.

### Ed25519 fallback if Cloudflare role separation cannot be established

Use a separate private GitHub authority repository, not Vincent. Require protected default branch, CODEOWNERS for signer workflow and trust policy, two independent environment approvers, owner/evaluator environment-scoped secrets, no PR secret exposure, no self-approval, short-lived provider leases and append-only replay ledger. GitHub workflow attestations alone are not provider capacity/custody proof. If distinct human approvers and provider key custody cannot be established, keep the signer unavailable.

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


**Recovery correction:** do not use size-only Catalog Explorer deletion; verify exact SHA-256 first using the supported Files SDK with existing administrator identity, and ensure no concurrent writer. If download/readback fails, HOLD. Do not rerun the rejected cleanup notebook.

## 2026-12-20 continuation — controlling corrections to the older runbook
- Cloudflare connector is now authenticated with Workers write scope, but subscription GET returns 403/10000 because Billing Read is absent. Only one accepted account-level administrator exists. Do not mistake generic connector approval mode for OAuth scope or independent authority. Ask admin to confirm Workers Free at https://dash.cloudflare.com/?to=/:account/billing/subscriptions or reconnect with Billing Read only. Do not activate R2 or provide any billing/payment method. R2 checkout is a metered subscription, not an enforceable account-wide zero-cost cap. The isolated Worker name returns 404; existing Worker bindings untouched.
- The published DO limits documentation currently distinguishes 5 GB aggregate Free account storage and a 1 GB Free per-object write-failure threshold (FAQ). Keep this service metadata-only; never assume full advertised capacity is currently available. See https://developers.cloudflare.com/durable-objects/platform/limits/ and https://developers.cloudflare.com/workers/platform/pricing/.
- Existing canonical private GitHub immutable release metadata is reachable: six assets, 872249716 bytes, no fresh byte readback. GitHub release limits are 1000 assets/release and under 2 GiB/asset, no total-release or bandwidth cap: https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases. This supports immutable backups, not live writer/CAS, capacity reservation, or verified binary recovery. Do not publish private checkpoints or initiate another transfer. Current Library listing did not locate three exact recovery ZIP copies; binary streaming connector unsupported. No repeat manual upload requested.
- Current GitHub integration cannot read protected branch settings (403); visible rulesets collection empty. Private repository environment/reviewer-based signer fallback is incompatible with GitHub Free: https://docs.github.com/en/actions/how-tos/deploy/configure-and-manage-deployments/manage-environments. Even on eligible plans, selecting several required reviewers is not multi-signature (one reviewer suffices). Do not establish secrets in Vincent or infer independence. Use separate, independently controlled root/owner/evaluator/provider key custody, all only public keys and signed proof delivered to the verifier. Do not upgrade plans or publish private material to work around.
- Databricks exact fixture cleanup: use the SHA-verified Files SDK path in section A ONLY; no size-only deletion; stop on mismatch or concurrent writer. No resubmission of HOLD_SOURCE. The signed allocation and effective ACL remain absent, and real private restoration/training remains blocked.

### Android-compatible independent authority preparation (no production keys generated by this session)

Only AFTER identifying genuinely separate authorized custodians: root, owner, evaluator, provider, and receipt signer. Each custodian uses their own separately controlled device/account and makes only their own key. Do not generate five keys on one device or report them as independent. In Termux, use its private home directory (not /sdcard), install openssl if needed, and never share the PEM file. These are key generation steps, NOT signed authorization or deployment.

```sh
pkg install openssl
umask 077
mkdir -p "$HOME/vincent-authority"
cd "$HOME/vincent-authority"
# Set ROLE to the ONE role actually controlled independently by this person.
ROLE=owner
test ! -e "$ROLE.pem" || exit 1
openssl genpkey -algorithm ED25519 -out "$ROLE.pem"
openssl pkey -in "$ROLE.pem" -pubout -outform DER | tail -c 32 | od -An -tx1 | tr -d ' \n'
printf '\n'
```

Share only the 64 lowercase hexadecimal characters of the public key; never share a PEM, private key, token, or signed credential in chat. A separate protected root administrator must review distinct role ownership, expiry and revocation, pin the root externally, and sign the exact certificate specified in the reviewed custody protocol (schema vincent-custody-authority-v1, namespace native-v9b, epoch, issued_at, expires_at, keys provider/owner/evaluator/receipt). The certificate signature is Ed25519 over the exact bytes `vincent-custody-authority-v1\0` followed by sorted canonical JSON of the unsigned body. Authority identity = SHA-256 of these bytes. Raw signature hex is 128 chars. Do not self-authorize, use a public Actions secret, or submit private key material to Vincent.

The new SQLite prototype's wrangler config uses binding CUSTODY / class Custody, workers_dev=false, preview_urls=false. Its exact environment names are ROOT_PUBLIC_KEY (raw hex), AUTHORITY_CERTIFICATE (signed JSON), RECEIPT_PRIVATE_PKCS8 (hex PKCS#8 secret; not base64). Follow the current source and its reviewed deployment instructions, not obsolete binding names above. The public fetch handler intentionally returns 404; a separately controlled protected invocation gateway and actual authorization/ACL integration are required before operational use. Do not expose a public write route, configure a public Worker, use an existing production binding, or deploy when billing/independence is unverified.

Databricks admin: open the existing workspace in Android Chrome desktop view, create a Python notebook for the guarded Files SDK snippet from section A, and an admin SQL notebook for the four exact ACL/location queries in section B. Run only the read-only ACL queries and checksum-guarded cleanup under the already authorized admin; do not execute section C's Delta seed or grant UPDATE until a single authoritative fencing design and signed quota are verified. Retain sanitized receipts (exact object ID, checksum, ACL/volume metadata, provider capacity, deletion readback); no credentials or private checkpoints in public repo. The admin must obtain provider capacity reports; speculative df/statvfs or Free Edition quota are not acceptable.

## Cloudflare Workers Free dashboard confirmation — 2026-12-20 IST
Owner supplied two dashboard screenshots. The Workers plans page clearly marks Free ($0) as Current plan and displays paid upgrade as an alternative. Published/displayed limits include 100,000 Worker requests/day, 100,000 Durable Object requests/day, 5 million SQL rows read/day, 100,000 SQL rows written/day and 5 GB SQL stored data; these are plan limits, not measured remaining capacity. This resolves the manual plan-eligibility evidence gate; no upgrade or R2 activation necessary. Re-authenticated API inspection returned 11 scripts including existing production Workers, three existing SQLite DO namespaces, and subscription GET still 403/10000 (Billing Read missing). The isolated custody Worker remains absent. Dashboard evidence is owner-supplied, not an independent API subscription attestation. No independent signing administrators, authoritative remaining DO/Databricks capacity, protected invocation or atomic write enforcement have been proven; per reviewed custody runbook no deployment, secrets, real signing or training yet. Next administrator actions are read-only Databricks ACL/location evidence, provider allocation and separately controlled root/owner/evaluator/provider/receipt authority. Do not resubmit the held fixture cleanup job. No screenshots/private account details copied into public source.

## 2026-12-20 — Databricks owner CSVs and live registry ACL review
Four CSV metadata exports completed and reviewed: exact runner has USE CATALOG, USE SCHEMA, READ VOLUME and WRITE VOLUME; volume managed VOLUME_DB_STORAGE, blank storage_location. No unrelated explicit WRITE VOLUME shown. Direct runner write still permits modification/delete independent of lease. Live Catalog Explorer confirmed runner SELECT-only on existing vincent_candidate_root_registry; owner inherited SELECT; no visible other mutation grant. Workspace user inventory 1 human; six service principals, no separately administered custodian established. No storage-byte quota visible in admin compute settings. Owner CSVs and personal identifiers not republished.
New branch research/native-custody-evidence-gate-20261220, code a5d75509b295450d2a9e996ba2306f8c4ddc2178, journal e5820f1b5e73270322bff6dd5d68e48285b97f82. GitHub 50660883473 job 156323147950 SUCCESS, nine tests in 0.042s, reviewed research 50660883504 SUCCESS. Added strict dual-signed detailed capacity/ACL/manifest evidence and protected writer identity validation + fresh signed Cloudflare inspect receipt at each Delta guard/update; measured peak envelope, correct ceiling, no root CAS on stale fence. Actual provider funds/storage capacity not inferred; no live write, signer, deployment, permission mutation, training or private transfer. DO inspection is not atomic across Delta; require separate writer and protected revocation/termination before live operation. Existing SELECT-only registry ACL preserved. See https://github.com/ahmednabeelshah/vincent-ai/blob/research/native-custody-evidence-gate-20261220/docs/research_intelligence/NATIVE_CUSTODY_EVIDENCE_GATE_20261220.md for exact remaining steps.
Do not repeat the four metadata queries or registry permission inspection. Owner next needs authoritative provider-managed-storage reservation (limit, usage, other reservations, allocation, headroom, expiry); nominate separately controlled root, owner, evaluator, provider and receipt identities; protected writer must be distinct from training runner. Do not create or grant a new writer under the existing sole administrator and treat it as independent. Preserve current rights until new target/writer is established, then deny direct runner writes to final custody. No broad ALTER/UPDATE/MODIFY grants, paid services or security bypass. Fixture deletion remains HOLD_SOURCE until exact SHA-verified admin operation.
