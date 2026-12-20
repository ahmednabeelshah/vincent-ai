# Vincent AI — consolidated final activation approval request

**Status: NOT READY TO SUBMIT.** This is the single consolidated approval package to use after all objective evidence below is complete. The owner has approved the governing design; this document does not request repeated intermediate approvals and does not activate anything now.

## Governing design and implementation

- Approved design: `docs/security/SINGLE_OWNER_AUTHORIZATION_POLICY_PROPOSAL_20261220.md`.
- Isolated reference implementation: `vincent/security/single_owner_policy.py`.
- Reference tests: `tests/security/test_single_owner_policy.py`.
- Permission/key/storage package: `docs/security/SINGLE_OWNER_ACTIVATION_PACKAGE_20261220.md`.
- Qwen synthetic regression: run 50663228797, 131 passed and 29 subtests passed.
- Reference custody security tests: run 50663359373, 14 passed.
- These tests are not evidence of provider-side ACL, Ed25519, KMS, durable nonce or linearizable CAS behavior.

## Exact activation scope to be filled from provider evidence

| Field | Required exact value |
|---|---|
| Repository and branch | Vincent AI repository; isolated research branch only |
| Policy commit | Exact 40-character SHA |
| Implementation commit | Exact 40-character SHA |
| Namespace | Exact non-production catalog/schema/volume or object namespace |
| Allowed action | One of read / evaluate / train-candidate / publish-checkpoint / recover |
| Source | Exact commit, file paths and SHA-256 |
| Parent checkpoint | Immutable release ID and complete SHA-256 inventory |
| Dataset set | Exact admitted immutable revisions and shard hashes; currently none admitted |
| CPU workload | Provider-confirmed `research-cpu-v1`; CPU only, free-only |
| Storage allocation | Provider-attested quota, used/reserved/available bytes, backing location, retention/versioning overhead and approved byte reservation |
| Read/write budget | Exact bytes by namespace/prefix |
| Runtime budget | Exact deadline and concurrency limit |
| Fencing root | Exact root table/namespace, expected revision and fencing epoch |
| Owner key | Public-key fingerprint, algorithm, key ID, recovery/rotation procedure; no private key disclosed |
| Provider attestation | Provider-controlled identity/key fingerprint and signed capacity/lease statement |
| Audit sink | Exact append-only destination, retention and access-control export |
| Expiry | UTC expiry and one-use nonce |
| Rollback | Exact prior immutable generation and recovery receipt |

## Required permission exports

The provider must return principal IDs and machine-readable grants/denies, not merely role labels.

- Owner key: signs canonical manifests offline; no workload, storage or deployment credential.
- Orchestrator: read approved manifests and schedule metadata only.
- CPU worker: read pinned inputs; write only to its unique staging prefix; no root, published prefix, delete, IAM or policy access.
- Checkpoint writer: read staging and root; publish only through custody transaction API; no parent overwrite, deletion, IAM, policy or key administration.
- Evaluator: read-only candidate and held-out fixtures; write evaluation receipt only.
- Audit exporter: append-only audit sink only; no model, policy or checkpoint write.
- GitHub Actions: repository contents read-only; no secrets, checkpoint artifacts, main/production environments or deployment permission.
- Cloudflare (if used): public-key verification and narrowly scoped short-lived claims only; no owner private key, root credential or broad storage token.

No principal may combine workspace/account administration, IAM, policy editing, key recovery, parent checkpoint write and audit deletion.

## Required signing identities

- `owner-auth-v1`: offline owner Ed25519 key, pinned public fingerprint.
- `provider-attest-v1`: provider-controlled key for capacity, identity and lease attestations.
- `worker-receipt-v1`: per-run workload identity receipt.
- `checkpoint-manifest-v1`: provider non-exportable KMS/HSM key if available; otherwise explicitly lower assurance.
- `audit-receipt-v1`: append-only audit receipt signer.

No key is provisioned until this final activation request is approved. No secrets or private key material belong in this approval record.

## Required security and recovery evidence

1. Real Ed25519 valid/invalid signature verification against pinned public key.
2. Durable atomic nonce uniqueness and replay rejection.
3. Expiry and policy-epoch revocation enforced at execution and publish boundaries.
4. Actual provider workload identity binding and deny-by-default permission export for all six identities.
5. Original checkpoint object immutability and exact BF16 dtype/tensor inventory verification.
6. Provider-proven exclusive writer, linearizable CAS and monotonic fencing under concurrent attempts.
7. Stale lease, wrong writer, duplicate nonce, changed digest, over-budget write and revoked epoch all rejected.
8. Interrupted upload, missing shard, hash corruption and partial generation quarantined.
9. Optimizer/scheduler/RNG state round-trip and deterministic resume smoke test.
10. Append-only audit retention and successful restore from the previous verified generation.
11. No paid resource, GPU, quantization, pruning, distillation, main merge or production deployment path.
12. Recovery drill and rollback receipt.

## Storage gate

Qwen480 BF16 parent size is 960,309,750,784 bytes (~960.3 GB decimal / 894.3 GiB), excluding staging, cache, optimizer, rollback and retention overhead. No compliant free persistent allocation of this size is verified. Qwen480 storage must remain blocked unless a supported free provider attests sufficient capacity.

Native V9B parent size is 872,249,716 bytes and was previously read/hash-verified. This does not establish candidate capacity. The provider must attest enough free bytes for candidate weights + optimizer + scheduler/RNG + staging + prior generation + rollback + metadata + provider overhead + safety headroom. If unavailable, native candidate writes and training remain blocked.

## Dataset gate

Current status: 0/29 admitted, zero payload bytes downloaded. The final request must include exact dataset revisions, source-level license/attribution clearance, teacher/judge terms, row provenance, shard hashes, deduplication and held-out contamination receipts. No dataset may be implicitly included.

## One final owner decision

When every required field and evidence item above is complete, submit exactly one approval request that names:
- exact policy and implementation commits;
- exact non-production namespace;
- exact principals and permission exports;
- exact owner/provider public-key fingerprints;
- exact checkpoint and admitted dataset revisions;
- exact free CPU workload and storage allocation;
- exact action, read/write byte budgets, runtime and expiry;
- exact fencing root, audit sink and rollback generation.

**Owner decision:** `APPROVE ACTIVATION` / `REJECT`  
**Approved scope digest (SHA-256):** ____________________  
**Owner signing-key ID:** ____________________  
**UTC timestamp:** ____________________

Approval applies only to the exact scope digest above. Any change to code, principal grants, namespace, checkpoint, dataset, budget or action requires a new consolidated approval. Until this request is complete and approved, the current live multi-party policy remains in force and no live activation or training is permitted.


## 2026-12-21 provider and data evidence update
- R2 remains disabled (403/error 10042). Free Standard tier is 10 GB-month; native parent + candidate + rollback estimated ~2.617 GB before optimizer/staging/other account use. This is not yet a verified allocation. Qwen480 ~960.3 GB is not supported by the free tier. SQLite DO free account storage 5 GB / SQL BLOB row limit 8 MB is suitable for fencing metadata only.
- Additive candidate dataset `vincent-original-arithmetic-v1`: 360 original examples, CI `50664654435` SUCCESS (4 tests and committed artifact parity). It is not admitted for native training pending relevance and independent review. Existing 29 candidates remain preserved.
- Qwen offline bounded-prefetch suite `50664494469` SUCCESS (14 tests). No actual-weight optimization or speedup evidence.
- **NOT READY TO SUBMIT:** R2 enablement/headroom, owner public-key fingerprint, isolated provider Worker/DO deployment and end-to-end fencing/ACL tests, dataset admission, independent evaluator, and final scope digest remain open. No final activation or training is authorized by this package update.
