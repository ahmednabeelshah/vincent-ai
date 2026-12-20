# Single-owner isolated implementation and activation package

**Design status: owner-approved governing design. Implementation status: isolated reference prototype and test suite only. No live identity, key, ACL, storage, Worker, root, checkpoint, or production changes.**

## Permission matrix proposed for deployment

| Identity | Read | Write | Explicitly denied |
|---|---|---|---|
| Owner signing key (offline hardware-backed) | Policy and manifests | Detached signatures only | Worker execution, storage write, deployment |
| `vincent-orchestrator` | Approved manifests, run metadata | Queue/schedule metadata | Checkpoint/object write, IAM, policy/key management, deployment |
| `vincent-cpu-worker` | Pinned source, approved dataset and parent checkpoint read | Unique staging prefix only | Root-table write, published prefix, delete, IAM, secrets, production |
| `vincent-checkpoint-writer` | Staging objects, manifests, root state | CAS publication through custody API | Direct broad bucket write, parent overwrite, delete, policy/key/IAM |
| `vincent-evaluator` | Candidate and held-out evaluation fixtures | Signed evaluation receipt only | Training data write, checkpoint write, dataset mutation |
| `vincent-audit-exporter` | Receipt stream | Append-only external audit sink | Read model payloads, mutate policy/checkpoints, delete receipts |

Databricks job identities should be scoped to the exact catalog/schema/volume and job; no workspace admin. Cloudflare (if selected) should receive only the public owner key and short-lived authorization claims; no owner private key, root credentials or broad storage token. GitHub Actions uses read-only repository permissions, pinned actions, no checkpoint artifacts, no secrets, and no production environments. Actual provider ACL syntax and principal IDs must be captured from provider evidence before activation; this document does not invent them.

## Signing identities and custody

1. `owner-auth-v1`: offline owner Ed25519 signing key; hardware-backed/non-exportable preferred. Public-key fingerprint pinned in policy registry. Never load private key into CI, Databricks or Cloudflare.
2. `provider-attest-v1`: provider-controlled key/identity to attest workload identity, capacity/quota and lease state. Must be demonstrably outside owner-controlled key recovery to count as an external trust anchor.
3. `worker-receipt-v1`: per-workload receipt key or workload-identity signature, scoped to one run and short lifetime.
4. `checkpoint-manifest-v1`: non-exportable KMS/HSM key if the selected free provider offers one; otherwise owner-signed manifest with explicit lower assurance. It must not be able to change policy or ACLs.
5. `audit-receipt-v1`: append-only sink signature/receipt. If the sink is controlled by the same owner, mark it tamper-evident, not independent.

No keys are created by this package. Key fingerprints, provider principal IDs, credential TTLs, rotation intervals and recovery method are activation-time evidence fields.

## Storage requirements

- Original native V9B parent: 872,249,716 bytes, previously read and hash-verified; read-only.
- Candidate generation minimum: full candidate weights + optimizer + scheduler + RNG + metadata + temporary staging + previous generation + rollback + object-store versioning/replication overhead + safety headroom.
- Qwen480 BF16 source: 960,309,750,784 bytes (~960.3 GB decimal / 894.3 GiB), before staging/cache/optimizer/rollback. No qualifying free persistent allocation has been verified.
- Provider must attest backing location, hard quota, used bytes, reserved bytes, available bytes, lifecycle/versioning overhead, retention, maximum object size, transaction semantics and exact namespace. A 4 KiB smoke test or successful parent read is not capacity evidence.
- Reservation formula: `available_bytes >= candidate_bytes + optimizer_bytes + scheduler_rng_bytes + staging_overhead + prior_generation_bytes + rollback_bytes + metadata_bytes + provider_overhead + safety_headroom`. Enforce with a transaction before any candidate write.
- No multi-account free-tier stitching, paid storage, GPU or local-storage workaround.

## Security tests required before activation

The isolated Python reference tests cover valid signature callback, bad signature, expiry, epoch revocation, malformed digest, namespace/prefix allowlisting, byte-budget shape, nonce replay, concurrent writer exclusion, stale fencing token and exact writer identity. These are unit/reference tests only.

Provider integration must additionally demonstrate: actual Ed25519 verification against pinned public key; atomic durable nonce consumption; policy epoch revocation at publish boundary; provider workload identity binding; deny-by-default ACLs for every identity; object-level parent immutability; quota enforcement under concurrent writers; CAS linearizability; stale/expired lease rejection; interrupted upload quarantine; hash mismatch and missing-shard rejection; optimizer/RNG resume; audit append-only/retention; recovery from prior generation; and no paid/GPU/main/production path.

## Activation evidence checklist

- Exact policy and implementation commit SHAs.
- Provider principal IDs and permission export for every identity.
- Owner public-key fingerprint and provider attestation key fingerprint (no private key material).
- Free CPU workload ID and quota/usage receipts.
- Provider storage quota and allocation statement, including capacity formula.
- CAS/fencing integration test receipts and durable nonce/revocation evidence.
- Checkpoint parent hash inventory and proof of read-only ACL.
- Dataset admission manifests and held-out contamination clearance.
- Complete CI results and security-test logs.
- Rollback/recovery drill receipt and external audit-sink statement.
- Exact namespace, dataset revisions, source commit, action, byte/time budget and expiry.

**Final activation approval must name one exact commit and one exact namespace/action.** Approval cannot be blanket or retroactive. Until then, all live changes and training remain disabled.


## Verified CI receipts

- Qwen480 guard: run [50663228790](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50663228790) — success.
- Complete synthetic Qwen480 CPU regression/cache suite: run [50663228797](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50663228797) — success; **131 passed, 29 subtests passed**. The only prior failure was a test fixture path dependency on absent `experiments/qwen480/requests/004.json`; the test now embeds the historical invalid request shape and does not execute it. No Qwen480 weights were fetched or transformed.
- Single-owner reference security suite: run [50663359373](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50663359373) — success; **14 passed**. Covers manifest signature callback, expiry, stale/revoked epoch, digest validation, namespace/prefix restrictions, byte-budget shape, explicit no-GPU/no-paid/no-production/no-parent-mutation flags, dataset revision pin-list shape, nonce replay, one-writer exclusion, stale fence and exact writer identity.
- The in-memory fence and callback signature verifier are test reference models only. They do not prove provider-side CAS, durable nonce uniqueness, real Ed25519 key custody, or actual ACL enforcement.

## Exact provider mappings still required

The permission matrix above is the exact intended role-level grant/deny boundary. Actual provider principal IDs, Databricks grants, storage ACL statements, Cloudflare service bindings, GitHub environment settings and key fingerprints are not available from the current read-only interfaces and have not been provisioned. They must be supplied as signed provider exports in the activation evidence bundle; do not infer them from role names.


## Provider storage update — 2026-12-21
- Cloudflare account has existing SQLite-backed Durable Objects, but these are live Vincent resources and were not modified. DO SQLite is appropriate for durable nonce, lease and fencing metadata, not checkpoint payloads: Free plan account storage is 5 GB and SQL BLOB/row maximum is 8 MB. Use a new isolated class/namespace only after separately authorized Worker provisioning.
- R2 is currently disabled (account API returned 403/error 10042; Dashboard enablement required). Published R2 Standard free tier: 10 GB-month, 1M Class A operations/month, 10M Class B operations/month, free egress. Native parent + candidate + rollback is ~2.617 GB before optimizer/RNG/staging/metadata/other account use/headroom, so it is a theoretical fit only; no capacity reservation or free headroom is verified. Qwen480 at ~960.3 GB cannot fit this free tier.
- One unavoidable admin step for the R2 path: enable R2 in the Cloudflare Dashboard without accepting any paid plan, then obtain an account usage/headroom readback. Stop if activation requires a paid commitment or billing upgrade. The owner Ed25519 public key/fingerprint must also be provided/pinned offline before real owner-signature verification.
- No Worker, namespace, bucket, key, ACL, signer, custody root, checkpoint, production, or training resource was changed. The policy remains inactive.
