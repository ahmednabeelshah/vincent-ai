# Vincent AI single-owner authorization and custody policy — proposal for review

**Status: APPROVED DESIGN — NOT ACTIVE.** The owner approved this policy as the governing design on 2026-12-20. This approval authorizes isolated implementation and validation only; it does not activate live identities, permissions, keys, signers, custody roots, production services, or training.

## 1. Objective and security boundary

Replace routine multi-human approval dependencies with one accountable human owner and machine-enforced controls. The owner may authorize bounded research actions. Isolated service identities may execute only the signed, narrowly scoped action. Cryptographic verification, provider-enforced quotas, transactional fencing, immutable checkpoint generations and append-only audit records constrain execution.

This is a single-owner governance model, not multi-party authorization. Multiple service identities, signatures from keys controlled by the same owner, or separate software processes do not constitute independent human approval. The model accepts a residual single-owner compromise risk and must state it plainly.

The proposal preserves these invariants: no paid resources, no GPU, free CPU only, no production/main deployment, no original checkpoint mutation, no quantization/pruning/distillation, no bypass of provider quotas, and no training until the final activation approval and all readiness gates pass.

## 2. Authority and service identities

### Human owner
- Sole policy authority for routine research authorization, resource ceilings, dataset allowlists, and explicit activation/stop decisions.
- Uses a dedicated owner signing key kept outside the worker runtime. Prefer a hardware-backed, non-exportable Ed25519 key; recovery material is offline and separately protected.
- Signs a bounded authorization manifest, not a broad standing token.
- May revoke future work and request recovery. A signed authorization cannot retroactively make an unsafe or unauthorized action valid.

### Execution identities (separate principals, separate credentials)
1. `vincent-orchestrator`: reads approved task manifests and schedules work; no checkpoint write, storage administration, or deployment.
2. `vincent-cpu-worker`: executes the exact reviewed free CPU job; reads only its assigned inputs and writes only to one staging namespace. No owner/admin APIs.
3. `vincent-checkpoint-writer`: may publish a verified checkpoint generation only through the custody transaction API; cannot change policy, create identities, rotate trust roots, or delete prior generations.
4. `vincent-evaluator`: read-only access to a pinned candidate and approved held-out fixtures; emits signed, reproducible evaluation receipts. It is a machine evaluator, not an independent human.
5. `vincent-audit-exporter`: append-only receipt export to a separately administered provider log/object-lock facility where available; no model or policy write.

Do not reuse a credential across identities. Use workload identity/OIDC and short-lived tokens where supported; otherwise use narrowly scoped, rotated credentials held in the provider secret store. Never place secrets in Git, notebooks, Actions artifacts, logs, or chat. No identity receives account-owner, workspace-admin, bucket-admin, policy-edit, key-recovery and model-write powers together.

## 3. Signed authorization envelope

Every protected action requires a one-use owner-signed canonical JSON manifest containing:
- policy version and unique 128-bit nonce;
- action class (read, evaluate, train-candidate, publish-checkpoint, recover);
- repository, branch, immutable commit SHA, source/notebook path and source digest;
- exact model/checkpoint revision and SHA-256 manifest;
- dataset IDs, immutable revisions, rights-review status and payload digests;
- target workspace, CPU workload ID, storage namespace and permitted object prefix;
- maximum bytes read/written, maximum new storage allocation, wall-clock deadline and concurrency ceiling;
- expected base root revision, fencing epoch and lease identity;
- output/evaluation requirements, retention and expiry;
- explicit prohibition flags for paid compute, GPU, main/production, original checkpoint writes, quantization, pruning and distillation.

Reject missing fields, unknown actions, stale policy versions, expired signatures, reused nonces, changed source digests, broader-than-allowlisted paths, unpinned data, exceeded byte/time budgets and mismatched roots. Authorization is exact-commit and exact-action scoped; a new commit, retry with new effects, dataset revision, or larger budget requires a new owner signature.

## 4. Cryptographic verification and key lifecycle

- Verify the owner signature against a pinned public-key fingerprint in the protected policy registry. Use canonical serialization and domain separation per action type.
- Keep the private signing key outside GitHub Actions, Databricks jobs and Cloudflare Workers. Workers receive only the public key and a short-lived authorization result.
- Use distinct signing keys for owner authorization, provider capacity/lease attestations, worker receipts and checkpoint manifests. Do not claim independence where keys share the same owner-controlled recovery path.
- Prefer non-exportable provider KMS/HSM keys and provider-signed identity tokens. Key rotation is versioned; old public keys remain available to verify historical receipts.
- Revocation increments a monotonic policy epoch and denies new work. Already-running workers must revalidate the epoch before every commit/publish boundary and stop if revoked.
- No production signing key or custody root is to be created as part of this draft.

## 5. Transactional fencing and exclusive writer

Use one authoritative transactional root per protected namespace (for example a Delta table in the private Databricks catalog) with a unique namespace row containing root URI/hash, revision, monotonically increasing fencing token, allocation/usage bytes, active lease, lease expiry, writer principal and policy epoch.

- Only the custody transaction service may mutate the root. Worker identities cannot write the root table directly.
- Acquire a lease with a compare-and-swap transaction against the expected revision and current fence. A new lease increments the fence. Every staging write and final publication carries the lease ID and fence.
- Reject stale fences, expired leases, mismatched writer principals, duplicate lease IDs and non-monotonic revisions. A lease timeout alone does not release storage or prove the prior process stopped; reconcile the worker and storage state before issuing a new writer lease.
- Permit one active writer per namespace. Readers and evaluators remain read-only. Never use last-write-wins semantics for custody roots.
- If the provider cannot guarantee serializable/CAS semantics for the chosen root store, exclusive writer is NOT established and protected writes remain disabled.

## 6. Immutable checkpoint generation protocol

1. Preserve the original checkpoint at its pinned URI and SHA-256 manifest. It is read-only forever under this policy.
2. Write candidate state to a new generation-specific staging prefix. Never overwrite a published generation or reuse a prefix.
3. Include model/config/tokenizer identity, architecture and tensor inventory, dtype, optimizer state, scheduler state, RNG state, training step, data revision, source commit, parent checkpoint digest, byte count and per-object SHA-256 in a canonical manifest.
4. Stream and verify every object; require exact size and hash, complete object inventory, no missing shards and no unexpected files. Verify optimizer/RNG continuity and a deterministic resume smoke test before publication.
5. Commit the new root pointer with a CAS transaction requiring the expected prior root revision and current fence. A failed CAS leaves the staged generation unpublished.
6. Retain the prior immutable generation and its manifest for rollback. Garbage collection is a separate owner-authorized action after retention and recovery checks; workers cannot delete.
7. Export the signed publication receipt and manifest digest to append-only audit storage.

A candidate checkpoint is not promoted merely because the write completed. It must pass integrity, resumability, provenance, held-out evaluation and regression gates. No promotion to main or production is implied.

## 7. Audit and recovery

Each event records authorization digest, owner key fingerprint, policy epoch, nonce, principal, source commit, workload/run ID, lease/fence, timestamps, input/output hashes, byte counts, result and failure reason. Logs must be append-only and exported outside the worker's write authority. Never log secrets or raw private training examples.

Recovery is fail-closed:
- revoke the compromised principal and advance policy epoch;
- freeze new writes and reconcile active leases;
- verify last committed root and immutable object hashes;
- select the last fully verified published generation, never the newest partial staging prefix;
- require a new owner-signed recovery manifest and a fresh fencing epoch;
- preserve forensic receipts and quarantine uncertain generations.

A single owner who controls the owner key, provider account, audit sink, identity administration and recovery path can potentially rewrite the environment or suppress evidence. Cryptographic receipts make tampering detectable only if at least one trust anchor and audit copy are outside that owner's administrative control.

## 8. Dataset and training gates

A dataset is train-eligible only after immutable revision pinning, itemized source provenance, rights and attribution review, teacher/judge model terms, contamination checks, deduplication against evaluation sets, and signed admission receipt. A top-level dataset-card license alone is insufficient for heterogeneous upstream material.

Training requires all of: final policy activation; provider-verified free CPU workload and quota; verified storage allocation for the full candidate/optimizer/RNG/checkpoint envelope; read-only original checkpoint; exclusive fenced writer; approved dataset set; pinned train/eval code; held-out evaluation; deterministic baseline; rollback checkpoint; and a one-use owner-signed training manifest. If any gate is unknown or false, no training job is submitted.

## 9. Residual risks accepted by this design

- **Single-owner compromise:** theft/coercion/malware affecting the owner key can authorize malicious work. No service identity split fixes this.
- **Common-mode administration:** one person controlling provider accounts, key recovery, policies, logs and storage can defeat separation. Use an externally controlled provider trust anchor/audit sink where possible; otherwise label the system owner-administered, not independently attested.
- **Provider compromise/outage:** provider administrators may alter resources or deny access; provider-side attestations are not absolute proof.
- **Signing-key lifecycle:** loss can make new authorizations impossible; compromise may require full namespace freeze and recovery.
- **Transactional-store limitations:** isolation semantics, stale leases, eventual consistency or misconfigured ACLs can undermine fencing. Must be tested against the actual provider, not simulated only.
- **Audit completeness:** an append-only log controlled by the same owner is tamper-evident only relative to its cryptographic chain, not independently immutable.
- **Dataset legal ambiguity:** public metadata and aggregate licenses may not clear upstream content, annotations or model outputs.
- **Resource exhaustion:** free quotas can change, be throttled or be revoked. Never convert a free-tier failure into paid usage.
- **Model quality and training stability:** signatures and checkpoint hashes prove integrity, not learning quality, safety or generalization. Independent held-out evaluations remain necessary even though the evaluator is automated.

## 10. Proposed activation sequence (separate approval required)

A. Approve this policy text and threat-model acceptance.  
B. Inventory and pin owner public key, provider identity claims, external audit sink and provider capacity attestation.  
C. Implement in a non-production isolated namespace; prove negative tests for stale lease, replay, wrong digest, expired authorization, over-budget write, revoked epoch and concurrent writer.  
D. Run read-only and synthetic custody tests only; publish evidence.  
E. Review final diff, permissions and test receipts.  
F. Obtain explicit activation approval naming the exact policy commit, namespace, workload, dataset set and allowed action.  
G. Only then may the separately approved bounded training action be prepared; submission still requires the one-use training authorization.

## 11. Current disposition

APPROVED GOVERNING DESIGN; NOT ACTIVE. The existing multi-party authorization policy remains the live control until a separately approved cutover. Isolated reference implementation and tests may proceed. No identity, ACL, key, root, Worker, storage object, checkpoint, dataset admission or training state has been changed. Final activation approval is required before any live control-plane change.
