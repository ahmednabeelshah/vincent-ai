# V3.1 completion tooling (engineering only)

This adds review tooling to the existing V3.1 modules without changing the
parent loader, source pins, existing dataset registry, existing scientific
results, controller, or production. The only CI inputs are public metadata
and invented fixtures. No private input or actual-model evaluation is authorized.

## Evidence preparation

- `v31_completion.verify_snapshot`: in an authorized private environment,
  hash every explicitly selected split file against its exact upstream
  40-character revision and declared byte inventory. The returned snapshot
  digest binds repository, revision, split, inventory and total bytes.
  It is NOT a license audit, row verifier, or admission. The downstream
  reader must consume only those pinned files and verify them again before use.
  The upstream revision/inventory relationship must be independently verified.
- `audit_workpack`: compare the workpack with the registered identities and
  report missing fields and reviewer identities/signatures. It never approves
  a row. Reviewers still have to verify source-specific rights, privacy,
  security, row integrity, deduplication and contamination and use the
  existing frontier dataset admission gate. Do not publish private row hashes
  or sealed evaluation inventories in this public repository.
- `check_evaluation_cases`: compare signed, isolated-executor case observations
  against a separately pinned spec of input and canonical expected-output
  SHA-256 values, with task/split, checkpoint, runner image and seed binding.
  Works for deterministic coding I/O, debugging I/O, reasoning answers and
  retention cases. Nonzero exit, timeout or incorrect output fails the case.
  It does NOT run generated code, interpret reasoning quality, or manufacture
  a native forward receipt. A real independent evaluator must supply the
  sandboxed language adapters, sealed specifications, actual native telemetry
  and verified signatures. Integrate its real measurements into
  `native_coding_eval.score_coding_campaign` for matched paired scoring.
- `restore_drill`: recreate all checkpoint lineage in a separate empty CAS
  and check exact object and manifest readback plus unchanged source lineage.
  Both stores and leases must be genuinely authorized before a private drill.
  A failed drill may leave partial objects in the destination; isolate and
  retain or dispose of that recovery store through its custodian. Never target
  the production parent or a live candidate store. The receipt is not an
  independent custody or disaster recovery attestation.
- `cpu_preflight`: validate exact-source reviewed CI, fresh normalized CPU
  preparation fields, observed zero active count, no GPU/paid compute,
  zero timeout overrides and no submission. The connector's actual responses
  must be normalized by the authorized operator with provenance; fixtures
  are not attestations. Missing fields fail closed. A READY result is not
  a workspace-level claim or job authorization.
- `build_approval_request` / `audit_approvals`: bind an existing held A0-A4
  manifest to a digest of six distinct evidence pins and a time-bound
  detached signature request. Require six distinct externally verified
  identities across dataset rights, dataset provenance, custodian, evaluator,
  workspace administrator and execution owner. Even complete verified
  evidence returns EVIDENCE_REVIEWED_NOT_AUTHORIZED. Actual registry admission,
  approved plan registration, fresh CPU PREPARE and separate owner execution
  authorization remain the controller's responsibility. No job submission API
  is called, and no trust root or signature is generated.

All five stages, including A4 independence, retain the existing manifest
validation. Callers must pin the evidence mapping using
`admission_evidence_sha256 = v31_completion.digest(evidence_pins)`.
Outputs contain no raw private dataset content or generated code, but may
contain sensitive digest identifiers; keep real receipts in protected custody.

## Testing

The existing branch-scoped `vincent-v31-contracts.yml` discovers
`tests/test_v31_completion.py` on standard GitHub-hosted CPU. Tests cover
all five workstreams including tampering, missing evidence, duplicate
identities, invalid paths, corrupt checkpoint, mismatched case/runner,
stale preflight, and no execution or promotion from a complete fixture.
The explicit fixture verifiers do not establish real-world signatures.

Use existing historical checkpoint readback run 915824078986314 and
inventory run 1000977301944774. Do not repeat them. The new tests are
engineering contracts only, not evidence of native intelligence improvement.
