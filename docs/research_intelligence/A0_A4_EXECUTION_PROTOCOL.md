# A0–A4 experiment manifests and execution protocol

Status: prepared, quarantined and non-executable until owner/evaluator admission.

Implementation:
- `experiments/vincent_unified/a0_a4_manifests.py`
- `tests/test_v31_experiment_manifests.py`
- `docs/research_intelligence/A0_A4_MANIFEST_TEMPLATES.json`

## Manifest integrity

A concrete manifest requires real SHA-256 pins for the parent checkpoint, dataset manifest, task inventory, tokenizer, runner image and signed admission evidence, plus the source Git commit. The manifest constructor rejects missing or malformed pins, duplicate seeds, unsupported stages, incomplete resource budgets and invalid stage-specific combinations.

The constructor computes `authorization_message_sha256` over the exact source/checkpoint/data/task/tokenizer/runner/evaluator/seed/resource/stage/admission inputs. The external verifier callback receives:

```python
verify_admission(
    authorization_message_sha256,
    admission_evidence_sha256,
    admission_flags,
    stage,
) -> True
```

That verifier must validate owner and independent evaluator signatures against the pinned evidence bundle and the exact authorization digest. A complete boolean checklist alone never grants permission. Approved manifests require the same verifier again during validation/publication. Manifest expiration is checked at validation time.

`publish_immutable_manifest` writes once into an owner-only local directory, uses exclusive creation and fsync, and rejects changed bytes, symlinks, hard links and shared permissions. It is a local adapter; it does not create a remote custody boundary.

## Stage contracts

| Stage | Purpose | Non-negotiable design |
|---|---|---|
| A0 | Baseline reproducibility | Parent-only baseline; at least three unique seeds; frozen task, tokenizer, runner and evaluator pins. |
| A1 | Single-mechanism ablation | One allowed mechanism only; paired baseline/candidate; matched resource budget. |
| A2 | Matched-compute comparison | Preregistered baseline/candidate comparison; paired seeds/tasks; CPU/token/memory/storage limits. |
| A3 | Retention and regression | Separate retention inventory; catastrophic forgetting and critical-security limits; matched comparison. |
| A4 | Independent replication | Distinct evaluator identity, independent runner/evidence, fresh preregistered seeds and retention evaluation. |

All five templates are `TEMPLATE_HOLD`, with no private task content, dataset bytes, checkpoint bytes, production keys or fabricated hashes. A0–A4 final manifests cannot be materialized until the true pins and admission evidence exist. GPU, paid compute and promotion are permanently false in this manifest version.

## Actual-model campaign boundary

The manifest code does not admit the 29 registered datasets, read the private 617M checkpoint, start training, launch Databricks or assert a scientific result. Dataset/legal/privacy/contamination review, protected storage, external trust roots, evaluator sandbox and Databricks free-CPU authorization remain separate prerequisites. The templates are design artifacts, not training results or production approvals.
