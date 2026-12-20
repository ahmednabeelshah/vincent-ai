# Actual native-model CPU campaign package

Status: **BLOCKED_EXTERNAL_PREREQUISITES**. This package prepares a reproducible campaign contract; it does not start Databricks, load the private checkpoint, read the dataset corpus, train, or evaluate Vincent Native.

## Prepared components

- Baseline notebook: \`notebooks/research/cpu_unified_actual_baseline.py\`
- Scoped actual-model notebook: \`notebooks/research/cpu_unified_actual_scoped.py\`
- Synthetic growth contract notebook: \`notebooks/research/cpu_adaptive_growth_v3_contracts.py\` (not an actual-model training notebook)
- A0–A4 manifest builder and verifier: \`experiments/vincent_unified/a0_a4_manifests.py\`
- A0–A4 stage templates: \`docs/research_intelligence/A0_A4_MANIFEST_TEMPLATES.json\`
- Stage protocol: \`docs/research_intelligence/A0_A4_EXECUTION_PROTOCOL.md\`
- 29-dataset evidence workpack: \`docs/research_intelligence/DATASET_ADMISSION_WORKPACK_29.json\`
- Native coding paired evaluator: \`experiments/vincent_unified/native_coding_eval.py\`
- Local CAS/lease contracts: \`experiments/vincent_unified/v31_custody.py\`
- Ed25519 owner/evaluator trust registry: \`experiments/vincent_unified/trust_registry.py\`
- Databricks operator request template: \`docs/research_intelligence/DATABRICKS_CPU_CAMPAIGN_REQUEST_TEMPLATE.json\`

The two actual-parent notebooks now pin the updated dataset-admission source blob. The Databricks request JSON pins the source commit and notebook blob hashes for the prepared revision. A later code change requires refreshed pins and a new signed campaign manifest.

## Admission order (no bypass)

1. Dataset owners/legal/privacy/security reviewers complete each record in the 29-dataset workpack. All required claims—including license/usage scope, source provenance, content integrity, schema, deduplication, contamination, privacy, security, training suitability and evaluation suitability—must be evidenced. Two authorized reviewers sign the exact immutable evidence bundle. Dataset records remain quarantined until independent verification succeeds.
2. The checkpoint owner provides read-only access to the exact parent checkpoint, SHA-256 digest, semantic inventory and lineage. Independent custody verifies the checkpoint bytes and owner-controlled storage. Do not place private checkpoint bytes in GitHub.
3. The trust owner provisions the Ed25519 root and distinct owner/evaluator public-key identities, revocation snapshot and durable replay protection. Private signing keys stay in a secret manager. The signed authorization must bind the exact source commit, parent/candidate, dataset and contamination manifests, tokenizer, runner image, task inventory, stage, seeds and resource limits.
4. The Databricks administrator attests workspace/global visibility, runner ACLs, reviewed job state, CPU-only free-compute entitlement and removal/disablement of unsafe legacy launch paths. Databricks MCP was unavailable in the preparation session; no workspace or job identifier is known.
5. The evaluator owner provisions a disposable, network-isolated sandbox and independent signer. Local process limits alone are not a network isolation boundary.
6. The compute owner measures and authorizes CPU, RAM, wall-time and storage budgets. No GPU or paid fallback is allowed by this campaign template.
7. The research owner freezes acceptance/retention splits and the A0–A4 plan and signs the authorization-message digest before execution.

## A0–A4 execution sequence

A0 establishes the parent baseline with at least three unique seeds and the pinned runner/tokenizer/evaluator. A1 changes one declared mechanism only. A2 compares candidate and baseline at matched compute. A3 evaluates retention and regressions on a separate held-out inventory. A4 repeats the selected protocol with a distinct independent evaluator and fresh preregistered seeds.

For all paired stages, preserve exact task and seed pairing; keep a separate acceptance set and retention set; report functional correctness, pass@1/pass@k, reasoning accuracy, repair success, security-critical findings, retention regressions, CPU time, tokens, peak memory and checkpoint lineage. The campaign scorer separates native forward passes from tools, external model calls and agent orchestration. A tool-assisted result is not a native-intelligence result.

No candidate is promoted by this package. Promotion requires an independent review and a separate owner authorization, outside the experiment runner.

## Resource estimation (measure, do not guess)

The true checkpoint dtype, serialized size, optimizer state, per-step CPU cost and dataset cache footprint have not been exposed to this preparation environment. Accordingly the request template leaves all capacity fields null. Before scheduling, run an owner-approved, low-step calibration only after every admission gate passes, and pin the measurement receipt.

- Storage lower bound must account for parent checkpoint + candidate checkpoint + optimizer state + staged checkpoint writes + admitted dataset/cache bytes + receipts/logs + recovery margin.
- Peak RAM must be measured with the actual model loader, optimizer state (if the stage trains), sequence/batch buffers, dataloader workers and cache enabled.
- CPU wall-time budget must be based on measured seconds/step across representative tasks, training steps, evaluation tasks, independent repeats and recovery overhead.
- CPU core count and host type must match the workspace's free-compute entitlement and policy.
- Set hard time, memory, token, storage, attempt and concurrency limits in the signed manifest. Fail closed before checkpoint loading if any limit or attestation is missing.

The semantic-coefficient inventory alone is not enough to infer disk, RAM or optimizer requirements; no numerical estimate is fabricated here.

## Submission and recovery

\`DATABRICKS_CPU_CAMPAIGN_REQUEST_TEMPLATE.json\` is an operator-owned blocked request envelope, not a Jobs API payload and not a submission receipt. The authorized Databricks owner must fill real workspace/compute/job fields and use the approved workspace submission path. The preparation code deliberately contains no Databricks credentials, HTTP submission path or fabricated run ID.

Before and after each bounded workload, the lease holder validates its fencing token. Checkpoint snapshots are content-addressed and lineage-linked; independent custody receipts bind the exact checkpoint to the run and fencing epoch. On interruption, a new worker waits for lease expiry, acquires a higher fencing epoch, verifies the last terminal receipt and resumes from the last independently verified immutable parent. Any integrity, signature, admission, budget or regression failure preserves the parent and forces rollback/HOLD.

## Current stop state

- 29 datasets registered; 0 admitted.
- Actual native checkpoint digest and protected storage location not available.
- Production Ed25519 roots/keys, independent custody operator and evaluator are not provisioned.
- Databricks MCP unavailable; no workspace ACL/free-CPU attestation or run receipt.
- No actual A0–A4 training, inference, coding benchmark, neural-growth experiment or scientific improvement result is claimed.
