# Native governance and experiment admission audit — 2026-12-20

Repository: `ahmednabeelshah/vincent-ai`  
Branch: `research/native-617m-migration-20261219`  
No main merge or production deployment.

## Verified native result (do not repeat)

The read-only native diagnostic `1000977301944774` remains terminal PASS: job `799822859192435`, task `521303172184525`, exact semantic invariant 617,426,443, 27 banks, 56 blocks, 29 registrations. It used free CPU only, `a10=false`, zero Job/task timeout overrides and no quota denial. All adapters were present; disabled Gemini/Codex parity deltas were zero; parent checkpoint and RNG were unchanged after restoration; zero optimizer steps/training/candidate/checkpoint write/promotion. The diagnostic is actual-model compatibility evidence, not an intelligence improvement. It must not be repeated merely to demonstrate activity.

## Databricks controller evidence

Latest post-run checks:
- Databricks OAuth and scoped secondary-run read are verified.
- Scoped visible active run count: `0`; scoped inventory API reports its own result as verified.
- Vincent General capabilities report free workload `research-cpu-v1`, accelerator CPU, `paid_compute=false`, Job timeout `0` and task timeout `0`.
- Shared lease is **IDLE**. The earlier BUSY/UNRESOLVED view occurred during a running diagnostic and cleared after that run terminated. No stale lease remains; do not retire or cancel anything.
- No Qwen480 run or other active job was terminated, rewritten or reconfigured.

The generic workspace policy remains unconfigured/invalid: `standing_policy_configured=false`, `standing_policy_valid=false`, and `global_visibility_attested=false`. The controller reports `workload_count=0` and these missing attestation keys: `reviewed`, `cpu_tests_passed`, `runner_acl_verified`, `free_compute_verified`, `legacy_launches_retired`, `inventory_scope_attested`.

The live policy binding is current within its validity window but all six Boolean flags are false and its workload registry is empty. This is not an expiry error. The installed MCP tool catalogue exposes capabilities, workload listing, scoped connection/run reads, source review, CPU preparation/submission, status and reconciliation. It does **not** expose a Databricks workspace-owner API to attest global visibility, inspect/change workspace-wide ACLs, attest runner identity, register generic standing workloads, or sign/retire legacy launch paths. A Cloudflare account Super Administrator membership is not Databricks workspace-owner authority.

The global visibility result cannot be inferred from the scoped Jobs list: the Worker transport requests active Jobs visible to its OAuth principal; it does not prove that every workspace principal, legacy launcher, inactive/terminated job or external job path has been inventoried. The readiness worker contains scoped evidence collection but no owner-complete inventory/ACL proof is surfaced through the current MCP. Do not flip the global policy booleans, synthesize workload records, disable unknown launch paths, or use another API to bypass these checks.

### Required Databricks workspace-owner action

An authorized Databricks workspace owner/admin must provide and sign:
1. Workspace-wide identity and Jobs/permissions inventory, including every principal and runner ACL relevant to the secondary research workspace.
2. A complete inventory of active, inactive and legacy launch routes, with evidence that retired launch paths are actually disabled; do not terminate legitimate active jobs to manufacture this evidence.
3. An independently verified free-compute policy and runner identity/ACL receipt.
4. Signed source-review and CPU-test evidence bound to exact immutable Git commits, plus the complete inventory-scope and global-visibility attestation.
5. A valid standing-policy record with a non-empty exact workload registry only after all evidence is verified.

The CPU route is separately documented by capabilities as not requiring the generic standing-policy or checkpoint-permission claims. That is why the exact reviewed CPU diagnostic could return READY and complete while the global standing-policy probe still showed false. This scoped exception is not a global governance clearance.

## GitHub implementation and CI

- Admission hardening implementation commit: `0622602eb1583570f402fc763e705c7c31648aa5`.
- Admission regression commit: `854df262dbc3a486db8674ce5cf630c117dbe7f3`.
- Per-dataset audit commit: `bbc531a6e813853ecdecb2c4646270f9af535ce0`; report: `docs/research_intelligence/DATASET_ADMISSION_AUDIT_20261220.md`.
- Source-pin refresh and generated-notebook alignment commits: `25f90e84b4e591ecfe12203525ce82c6b8d11917`, `e98fbd0ea17c584b098bdc19b743fb9c34f87ec7`, `2bd0bf341bcffb5cad09c68cc21217d3c12942ba`.
- Exact final code/test commit: `f4e4edbd22083e36001b0265a69e40d8ebbec2c9`.
- Reviewed-research workflow `50569050206`: SUCCESS.
- Native migration contracts `50569050212`: SUCCESS; **92 passed, 27 subtests passed**.
- Fresh Vincent review digest for the read-only diagnostic plus its configuration and changed dataset-admission dependency: `1d22ce9474fdd752326fe5d327ca81f77bbc61cb5a0054567429aaa1d19d2eb2`.
- Diagnostic notebook SHA-256: `9d34d8e3435d55724e232e84a272fe0800189a55d5d660a3b589ba80c34306e8`; source-pin config SHA-256: `6ddc4651b3f155fd8d5af1f8e6239cab096799cc37b2580ecba22255be785db3`; updated admission module SHA-256: `6f6be4af840a7cf6cb2b36f63c35e2a68eb77b5b3f8622d4d683d219d4c29b93`.
- The diagnostic notebook change only refreshes the pinned config digest after the admission module's source blob changed; the successful native run was not repeated.

The admission implementation changes `frontier_datasets.admission` to fail closed unless a time-bounded signed evidence envelope is supplied. It requires two distinct reviewers, immutable revisions, SHA-256 evidence sources for each criterion, a phase-specific evidence set and an Ed25519 verifier provided by an independently managed trust store. Bare Boolean values and metadata-only receipts cannot authorize row selection. No reviewer trust root or production signature verifier has been installed; the default production result remains `HOLD_EVIDENCE_VERIFIER_UNAVAILABLE`. Unit-test verifier stubs exercise schema logic only and do not admit data.

## Dataset disposition

The registry remains unchanged: 29/29 records are `pending_review`, all `training_approved=false`, overall status `discovery_candidates_not_admitted`. The per-source public-card audit records a disposition and identified license/provenance concerns for each candidate. That is a metadata/card-level audit, not a complete row-level rights, privacy, contamination or scientific-quality certification. No full dataset archive or row corpus was read or copied into an execution environment. No row was admitted, no registry flag changed, and no training was started.

Before any approval, each exact immutable revision requires independently signed evidence for:
- access, full upstream license chain and explicit commercial-training permission for the intended scope;
- original source and teacher/model output provenance, row-level lineage and attribution;
- privacy/security, including personal/sensitive data, secrets, private code and prompt/response data;
- benchmark/test contamination, duplicate and semantic leakage;
- schema correctness, answer/label accuracy and independent row-verifier quality;
- private storage, access control, retention/deletion, and checkpoint/data custody.

No dataset presently satisfies this evidence conjunction. Some dataset cards claim permissive licenses, while others explicitly use non-commercial/share-alike, mixed or unspecified terms; a card-level license label is not enough to approve a merged or distillation corpus. Keep all 29 quarantined.

## Experimental protocol recovery

The inspected branch has no canonical `A0`–`A4` protocol manifest or files. Do not invent an A0–A4 mapping or relabel other experiments:
- `experiments/v9b_r3/PREREGISTRATION.md`, `NATIVE_CPU.md`, `INDEPENDENT_EVALUATION.md` and `REPLICATION.md` document the actual R3 work. Replication records A/B as failed/negative and C/D as not ready/not run.
- `experiments/v9b_next/PROTOCOL.md` specifies offline CPU software diagnostics only; the README explicitly says these do not start private model training or update checkpoints.
- `experiments/v9b_r3/cpu_head_research.py` is an actual-native output-head study, but it requires the existing private `native_unification_inputs_v2` corpus and validation split, an immutable parent and admitted private custody. Those dataset/storage/rights admissions have not been independently evidenced.
- The R3 independent-custody contract requires external science/custody/repeat authorities and private sealed evaluation. Those signers and secure trust anchors are not provisioned here.

Current dataset-backed A0–A4 eligible count: **0**. No training or experiment submission was made. Prior negative A/B findings and earlier actual-native outcomes remain preserved; no candidate, optimizer, checkpoint or production state was changed.

## Hard constraints

Free Databricks CPU only; timeout overrides zero. No GPU, paid compute, agent-local training, Vercel/production deployment, main merge, checkpoint write, promotion, duplicate diagnostic or interference with Qwen480. Do not activate autonomous scheduling until private durable POSIX storage, authoritative CAS registry, independent lease/checkpoint custody, and dataset rights are separately admitted.
