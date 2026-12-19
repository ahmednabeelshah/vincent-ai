# Native 617M migration — 2026-12-19

## Scope and source lineage

This isolated branch imports the native-model implementation from `research/vincent-unified-native-20261219` at `11b6371320d340593e0b06bd3ea1bd15edc9ce4b`, while retaining the current `main` baseline `09b4dd1f2e15730c36f46c00bb5d44a8cecd7c0f`. It also imports the independently audited compatibility layer from `research/independent-integration-audit-20261219`. No originating branch is modified.

Imported native source includes the expanded V9B restore path, the 617M architecture, native tokenizer and training/data modules, checkpoint custody and RNG continuity, the autonomous experiment supervisor, bounded CPU notebooks, tests, and prior research ledgers/receipts. The source archive `Vincent_V9B_R1.zip` is a 56,369-byte code-only archive (36 entries; no model-weight file extensions). Private model weights/checkpoints are not included in this public repository.

## Verified native topology

- Full semantic network: **617,426,443** coefficients.
- Neural banks: **27**.
- Expansion blocks: **56**.
- Dataset registrations: **29**, independently counted in `frontier_dataset_registry.json`.
- Native inventory: 395 FP32 registered tensors / 73,586,059 coefficients plus 125 INT8 neural tensors / 543,840,384 coefficients. Quantization scales are separately accounted for and are not semantic model coefficients.

The 29 dataset registrations remain discovery candidates / quarantined. None is admitted for training by this migration.

## Actual Databricks CPU evidence

These are existing, independently retrieved Databricks run receipts, not claims that this branch launched a new run:

1. **Run 923476147549780** — `VINCENT_B_FULL_PARAMETER_INVENTORY_COMPLETE`; actual model, 617,426,443 coefficients, 27 banks, 56 blocks, parent unchanged, zero optimizer steps. This is inventory evidence only.
2. **Run 815314181418037** — `VINCENT_B_ACTUAL_TRAIN_ONLY_LEARNING_COMPLETE`; actual model, eight CPU optimizer steps across all 520 tensors (including 125 formerly frozen tensors), exact two-step reference/spool parity, parent unchanged. The training fit moved from 0/13 to 5/13 and calibration from 0/9 to 2/9, but generated answers remained 0/2. No persistent candidate, scientific admission, independent acceptance, or promotion.
3. **Run 1069911621680495** — `EXPLORATORY_ACTUAL_FOLLOWUP_COMPLETE`; actual model, 12 optimizer steps across two bounded adapter arms (1,024 and 2,048 trainable coefficients), 6 train rows, 4 dev rows and 4 retention rows. Both arms had zero exact generated answers; neither was eligible. Parent unchanged and weights, optimizer moments, clocks and RNG restored exactly. No persistent candidate or promotion.

The most recent exploratory result is **not a demonstrated intelligence improvement**. Its lower teacher-forced dev loss does not override zero generated-answer improvement and failed eligibility. These experiments must not be repeated as activity.

## Integrated agent contributions

- **Claude:** source-pinned verified learning, self-correction, provenance and experience curation components are included through the audited vendor layer. Proposer/verifier separation and quarantine contracts are retained. Native independent-verifier acceptance remains unavailable.
- **Codex:** source-pinned adaptive bank routing, representation alignment and retention-gradient projection are included. Prior contract screens passed, but native-model parity and quality are not established; mechanisms remain disabled by default.
- **Gemini:** bounded recursive reasoning and adaptive computation interfaces are included. Matched-compute evidence was negative; both mechanisms remain disabled by default and require explicit experimental acknowledgement.
- **Muse:** the cross-system compatibility layer is included as a synthetic/contract integration reference. Its combined mechanism is not promoted. The independent audit found and corrected layer-local routing, alignment-strength/switch, parameter-utilization and checkpoint-custody defects; native validation remains pending.
- **Independent integration audit:** source provenance and compatibility tests are imported. It explicitly does not authorize native validation, Databricks submission, scientific acceptance or promotion.

All six mechanisms in `vincent.cross_system.config.IntegrationConfig` default to disabled. No mechanism is silently enabled by the adapter. Recursive/adaptive strategies remain opt-in only because prior matched-compute results were negative.

## Autonomous research path

The imported path provides:
- hypothesis/arm planning and bounded experiment tickets;
- deterministic train/dev/retention cohort checks;
- matched controls and development-only selection;
- native training and evaluation;
- failure/retention analysis and negative-result ledger updates;
- scoped checkpoint snapshots with parent binding;
- exact optimizer-state/RNG recovery checks;
- bounded campaign journaling and worker-loss capsule support.

The controller is **not activated as a continuous scheduler**. `NativeResearch` requires an admitted parent factory, authorized data, free CPU and a private persistent POSIX root. `autonomous_host.py` is a read-only preflight, not an installer. A durable campaign still needs an authoritative protected CAS root registry and independent lease/custody controls. Databricks temporary disk is not a durable private scheduler. The current free exploratory policy permits bounded internal development only; it does not open sealed acceptance or authorize candidate promotion.

## Safety and release

- No private checkpoint or model weights are committed.
- Original parent remains immutable; all actual receipts report `parent_unchanged=true`.
- No sealed acceptance data is accessed.
- No unreviewed external dataset is used.
- No GPU, paid compute, local laptop execution, Vercel deployment, production mutation or MCP authentication change.
- `main` is unchanged; this branch is isolated.
- Synthetic 41K results and ledgers are preserved as historical evidence and preliminary contract fixtures, not used as native-model performance claims.

## Admission blockers

1. Dataset rights/reuse and provenance review for the existing corpus are not independently cleared. The 29 external registrations remain quarantined.
2. No independent data/verification authority or protected acceptance boundary is provisioned in the current execution context.
3. No durable private POSIX worker root, authoritative protected CAS registry or independent campaign lease is available for continuous autonomous execution.
4. The next output-head/tokenization experiment (`experiments/v9b_r3/cpu_head_research.py`) requires a fresh exact source/data/resource review. It uses the existing verified trading corpus and must not run until training rights and CPU memory/time admission are confirmed.

## Next research objectives

1. Diagnose tokenizer fragmentation and answer-token boundaries on the native tokenizer without changing weights.
2. Review the existing CPU output-head study as the next candidate; use matched CE-only, replay/KL and shuffled controls, fixed generated-answer evaluation and retention checks. Do not select on historical or sealed acceptance data.
3. Evaluate adaptive fusion only after exact disabled parity and layer-local native tensor dispatch are proven on the expanded V9B loader.
4. Keep recursive/adaptive computation disabled unless a new preregistered matched-compute study overturns the prior negative evidence.
5. Preserve every failure and negative result; schedule one bounded experiment at a time under the existing five-task coordination cap.
6. Require independent acceptance, statistically supported gains and retention checks before any candidate promotion. No model promotion or main merge is authorized.

## Durable execution receipt paths

- `docs/research_intelligence/receipts/actual-inventory.json` — native 617M inventory receipt (run 923476147549780).
- `docs/research_intelligence/receipts/actual-learning-terminal.json` — prior actual-model parity hold (run 82693068350132); retained as negative evidence.
- `docs/research_intelligence/receipts/815314181418037-actual-training.json` — curated receipt for the verified eight-step full-graph CPU run.
- `docs/research_intelligence/receipts/1069911621680495-exploratory-followup.json` — latest scoped exploratory run with exact optimizer/RNG recovery and no eligible candidate.



## Phase 5 — expanded V9B source repair and read-only admission (2026-12-19)

The previous `cpu_muse_cross_system_617m_diagnostic.py` was defective: it restored through the generic vendored `load_vincent_checkpoint` path rather than the expanded V9B restore path, and its referenced `configs/muse_cross_system_617m_diagnostic.json` did not exist. The correction adds:

- `configs/muse_cross_system_617m_diagnostic.json`: separate source-pin manifest with immutable Git blob SHA-1s for the expanded V9B loader, native architecture/tokenizer, cross-system adapters, Claude/Codex/Gemini/Muse implementations and their transitive vendored imports. The notebook independently verifies the config SHA-256 and every Git blob identity before importing PyTorch or native code.
- `notebooks/research/cpu_muse_cross_system_617m_diagnostic.py`: read-only CPU diagnostic using `verified_checkpoint` and `restore_expanded_checkpoint` from `vincent.neural_fusion.expanded_fusion`. It hashes the parent before/after, measures semantic coefficients without counting quantization scales, checks peer/block/dataset counts, binds all four systems, checks disabled parity, and reports optimizer/RNG custody without assuming optimizer files exist in an inference checkpoint.
- No training, optimizer steps, dataset reads for training, checkpoint writes, candidate creation or promotion. Dataset rights remain unresolved; 29 registrations remain quarantined.

The diagnostic is a compatibility/admission test, not evidence of an intelligence improvement. The actual five-arm learning experiment and autonomous scheduler remain blocked on admitted training data and persistent custody/lease infrastructure.
