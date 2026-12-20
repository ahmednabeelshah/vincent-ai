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


## Execution update — 2026-12-19, exact reviewed diagnostic

- Current verified source commit: `c6ee1c72960620b2d82db5d0e2e5edcfcb2127fb` (branch remains isolated; no main merge).
- Corrected read-only diagnostic: `notebooks/research/cpu_muse_cross_system_617m_diagnostic.py`; SHA-256 `e79112837f72ae04e032b4cb3db358c176472d5901578a32f5124bab652a17cb`. It uses `verified_checkpoint` and the expanded `restore_expanded_checkpoint` loader, not the generic standalone loader.
- Restored config: `configs/muse_cross_system_617m_diagnostic.json`; SHA-256 `8a7e8d8f1d15b7cc0e3fb1e9eee4d3b0be1281adeed678ef42d95d6d487a4610`; 27 immutable source Git-blob pins. Config and notebook are independently checked by `tests/test_muse_v9b_source_pins.py`.
- CI: native contract run `50523249788` **SUCCESS** on exact commit `c6ee1c7...`; reviewed research run `50523249860` **SUCCESS** on the same commit. Native test job `155893293689` passed, including source-pin tests. Earlier failures were repaired: retired-notebook test now targets the expanded loader, and the workflow test command continuation is valid.
- Databricks CPU read-only diagnostic submission: job `562072799834629`, run `771770153961364`, task run `843007359161815`; exact reviewed source commit `6a32f451b680ffda0820182c75797dce4dbb0a7d`. Run terminated `INTERNAL_ERROR/FAILED`, report `NO_NOTEBOOK_RESULT`, task execution 13,000 ms, no quota denial. No measured native topology/checkpoint/adapters results are available from this run. Do not infer checkpoint access or claim the diagnostic passed.
- The failed source was terminal and reconciled. A second submission attempt was rejected `HOLD_RESERVATION / ALREADY_CONSUMED`; no duplicate run was created.
- The 29 datasets remain unapproved. No training, A0–A4 experiment, candidate creation, promotion or continuous scheduler activation occurred. The CPU route itself is available and does not require the generic checkpoint permission claim; actual private checkpoint file access remains unverified because the diagnostic produced no result.
- Existing historical receipts remain unchanged: inventory `923476147549780`; full-graph `815314181418037`; scoped follow-up `1069911621680495`. Do not repeat them.

## Current blockers

1. Diagnose the Databricks task's `NO_NOTEBOOK_RESULT` failure and re-establish a valid read-only execution reservation; do not resubmit the consumed source blindly.
2. Obtain independent rights/provenance clearance for any dataset split before training or paired baseline/integration learning experiments.
3. For persistent autonomous research, provision protected private POSIX storage, authoritative CAS root registry and independent lease/checkpoint custody. No scheduler activation until these gates pass.
4. Native cross-system quality remains unproven. Claude/Codex/Gemini/Muse adapters are source-pinned and statically/contract tested, not yet accepted on actual native outputs.


## Final CI and branch-head reconciliation — 2026-12-19

- Latest branch head at this update: `356ce3e0272342a9fb40ee7903ca7e35a45becf1`. The exact diagnostic source commit remains `c6ee1c72960620b2d82db5d0e2e5edcfcb2127fb`; notebook bytes and config were unchanged by the later documentation-only commit.
- Native migration contract workflow run `50523483253`, job `155893788662`, on branch head `356ce3e...`: **SUCCESS**. It reran the native/cross-system contract suite and source-pin regression after the documentation/handoff update.
- Exact diagnostic-source CI remains: reviewed research `50523249860` SUCCESS and native contracts `50523249788` SUCCESS on `c6ee1c7...`.
- The only actual Databricks diagnostic remains run `771770153961364` FAILED with `NO_NOTEBOOK_RESULT`; no native measurements were returned. The source reservation is consumed and a retry was blocked. The green GitHub CI is not native checkpoint validation.


## Execution recovery — 2026-12-20

- Latest source lineage: granular adapter-stage reporting was added in `f0cf00d4742cfeb261e9f9d577f9c3c5d5a0611b`; source-hash/test updates followed in `dcb732beb9fa5a8cb648672532dd7540730820e6`; exact-path expanded V9B module loading was added in `ce021e6e878c04693767664146d95cadcfe00c74`; its exact reviewed hash was pinned in `c6b0d0a7a007a7f2af4ab1fd0d1990a801f492e8`. The current branch head is `1f61bacb4bdbd42b0b7ad88a9b7eab158af4e884` (no main merge).
- Databricks run `57528023738337` is terminal at the Jobs layer (`SUCCESS`), but its diagnostic report is `FAILED`. Compact failure codes `[6, 9]` map to `adapter_binding_and_parity` (stage 6) and `TypeError` (exception code 9). The original message/traceback was not included in the status receipt. This is not an expanded-fusion import exception; stage 9 in the original map is a different stage.
- PyTorch is already fixed by the pinned CPU dependency bootstrap. The diagnostic now records exact expanded-fusion import status, uses an exact local package-spec loader to avoid runtime package-name collisions, and preserves adapter sub-stage/error/traceback details in the durable report.
- Exact notebook SHA-256: `7129459533f22948a1b19412689dc2028e9dde1d396b8347ebd466f52593c67a`.
- Reviewed-research CI `50561833912` — SUCCESS on `c6b0d0a...`. Native contract CI `50561833873` — SUCCESS on `c6b0d0a...`; pinned CPU dependencies and stand-in native/cross-system contract tests passed. Earlier loader-source native CI `50561726311` failed only because the notebook SHA assertion was stale; the assertion was corrected in `c6b0d0a...`.
- Databricks CPU preparation for the exact reviewed source returned `READY` with CPU-only/free compute. One submission produced registered run `671746222900074`, job `1051861422543456`, task run `613387115967915`, on commit `c6b0d0a...`. The controller's immediate response was `HOLD_READINESS`, but the run is registered and reported `RUNNING`; do not submit another copy. No measured result is available yet.
- A prior preparation attempt on earlier commits returned `HOLD_READINESS`; a separate connection probe showed `global_visibility_attested=false` and missing `inventory_scope_attested` in generic standing-policy diagnostics. The current CPU preparation later returned READY. The CPU route does not require the generic standing-policy or dedicated checkpoint permission claim.
- No new native measurement, optimizer step, checkpoint write, candidate, promotion or training experiment is claimed until run `671746222900074` returns a terminal receipt. Existing 27 banks, 56 blocks, 29 dataset registrations and historical negative results remain unchanged.

## Immediate next gate

Reconcile run `671746222900074` to terminal status and inspect its durable report. If it identifies a remaining adapter TypeError, repair that exact call site, update the source-pin/hash test, obtain successful reviewed and native CI, then request a fresh CPU prepare. Never duplicate the active run. Training/A0–A4 and continuous autonomy remain gated by dataset rights/provenance and private persistent CAS/lease/checkpoint custody.


## Follow-up diagnostic execution — 2026-12-20

- The prior free CPU diagnostic run `671746222900074` (job `1051861422543456`, task `613387115967915`) terminated at the Jobs layer with SUCCESS but returned diagnostic FAILED, failure codes `[99, 9]`. This maps to an unmapped granular stage plus `TypeError`; the report's expanded-loader runtime object was empty and the compact receipt omitted the exception text. The run performed zero optimizer steps and wrote no checkpoint/candidate. It is reconciled terminal.
- Source repair `85597abf52b09473171f36963898a8064f4dddc8` adds stage codes for every granular adapter substage, captures expanded-loader import exceptions before re-raising, and stores failure stage/code/type/message/traceback under runtime diagnostics. Exact notebook SHA-256: `1b85d8777b3a0d3dc1ccf31cd337cc2494bb0862b95d698c5954c38f177530ab`.
- Source-pin/test commit `8489b9f6799e8bd231cead51ab1f24cde9c083a2` pins that exact hash and asserts granular-stage/error reporting. Reviewed-research CI `50562158107` — SUCCESS; native contract CI `50562158116` — SUCCESS. The earlier run `50562132047` failed only because its source-hash assertion still pointed to the preceding notebook hash; the later exact-hash test commit fixed that.
- Fresh CPU admission for `8489b9f...` returned READY. One and only one new free CPU diagnostic was submitted: job `448168208788711`, run `436448533970590`, task `75520270634595`. At this update the run is RUNNING; no terminal report or native measurements are available. Do not submit a duplicate.
- No training, optimizer step, checkpoint write, candidate creation, promotion or A0–A4 experiment occurred in the follow-up diagnostic. The 29 datasets remain quarantined/unapproved. Persistent CAS/checkpoint/lease custody remains unavailable for continuous autonomy.

## Next action

Poll and reconcile run `436448533970590` once it reaches terminal state. Use the newly surfaced stage/error/traceback to repair the precise remaining failure if needed. Do not start A0–A4 learning or activate the autonomous scheduler until dataset rights/provenance and private persistent CAS/lease/checkpoint custody are admitted.


## Runtime adapter recovery and native diagnostic handoff — 2026-12-20

### Verified implementation repairs

- **Gemini uniform-loop defect:** the actual vendored `RecursiveVincentAdapter.__init__` registers `backbone_step_gate` and `backbone_anchor_mix` as `None` unless `share_backbone_layers=True`. Its `_run_shared_backbone_step` unconditionally indexes both parameters on the `mode == "uniform_loop"` path. `GeminiAdapter.recursive_config` now sets `share_backbone_layers=True` only for enabled recursive reasoning without adaptive computation; adaptive-halting mode leaves it false and uses the reasoner path. The wrapper adds ephemeral adapter parameters only; it does not mutate or rewrite the native parent checkpoint.
- **Native invariant receipt:** the 29 registered datasets are included in `measured_native["dataset_registrations"]`, matching the final invariant loop. Without this, the diagnostic raised a `KeyError` despite the separate dataset registry count being available.
- **Report/control-flow boundary:** diagnostic JSON serialization and task-local receipt persistence are separated from `dbutils.notebook.exit`. The notebook exit is outside the `BaseException` handler that classifies model/diagnostic failures, preventing a Databricks control-flow signal from being reclassified as a new diagnostic failure.
- All adapter paths are covered in the CPU contract suite: all vendored Claude/Codex/Gemini imports, Claude verification/experience validation, Codex disabled delegation and active 27-bank routing, Gemini disabled/uniform-loop/adaptive-halting forward calls, Muse disabled identity, runtime dependency lock versions and parent-weight immutability in wrapper tests.

### Exact source and CI

- Latest code/test commit: `caea51d76de45e5a9618e61dd724e6e39495eeae`.
- Branch: `research/native-617m-migration-20261219`; no main merge.
- Exact read-only diagnostic SHA-256: `8539c54d2b719b92b042e932ac1cfaf7e9845777c3f52c028a5bc8e9f67a48d7`.
- Reviewed research CI `50564396541`: SUCCESS.
- Native migration contract CI `50564396607`: SUCCESS. Pinned CPU dependencies, source-pin assertions, expanded-loader import and all vendored adapter runtime tests passed.

### Reconciled native diagnostic receipts

All listed runs used Databricks CPU only, with zero optimizer steps, no checkpoint write, no candidate and no promotion:

- `436448533970590` on source `8489b9f...`: stage 37 `gemini_experimental_forward`, `TypeError`. Root cause was the missing shared-backbone gate/anchor-mix parameters on uniform-loop mode. Repair committed in `34613e7...` and exercised by CI.
- `95408451416267` on source `ec50698...`: checkpoint/invariant stage `KeyError`; the measured topology dictionary omitted `dataset_registrations`. Fixed by the dataset-count receipt change in `5ec9e5f...`.
- `476420136059728` on source `f7b1caf...`: granular stage 47 identified the same missing measured dataset key before that repair was included.
- `845848827719363` on source `5ec9e5f...`: report-assembly stage 53, error code not mapped by the compact status receipt. Receipt construction was split field-by-field in `89948dc...` so the failing operation could be isolated.
- `663989324351287` on source `e6ef72a...`: report-handoff stage 70, unknown exception code. The remaining code path at this stage was post-assembly report emission; the notebook exit signal was inside the diagnostic `BaseException` handler. The control-flow boundary was corrected in `633081d...`, with source-hash and regression checks pinned in `caea51d...`.

The last actual native run above is **not** a successful native diagnostic. The latest report-handoff fix is CI-validated, but its native execution remains pending CPU admission.

### Current Databricks gate

- Latest source review digest: `4db95521f45078b41dc823999c591ce7b736621938548c0f3f48f017dd3db0b7`.
- Exact source review and both GitHub CI gates passed.
- Read-only CPU prepare for commit `caea51d...`, CI run `50564396541`, returned `HOLD_READINESS` with `SCOPED_EVIDENCE_VERIFIED` and `active=0`. No new job was submitted.
- Connection probe: Databricks OAuth/read access verified; visible active jobs = 0; global visibility attestation remains false. Generic standing policy is not configured and reports missing attestations, but the capabilities response explicitly says the generic standing-policy/checkpoint-permission claims do not gate the CPU research route. The CPU controller's present `HOLD_READINESS` is nevertheless a hard gate; no available in-chat administrative action can issue the missing controller readiness/inventory attestation. Do not resubmit or bypass until an authorized controller/owner attestation changes the result to `READY`.

### Remaining migration constraints

- Dataset registry: 29 entries, all quarantined/unapproved. No learning/A0–A4 training experiment until independent rights/provenance admission.
- Continuous autonomous scheduling remains dormant pending protected private POSIX persistence, authoritative CAS root registry and independent lease/checkpoint custody.
- Keep free CPU only; no GPU, paid compute, local laptop, production mutation, main merge, checkpoint promotion or duplicate runs.
