# Vincent AI architectural course correction — 2026-12-21

## Decision

Vincent's primary development target is its own native learning, reasoning, memory, routing and self-correction. Do not continue standalone coding-agent feature work, adapter expansion, repetitive model comparisons, or proxy-only evolution cycles without a specific architectural need. Preserve all completed coding research and its isolated branches. Treat external models as optional diagnostic tools for a measured capability gap; they must not become a required Vincent dependency.

This is an architecture audit and policy correction. It ran no model, native training, benchmark, code-generation task, or weight transfer. The read-only audit budget was GitHub source/receipt inspection only; stopping criterion was a source-backed capability map with no unresolved branch or receipt identity. That criterion is met.

## Recovered state and receipts

- Main remains at 09b4dd1f2e15730c36f46c00bb5d44a8cecd7c0f.
- Native persistence repair branch research/autonomous-intelligence-repair-20261221 is at e3f34a678dc2017abaacdcd891c7037af00b8cea. Run 50716064110 passed 13 evolution tests and 1 native-feedback contract test on code commit d316de95fdcf56f4fbd1e13ec1db465b7a8a06b5.
- Coding adapter work remains isolated. Run 50716270347 completed successfully from 5933dce3631999dc5c84349de680ec2886f12ec9. The adapter diagnostic run 50721448215 completed successfully with 19 tests on 9e86d33b66406eaa6932b54e6ee53054b3db1f46. No genuine Vincent repository implementation, independently verified model-generated change, or draft PR was demonstrated. No further model evaluation is authorized by this correction.
- Authoritative public evolution state was reread from research/vincent-public-evolution-state at commit ee403143c61e94077ac7ca99be203f601323864e; research_state/public_evolution.json blob d582f97feb506315552a1a772af415d174cdcbc7 records run 239 / 50723319688, 2,092 PUBLIC_SYNTHETIC_ONLY trials, 8 accepted proxy candidates, 40,954,800 optimizer steps and 41,937,715,200 examples. Run 50724971167 subsequently failed on the main-branch code at Store.save with HTTP 500. Its run has no artifact, and the state branch still points to run 239; native-feedback only reported RUNNING_OR_UNKNOWN. Do not infer a persisted trial count or rerun this unreceipted work unchanged.
- The native summary remains 617,426,443 parameters, 39/64 correct, 8/32 pairs both correct, no checkpoint promoted. No measurable native intelligence improvement is established. This is an aggregate result, not a diagnosis of interference or forgetting.

## Capability audit

| Capability | Existing implementation | Genuine gap / evidence boundary |
|---|---|---|
| Autonomous controller | scripts/vincent_controller.py scans immutable public milestone and CI evidence and may update machine-managed issue 8. It labels results PUBLIC_EVIDENCE_ONLY, sets private_submission false, and never calls a private executor. | It does not observe the native model, diagnose native failures, propose a learning experiment, invoke the IntelligenceEngine, or update native memory/routing. The scheduled workflow is a public status scanner, not Vincent's cognitive loop. |
| Reasoning and correction | vincent/engine/engine.py has effort tiers, adaptive consistency, decomposition, tool calls, verification and bounded repair. | Backend is only a protocol in this package; there is no connected native backend or controller invocation. Existing code/tests do not establish native task success or correction gains. |
| Tools and coding | The repository has a tool registry/runtime in vincent/agents and a separate, isolated vincent/autonomous_coding module with adapter and incremental-repair research. | The agents benchmark explicitly uses noisy oracle policies in an in-memory simulated world. The coding campaign has not completed a real Vincent task and independently verified the resulting repository diff. These modules are reusable capabilities, not evidence of general native intelligence. |
| Memory and retention | vincent/engine/memory.py supports retrieval plus JSONL save/load; vincent/memory has guarded records and conflict handling. | Neither is wired into the public controller's research loop with authenticated, provenance-bound native feedback. No matched actual-native retention matrix or demonstrated reduction in interference was recovered. |
| Adaptive routing | vincent/engine/router.py contains a trainable NeuralRouter, online feedback update and ModelSelector bandit; calibration code exists. | These are not connected to the native backend/controller. The routing comparison is a small single-dataset study; it does not establish improved native task success, cost or retention. |
| Native learning | EWC/replay and other algorithms exist in algolab; the continual-learning lab uses an 81K-parameter TinyLM. | Proxy learning does not measure the 617M-parameter native model. Existing 39/64 aggregate evidence does not identify whether the bottleneck is representation transfer, optimization, interference, retention, data or routing. No new native training is authorized here. |

## Target architecture

Keep one Vincent-owned control loop. The controller should be the orchestration and evidence owner, while reusing existing verified modules as bounded capabilities:

1. Observe authoritative native evaluation, checkpoint and task receipts; reconcile run identity before any action.
2. Diagnose failures by task/domain and execution stage. Keep infrastructure, tool, model and evaluation failures distinct.
3. Propose a hypothesis only when a prior receipt establishes architectural necessity. Require a measurable objective, baseline/control, frozen splits and explicit resource and stop limits before execution.
4. Dispatch through existing Vincent reasoning, memory, router, verifier, coding, test and GitHub primitives. Do not create another agent framework or independent research ledger. External inference is optional, disabled by default, and justified only by a measured internal capability gap.
5. Independently verify outcomes and persist a complete immutable receipt, including configuration, data/split identity, resource use, errors, correction history and checkpoint lineage.
6. Update memory or routing from accepted, verified evidence only. Native weight/checkpoint changes still require the existing authenticated authorization and custody gates.

## Experiment admission and priorities

Every future experiment must record: (a) the native capability gap and receipt that proves it, (b) why the selected subsystem can address that gap, (c) one primary measurable objective and acceptance threshold, (d) matched controls and held-out/retention split, (e) exact data/model/checkpoint identity, (f) free CPU/RAM/time/storage budget and whether protected access is authorized, and (g) stop conditions and rollback. Missing any field means HOLD. Proxy-only gains must be labelled mechanics evidence and cannot satisfy the native objective.

Priority is to recover existing native task-level receipts and establish whether they contain enough evidence to separate learning, interference and retention. Do not rerun the 39/64 evaluation merely to recreate an already known aggregate. If existing receipts are insufficient, prepare a no-write diagnostic proposal against the authorized native evaluation path. Do not execute protected inference/training, write checkpoints, or move private weights until the existing authorization, resource-admission and custody requirements are satisfied. Only then design a matched, bounded study of task-level retention, interference and routing with a predeclared stop rule.

## Branch and protection

This correction is committed only to research/native-intelligence-course-correction-20261221, based on native repair commit e3f34a678dc2017abaacdcd891c7037af00b8cea. It does not modify main, production, native weights, checkpoints, neural banks, datasets, Qwen480 research, or the existing coding/native branches. No CI or experiment was started for this documentation-only audit. Existing isolated work remains available for review; this document supersedes any older handoff language that treats proxy throughput or standalone coder expansion as the next core objective.
