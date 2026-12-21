# Native adaptive adapter activation packet — 2026-12-21 IST

**Status: DRAFT / NOT ADMITTED / NO EXECUTION AUTHORITY.** This is a documentation-only coordination branch, based on repaired controller head `0566293b385e7e26808186929463714bf8066dd8`. It neither alters the controller nor replaces any existing approval, registry, evaluator or custody contract. Nabeel is the single human owner. Service principals are scoped executors, not independent human approvers.

## Verified starting point

- Controller contracts CI [50817711446](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50817711446), job 156831929252: success. Reviewed authorization CI [50817711442](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50817711442), job 156831928966: success. These validate contracts, not actual adaptive native learning.
- Retrieved registered Databricks run 1073412075936530: 128 optimizer steps; development 0/96→62/96, challenge 0/128→81/128, both examples correct for 17/64 challenge pairs, retention CE 5.7708225→4.5543028. Candidate eligibility false, acceptance unopened, original parent unchanged. Exact experimental optimizer/RNG recovery does not establish custody for a persistent autonomous campaign.
- 617,426,443 semantic coefficients, 27 neural banks, 56 expansion blocks, 29 retained datasets preserved per existing native inventory. 0/29 admitted. No new native evaluation or training performed.
- Vincent MCP capabilities expose research-cpu-v1, but approved plans list is empty. The connection reported no visible active jobs, not a workspace-wide assertion. The generic/GPU standing policy or protected GPU preflight must not be mistaken for a CPU prerequisite. No GPU route is requested.
- Existing 4 KiB cross-job readback is only small-object persistence evidence; protected workspace administrator access is unavailable in the current browser session. Capacity, policy-enforced exclusive writer fencing and independent signed lease verification remain missing.

## A narrow first data-admission candidate (not a new neural bank or replacement dataset)

Retain all 29 registered external datasets. Do not admit any by top-level licence alone. See existing DATASET_RIGHTS_PROVENANCE_TRIAGE_20261220.md for external rights-review work. Instead, assess an internally generated, deterministic synthetic cohort using existing repository generators as candidate sources:

| Source | Immutable reference | Git blob |
|---|---|---|
| vincent/learning_control/traces.py | 7326986816790bed9a5e89da0550a3b45e728feb | c0e959515e27aae9794f44c1e9edf523248b814a |
| experiments/native_diagnostic_v2/tasks.py | 7326986816790bed9a5e89da0550a3b45e728feb | 16f6eb284a9fab0f82f191e429614d70d2938193 |

This is a candidate source audit, not a selected training corpus. The generator sources construct controlled Python tasks and reference answers, without a new external model or dataset. Ownership/permission for the selected source and generated output must be documented by the owner; a repository path does not by itself establish rights. No generated artifact or dataset has been created or admitted by this packet.

Before using either source:
1. Freeze exact generator revision, parameters, deterministic seed namespace, tokenizer identity, task schema, manifest, per-split artifact hashes and counts. Use only owner-approved source files and input values. Do not execute third-party prompts or source programs.
2. Catalog existing disclosed training, development and challenge cohorts from the prior native curriculum, coding diagnostic and Claude letter/trace work. Preserve original results. Compare normalized program structure, template/family, concrete values and expected result; document overlap. New random seeds alone are not evidence of independence.
3. Partition by grouped structural/task identity; no train/validation structural family crossover within any claim that requires held-out families. If sharing template families, explicitly restrict the claim to within-family generalization, with separate novel-family evaluation. Do not use old public challenge items as fresh blind final evaluation.
4. Independent evaluator freezes a new, private challenge manifest before training and keeps its answers inaccessible to trainer. Check paired rotations, exact generated answers, correctness on complete pairs, per-family results, retention and security. No external human/private inputs in this synthetic cohort. Record actual checks and sign the admission using the existing protected admission contract. If disjointness cannot be resolved, stop.
5. Owner authorizes the specified purpose, immutable artifacts and scope. The external 29 remain unchanged. Register this separate cohort only through the actual admission mechanism after all checks; if the system cannot represent it safely, stop and review schema rather than bypass.

## Separate the research questions

Claude's 78-experiment work and exact choice_aux native pilot request test objective correction, not learned adaptive weighting. Its notebook is pinned at 7326986816790bed9a5e89da0550a3b45e728feb; do not submit it again or modify it here. Coordinate execution order through existing journal and lease; no overlapping native jobs.

After its results and owner decision, propose the smallest calibrated native adapter experiment: immutable original-parent baseline, matched static adapter, and repaired adaptive adapter. Use the same initial parent/tokenizer, data/order, objective, optimizer settings, CPU/session limit and step count for trained arms; differ only in the adaptive weighting under test. Freeze pretrained banks and original checkpoint where existing worker policy permits, and update only the explicitly approved adapter scope. Do not silently mix choice_aux or head changes into this comparison. If choosing a different common objective, pin and disclose it in both arms. Measure native gradient contribution, overlay-on/off ablation, complete challenge pairs, generated answers, retention, RAM, CPU time, checkpoint bytes and exact rollback.

Use the existing worker and signed independent comparison contract: one-sided exact paired sign-test p<=0.05 against both parent and static control, subject to the preregistered retention/security and task-type criteria; repeated items/rotations/seeds are not independent tasks. Pilot evidence does not authorize automatic promotion. If calibrated budget is inadequate for a decision-grade experiment, report the pilot as exploratory rather than weaken the gate. No fixed budget, steps or prospective effect size are approved in this document.

## Provider and authorization prerequisites (fail closed)

| Missing admission input | Who supplies/verifies | Required evidence |
|---|---|---|
| Exact native parent and tokenizer | existing read-only custody and reviewed worker | manifest/digest identity, restore/readback receipt; do not store weights in GitHub |
| Data rights, manifest, leakage checks | owner and existing independent evaluation workflow | protected signed record scoped to synthetic cohort or an individually approved external dataset |
| Private storage capacity | provider administrator | exact allowed private volume, available quota/capacity, permitted checkpoint size and scratch/journal/retention budget; no paid upgrade |
| Exclusive custody | provider administrator and existing custody contract | provider-enforced single writer, fenced lease identity/token, transaction/isolation semantics, expiry/recovery and private ACLs; existing small-object test alone insufficient |
| Trust anchors and scoped identities | owner/provider administration via protected mechanism | trusted root, validated signed registry, explicit roles for owner, writer and independent evaluator process; no generated substitute root or key material in GitHub/chat |
| Exact reviewed CPU plan | research coordinator + owner + protected executor | immutable source and CI digest, approved cohort, calibrated wall/RAM/steps, verified custody, executable scope, no paid/GPU usage, fresh scope-bound authorization and approved-plan registry entry |

Do not use a service identity as another human approver. Do not silently convert the user's broad request into an execution or persistent checkpoint authorization. Do not rerun the 4 KiB probe, modify provider grants, create storage, allocate resources or submit jobs under this document. Verify existing provider evidence first; if an additional bounded provider probe is essential, request exact authorization.

## Activation sequence

1. Complete the above admission evidence and coordinate with Claude; review exact trial conditions.
2. Prepare reviewed CPU execution (not submit) using the supported connector and exact source/digest/CI once all relevant gates are met. Obtain a fresh owner authorization for the exact scope; submit once only after lease and plan checks.
3. Evaluate trial independently against parent and static adapter. Retain rejects and never amplify weights purely because a task succeeded once.
4. Only if acceptance and retention pass, propose a separately authorized persistent campaign with bounded update magnitude, reversible per-cycle snapshots, watchdog/stop criteria, signed independent promotion gate and rollback. Default remains disabled.

No main merge, deployment, checkpoint mutation, paid resource, GPU, dataset admission, job submission or changes to active provider authorization were performed. This packet is planning evidence, not proof of new native intelligence.

## Independent continuation — existing arithmetic cohort and actual provider evidence

Reused, rather than recreated, the 360-row original arithmetic source on branch research/practical-custody-streaming-20261221. Exact immutable source 7ef0fb3b0e91edf78371efc384014af35add3280. Existing CI 50664654435 job 156334959912 completed SUCCESS. Independently parsed all 360 pinned public rows and checked integer answers, row IDs, split counts and commutative equivalence. All 360 answers correct, 360 distinct exact prompts; however 14 canonical one-digit addition groups span splits (28 rows: 4 train/dev, 4 train/retention, 6 dev/retention groups). Existing tests only check literal prompts and miss swapped operands. Do not use the original dev/retention as blind challenge data. Preserve all 360 rows. The [machine-readable grouped audit and provisional train-only selection](receipts/original-arithmetic-grouped-admission-review-20261221.json) removes all 28 implicated rows from the proposed view, leaving 112 train, 110 dev and 110 retention rows; only 112 train IDs are offered for future scoped admission, the remaining public rows are regression fixtures only. No SHA-256 of the selected artifact, protected evaluator signature, rights attestation, historical overlap clearance or training authorization has been obtained. No new dataset is admitted, no new model work executed. The trace generators from the earlier candidate proposal remain optional; do not duplicate the existing arithmetic work.

Reconciled existing protected custody work, not a new implementation: [capacity evidence code and contract](https://github.com/ahmednabeelshah/vincent-ai/blob/research/native-custody-evidence-gate-20261220/docs/research_intelligence/NATIVE_CUSTODY_EVIDENCE_GATE_20261220.md) already requires a provider-authenticated reservation, full peak-byte envelope, separate writer, negative ACL tests and signed fencing claims. Owner screenshots show current runner read/write volume and registry read permission; they do not confer protected write exclusivity. Direct runner WRITE VOLUME is incompatible with the existing protected writer contract for a final target. Do not revoke it or grant additional MODIFY until an approved isolated path exists. Historical read and write runs 805041278090763 and 127971778297397 both succeeded for 4096 bytes; exact source explicitly leaves free_capacity_verified and provider_fence_verified false. Prior parent size is 872,249,716 bytes, and prior transient curriculum candidate 1,320,338 bytes; these are distinct objects, neither proves free capacity. No need to repeat probes. Databricks Free Edition does not guarantee provider support; published fair-use terms are not an exact byte reservation: https://docs.databricks.com/aws/en/getting-started/free-edition-limitations . If the managed provider cannot supply capacity/fence attestations, persistent activation remains unavailable under the current verified security policy. Do not fill volumes, open billing, enable R2 or move private checkpoint bytes to public GitHub as a workaround.

The earlier [single-owner activation package](https://github.com/ahmednabeelshah/vincent-ai/blob/research/practical-custody-streaming-20261221/docs/security/FINAL_ACTIVATION_APPROVAL_REQUEST_20261220.md) is already prepared and NOT READY. Keep one owner, separated narrowly scoped service execution identities and independent verification; do not treat a service account as a human approver or generate substitute trust roots. The actual provider quota/attestation, signer deployment, exact role and negative ACL evidence, private sealed cohort and scope-bound owner authorization remain externally dependent. Reuse that consolidated package; no duplicate approval requests.
