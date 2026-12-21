# Repair campaign handoff (2026-12-21)

Read this first if you continue the Vincent repair and closure campaign. Root HANDOFF.md and AGENTS.md were NOT edited by this campaign (their full-file replacement would have meant retyping 70 KB with em dash edits through a tool that replaces whole files); the facts below are the update for them.

## Where things are
- Repair branch: research/system-repair-closure-20261221 (from research/native-intelligence-loop-20261221 at e6d1c032). Code tip ab4ff099c16c (router fix); later commits are docs only.
- Powered diagnostic branch: research/native-powered-diagnostic-20261221 (from research/native-readonly-coding-diagnostic-20261221 at 072c863d). Commit cbd781c3f35d2fdbd0e11200f716587af30e0fa7 carries the notebook and the four module files, byte-identical to the CI-tested copies on the repair branch.
- Registers: docs/research_intelligence/ISSUE_REGISTER_20261221.md (all findings and evidence), NATIVE_DIAGNOSTIC_V2.md (design), OWNER_APPROVAL_PACKAGE_20261221.md (decisions only the owner can make).

## CI receipts (issue 19, github-actions comments)
- 50740543668: first full run, stopped at a uvicorn import error (VR-001).
- 50744543521: first complete per-file run, 2 failures (VR-015, VR-016).
- 50747113050: all 40 files pass after the backend fix.
- 50748444829: all pass after the API throttle fix (VR-005).
- 50748721024 and 50750583618: all 41 files pass with the diagnostic v2 tests (16 tests).
- 50756445423 (sha 92fb4f8d) and 50756537027 (sha 59d81ddb): all pass with the VR-004 fix and tests.
- 50756779309 (sha ab4ff099): all pass with the router persistence fix, 8 repair tests.

## Fixed
VR-015 token_type_ids passed to generate(); VR-016 stream hang when generation fails; VR-005 API throttle bounded and keyed correctly behind Vercel (research branch only); VR-002 and VR-003 CI coverage; VR-004 notebook 07 CPU proxy; VR-009 and VR-018 router persistence (commit ab4ff099, run 50756779309).

## Native diagnostic v2: DONE (one submission, authorization consumed)
Databricks run 429261297639680 (job 292002672761629), commit cbd781c3, CI run 50752300610, SUCCESS. Forced choice 0.2539, CI95 [0.25, 0.2617], no evidence above chance; the model picks D on 232 of 256 items. parent_unchanged true, optimizer steps 0, remote bytes 0, peak RSS 2.15 GiB, 661 s. Full numbers and interpretation: NATIVE_DIAGNOSTIC_V2_RESULT_20261221.md. No native improvement is claimed. Do not resubmit.

## Not done and why
- No native intelligence improvement is established; the measured native behaviour on this task family is at chance with a strong letter bias.
- Dataset admission (29), checkpoint custody, main merges, CORS, proxy pause, any further Databricks run (each needs fresh exact authorization): owner decisions.
- VR-006, VR-008, VR-010, VR-011 remain open.

## Next permitted steps
1. Design (CPU, no compute without authorization) a matched learning control on the CPU TinyLM or a CPU copy of the stack: same v2 tasks, digit-atomic and trace formatted targets, letter-balanced options, scored with the v2 scorer.
2. Only after that, ask the owner for a fresh authorization to re-run the native diagnostic.
3. Keep fixing open register items with a regression test and a CI run id each.
