# Repair campaign handoff (2026-12-21)

Read this first if you continue the Vincent repair and closure campaign. Root HANDOFF.md and AGENTS.md were NOT edited by this campaign (their full-file replacement would have meant retyping 70 KB with em dash edits through a tool that replaces whole files); the facts below are the update for them.

## Where things are
- Repair branch: research/system-repair-closure-20261221 (from research/native-intelligence-loop-20261221 at e6d1c032). Code tip c6a88694677f; later commits are docs only.
- Powered diagnostic branch: research/native-powered-diagnostic-20261221 (from research/native-readonly-coding-diagnostic-20261221 at 072c863d). Commit cbd781c3f35d2fdbd0e11200f716587af30e0fa7 carries the notebook and the four module files, byte-identical to the CI-tested copies on the repair branch.
- Registers: docs/research_intelligence/ISSUE_REGISTER_20261221.md (all findings and evidence), NATIVE_DIAGNOSTIC_V2.md (design), OWNER_APPROVAL_PACKAGE_20261221.md (decisions only the owner can make).

## CI receipts (issue 19, github-actions comments)
- 50740543668: first full run, stopped at a uvicorn import error (VR-001).
- 50744543521: first complete per-file run, 2 failures (VR-015, VR-016).
- 50747113050: all 40 files pass after the backend fix.
- 50748444829: all pass after the API throttle fix (VR-005).
- 50748721024 and 50750583618: all 41 files pass with the diagnostic v2 tests (16 tests).

## Fixed
VR-015 token_type_ids passed to generate(); VR-016 stream hang when generation fails; VR-005 API throttle bounded and keyed correctly behind Vercel (research branch only); VR-002 and VR-003 CI coverage.

## Not done and why
- Native diagnostic v2 has NOT run. Needs (a) the run id of the Vincent reviewed research workflow for commit cbd781c3 (this session could not read the Actions API), (b) cpu_prepare READY with that run id and review digest 30db0168b8208ad477e507e6f5ec27b0ec7a18314a278acb18c1f0b8d45655a9, (c) a separate explicit owner authorization before vincent_general_execute_job. Never resubmit the consumed authorization for run 482740778556961.
- No native intelligence improvement is established. The v1 numbers (1/3, 0/3, 0/3) are measurement artifacts, not findings.
- Dataset admission (29), checkpoint custody, main merges, CORS, proxy pause: owner decisions.
- VR-004, VR-008 to VR-011 remain open.

## Next permitted steps
1. Supply the reviewed-research CI run id, call vincent_general_cpu_prepare, and put the READY result in the approval package.
2. After an explicit owner authorization, submit once and record the receipt under the register.
3. If forced choice shows evidence above chance, design the matched learning control; if at chance, target tokenization and objective, not self-correction.
