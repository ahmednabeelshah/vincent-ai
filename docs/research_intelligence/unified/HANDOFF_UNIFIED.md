# Handoff: unified adaptive intelligence loop (2026-12-19, phase 2)

Branch `research/vincent-unified-intelligence-20261219`, based on `main` 09b4dd1. Isolated research integration.
The root `HANDOFF.md` and `AGENTS.md` on `main` are unchanged; this file and `AGENTS_ADDENDUM.md` carry the
branch-scoped additions (reason in the addendum header). Phase 2 details: `PHASE2_INTEGRATION.md`. Submission steps: `EXECUTION_HANDOFF.md`.
Owner admission and the Claude, Codex and Gemini diagnostic plan: `ADMISSION_AND_COORDINATION.md`.

## State

* Phase 1: `vincent/unified/` (provenance store, strict verification, correction, self-modification guard, promotion gate,
  curation, queue bridge, loop, self-play, stage-2 experiment, aggregation), adaptive repair, tests, offline workflow, receipts.
* Phase 2, this branch: the torch modules `vincent/learning_core/{arch,autocycle,diagnose,encoding,launch,phases,train,run_arm,report}.py`
  (byte-identical to `a379b2e`), the incumbent config, experiment specs e1 to e8 and the 16 line decision ledger under
  `docs/research_intelligence/learning_core/`, `scripts/native_source.lock.json` plus `scripts/fetch_native_source.py` (pins the native model
  source by commit and git hashes), `scripts/native_cpu_requirements.lock`, `vincent/unified/stage2_smoke.py`, a `reproduce` CI job, and
  the queue integration (registry, pinned by hash, fail closed, five handoff-only entries, none claimable).
* Phase 2, native branch `research/vincent-unified-native-20261219` at 11b63713: two pinned private notebooks (zero-step baseline, lm_head-only
  matched acquisition), the engine-free logic, the fail-closed child, a generator that checks the notebooks, offline tests and a contract workflow.
* Reproduce from a clean checkout: see `PHASE2_INTEGRATION.md` section 3. CI results: read only from github-actions[bot] comments on issue 19.
  The first reproduce job failed (missing torch dependencies, run 50480875254) and is kept in the record on purpose; the fix at 820adaab passed contracts and
  reproduce (run 50481253535), including the real codeload download. The queue integration, registry, receipts and workflow change passed contracts and
  reproduce at ef0ebc91 (run 50482050101). Later commits 37f62f05 and 38eef726 change documentation only and trigger no workflow.
* Owner admission (2026-12-19): ChatGPT may verify, review and submit the two native notebooks through Vincent General MCP V2 under the existing
  free-CPU admission and single job concurrency. Curriculum run preserved. Documentation of the admission and run order was added after ef0ebc91.
* Second authorization (2026-12-19): the registry gained `codex_native_dispatch_diagnostic` and `gemini_recursive_adaptive_parity_diagnostic` and its pin moved to
  `02454969e3907903f41da91630f01efab28c4db5fac280ba1c4b56f71c510aa8`. CI run 50494142177 passed contracts and reproduce at 7640b779. The intermediate commit 47787447 failed
  contracts (run 50494018661) because the pin landed one commit before the registry; kept in the record. Codex's missing caller now exists on
  `research/vincent-unified-native-codex-20261219` at 2b5aa37d (CI run 50493682479, contracts success, stand-in only). The 73,586,059 versus 617,426,443 discrepancy is resolved
  (restore versus promotion). Muse is not registered. Details: `ADMISSION_AND_COORDINATION.md` sections 9 to 12. No Databricks submission was made.
* Not done: any run on the 617M parent, merge to `main`, activation of the queue on `main`, production release.

## Evidence (stand-in only, no actual-model run id)

* Process-strict verification matters: final-answer EM overstates by about 2 points.
* `frontier` weighting looked like +2.8 on two seeds and reversed to +1.46 mean on four (below the 2 point bar); `fail_cell_fresh` -0.3 and +4.7 on
  two seeds; backtracking over restart +11, +2, -10, +4 (mean +1.75, inconsistent). All three stay rejected. Continued training alone gives +7 to +11.
  The only path to reopening them is the pre-registered `stage2_replication_seeds_4_7` entry.
* Details: `UNIFIED_RESULTS.md`, `stage2_results.json`, `receipts.jsonl`.

## For the next agent

1. Do not merge this branch. Copy the modules onto a fresh branch from the then-current `main`, after independent integration review.
2. Do not change `scripts/vincent_experiment_queue.py` again without a new owner authorization. The only authorized change so far is the registry pin, on this branch. It is protected and the self-modification loop must not edit it.
3. Actual-model work: ChatGPT follows `EXECUTION_HANDOFF.md` and `ADMISSION_AND_COORDINATION.md` through the broker after a live precheck. Claude does not submit.
   Codex and Gemini notebooks are registered but still need their own owner admission and standing approvals. Review the Gemini points in section 9 first.
   Record `actual_model` receipts only with a real numeric run id. Preserve the single native lease and the running curriculum job.
4. Do not repeat the rejected hypotheses in `receipts.jsonl` without a new matched control.
5. Coordinate through the interfaces in `PHASE2_INTEGRATION.md` section 7; do not edit the Codex or Gemini branches.
6. No em dashes in repository text written by this line of work.
