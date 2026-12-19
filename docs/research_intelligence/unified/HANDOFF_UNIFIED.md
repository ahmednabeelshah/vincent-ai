# Handoff: unified adaptive intelligence loop (2026-12-19)

Branch `research/vincent-unified-intelligence-20261219`, based on `main` 09b4dd1. Isolated research integration.
The root `HANDOFF.md` and `AGENTS.md` on `main` are unchanged; this file and `AGENTS_ADDENDUM.md` carry the
branch-scoped additions (reason in the addendum header).

## State

* Added: `vincent/unified/` (provenance store, strict verification, correction, self-modification guard, promotion gate,
  curation, queue bridge, loop, self-play and stage-2 experiment, aggregation), `vincent/learning_core/{__init__,tasks,cycle}.py`
  (the stdlib parts) and `vincent/agents/adaptive_repair.py` (copied unchanged from branches `a379b2e` and `1ad97d6`, except
  `learning_core/tasks.py` which gained `task_from_operands`), tests (`test_unified`, `test_aggregate_stage2`,
  `test_adaptive_repair`, `test_learning_core`), one offline workflow, docs and receipts.
* Torch parts: `selfplay.py` and `stage2.py` import `vincent.learning_core.{arch,encoding,train,run_arm}` and the native
  tokenizer and architecture source. Those modules are deliberately not on this branch (they sit on `a379b2e` and
  `ee2067b`, and the native tree cannot be merged here). To reproduce section 3 of `UNIFIED_RESULTS.md`, check out
  `a379b2e`, copy `vincent/unified/` onto it, and run `python -m vincent.unified.stage2` with torch installed.
* Verified: every pushed file was fetched anonymously and compared byte for byte. 43 unit tests (unified, adaptive
  repair, aggregation) pass on a clean extract of the pushed tree; learning-core tests give 14 pass and 2 skip (the two native-model
  tests skip without the lab-line source).
* Not verified: the GitHub workflow result (not readable from the authoring session). Do not cite a run id for this branch until one is read.
* Not done: actual 617M validation, merge to `main`, scheduler wiring, production release. Exact blockers are in
  `UNIFIED_ARCHITECTURE.md` section 5.

## Evidence (stand-in only, no run id)

* Process-strict verification matters: final-answer EM overstates by about 2 points.
* `frontier` weighting looked like +2.8 points on two seeds and reversed to +1.5 mean (one seed negative) on four; rejected.
  `fail_cell_fresh` rejected. Backtrack is not reliably better than restart. Continued training alone gives +7 to +11 points.
* Details: `UNIFIED_RESULTS.md`, `stage2_results.json`, `receipts.jsonl`.

## For the next agent

1. Do not merge this branch. Copy `vincent/unified/` and its tests onto a fresh branch from the then-current `main`.
2. Do not wire anything into `scripts/vincent_*` without owner approval; use `queue_bridge.propose_next` as a pure function.
3. Actual-model work: run `vincent/unified/loop.run_iteration` behind the authorized private broker with injected
   `train_fn` and `eval_fn`; record `actual_model` receipts only with a real numeric run id. Preserve the single native lease.
4. Do not repeat the rejected hypotheses in `receipts.jsonl` without a new matched control.
5. No em dashes in repository text written by this line of work.
