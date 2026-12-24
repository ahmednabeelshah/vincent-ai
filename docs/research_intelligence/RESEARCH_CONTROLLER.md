# Research controller (deterministic batches)

One reviewed job runs the registered units on the free CPU slot, judges them and decides what comes next. No model is involved while it runs.

- Code: `vincent/learning_control/controller.py`; notebook `notebooks/research/cpu_research_controller_v1.py` (made by
  `experiments/controller/make_controller_notebook.py BATCH`); tests `tests/test_research_controller.py`.
- Order: noise floor null; the folded seed 1 candidate only if the null says "explained" (the consequence registered in
  FOLDED_NOISE_FLOOR_PREREG_20261223.md); then the cumulative chain in `chain_plan` order with its stop rules.
- Budget 10 hours and 5 units per batch; a unit is not started if it cannot finish. One retry, only for failures before training.
- Failure classes: SETUP (retried), RESOURCE and REVIEW (block that track), INTEGRITY (halts every later batch).
- Checkpoints and parent: unchanged rules (parent read only, chain states in the candidate volume). The ledger is in the volume at
  `<candidates>/<campaign>/controller_v1/ledger.jsonl`, so a job that dies loses no finished unit and resumes its interrupted segment.
- Nothing is promoted.

## Submission (the authorized Claude routine "Vincent controller step", or any agent with the Databricks connector)

Never ask the owner for ids or approval. No GPU, no paid compute, one Databricks job at a time.

1. `vincent_general_registered_runs`: if a job is running, stop.
2. If the latest batch finished and `research/controller/results/<batch>_<run_id>.json` is missing, push the
   `vincent_general_run_status(run_id)` report JSON there unchanged. GitHub Actions writes `REPORT.md` and `STATE.json`.
3. Continue only when `STATE.json` has `attention` 0 and `work_remaining` 1.
4. `research/controller/CI_RECEIPT.json` names the batch notebook commit, its "Vincent reviewed research" run (`ci_run`) and sha256.
   If that commit has not been submitted, submit it. Otherwise raise BATCH with the generator, push the notebook with its
   `Vincent-Review:` line, and wait for the new receipt.
5. `vincent_general_review_file(commit, path, [])` gives `digest`; `vincent_general_cpu_prepare(commit, path, ci_run, digest)` must say
   READY; then `vincent_general_execute_job("research-cpu-v1", timeout_seconds 0, request_id = first 32 hex of digest,
   {action: submit, commit, path, ci_run, digest})`. The gateway rejects a second submission of the same source.

`attention` 1 only for an integrity halt, or a blocked track with nothing left to run. A failed, void or inconclusive experiment
is recorded and the programme continues. `work_remaining` 0 means the registry is finished: new science needs a new
pre-registration and a controller change.

## Findings 2026-12-24

- Batch 1 (run 715219516282053): job succeeded; noise null "explained"; folding hypothesis rejected. The branch report was empty
  because the parser expected `quality_gate.result` and the pushed run report had `quality_gate.metrics`
  (`scripts/controller_ingest.py` reads both and rejects unknown shapes).
- Batch 2 commit 05cbfd57 did have CI (run 51538601846, success). It was not submitted because the run id was not found.
- Open: the main-branch watcher cannot see later batches. The gateway creates a new job per source and the watcher principal has
  CAN_VIEW on job 791539388474967 only. Results of later batches arrive through the routine (step 2) until that permission is widened.
- Open: main copy of the controller still raises `attention` on a rejected hypothesis, its batch 1 Claude event is `unknown`
  (reconcile with `consumer_bridge reconcile` once evidence exists), and its scheduled watcher runs fail (cause not visible without logs).
