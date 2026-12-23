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

## What still needs a person or an agent (Databricks accepts work only through the authenticated connector)

Per batch, four calls, no reasoning needed; any authorized agent (for example the ChatGPT coordinator) or the owner can do them:

1. `vincent_general_review_file(commit, "notebooks/research/cpu_research_controller_v1.py", [])` gives `digest`.
2. `vincent_general_cpu_prepare(commit, path, ci_run, digest)` must say READY. `ci_run` is the successful "Vincent reviewed research" run of the commit.
3. `vincent_general_execute_job("research-cpu-v1", timeout_seconds 0, request_id = first 32 hex of digest, {action: submit, ...})`.
4. When the job ends, `vincent_general_run_status(run_id)`: push its final report JSON, unchanged, to
   `research/controller/results/<batch>_<run_id>.json`. GitHub Actions then writes `REPORT.md` and `STATE.json`.

`STATE.json`: `attention` 0 and `work_remaining` 1 means start the next batch (raise BATCH, commit with the Vincent-Review line the
generator prints, steps 1 to 4). `attention` 1 means a person or a model must look. A new registry entry (new science) needs a new
pre-registration and a change to the controller.
