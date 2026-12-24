# Research controller (deterministic batches)

One reviewed job runs the registered units on the free CPU slot, judges them and decides what comes next. No model is involved while it runs.

- Code: `vincent/learning_control/controller.py`; notebook `notebooks/research/cpu_research_controller_v1.py` (made by
  `experiments/controller/make_controller_notebook.py BATCH`); tests `tests/test_research_controller.py`.
- Order: noise floor null; the folded seed 1 candidate only if the null says "explained"; then the cumulative chain in `chain_plan`
  order with its stop rules.
- Budget 10 hours and 5 units per batch. One retry, only for failures before training.
- Failure classes: SETUP (retried), RESOURCE and REVIEW (block that track), INTEGRITY (halts every later batch).
- Checkpoints: parent read only; chain states and the ledger are in the candidate volume, so a job that dies loses no finished unit
  and resumes its interrupted segment. Nothing is promoted.

## One step (routine "Vincent controller step", or any agent with the Databricks connector)

Never ask the owner for ids or approval. No GPU, no paid compute, one Databricks job at a time.
Clone this public branch, run `python3 -m scripts.controller_next research/controller next`, do the one action, push what changed, and
repeat until the action is wait, cooldown, halt, needs_research or needs_reasoning.

- `check_run`: `vincent_general_run_status(run_id)`, then `next --life <life> --result <result> --status <report status>` (add `--quota`
  if `quota_signal` or `provider_quota_denied`). A run that succeeded with a `_HOLD` report did no research and counts as failed.
  Only a report entry marked `RETRIEVED` can be collected; otherwise stop, the next run reads it again.
- `collect`: push the run_status JSON (or its report) unchanged to `research/controller/results/<batch>_<run_id>.json`, then
  `settle collected` in the same push. GitHub Actions writes `REPORT.md` and `STATE.json`.
- `settle_failed` / `settle_quota`: `settle failed|quota`.
- `wait_ingest`: wait 2 minutes, `git pull`, run `next` again; after 10 minutes stop, the next run continues.
- `generate`: `python3 experiments/controller/make_controller_notebook.py <batch>`; push the notebook byte for byte with the printed
  `Vincent-Review:` line. Actions writes `CI_RECEIPT.json`: `git pull` until it names your commit (up to 15 minutes, then stop)
  before running `next` again, so the notebook is not pushed twice.
- `needs_reasoning`: the reviewed CI of the pushed notebook failed. If the file differs from a fresh `generate`, push the correct
  bytes once; otherwise stop.
- `submit`: `vincent_general_review_file(commit, path, [])`; `vincent_general_cpu_prepare(commit, path, ci_run, digest)`. Any `HOLD`
  or `DENIED` here means stop and change nothing (`HOLD_HISTORY`: that source already ran, so reconcile). On READY: `reserve <batch>
  <commit>` and push `SUBMISSIONS.json`; `vincent_general_execute_job("research-cpu-v1", timeout_seconds 0, request_id = first 32 hex
  of digest, {action: submit, commit, path, ci_run, digest})`; `submitted <run_id> --job-id <job_id>` (both from the
  submit answer) and push; the completion watcher binds the batch from this entry. If the submit answers `HOLD_READINESS`,
  `HOLD_LEASE`, `HOLD_ACTIVE_RUN` or `HOLD_RESERVATION` with no run id, another workload has the slot: `release` and push. Any other
  answer may have created a run: keep the reservation and let `reconcile` settle it.
- `reconcile`: compare `vincent_general_registered_runs` with `SUBMISSIONS.json`; record the run id or `settle failed`.

Limits: a submit lease lasts 1 hour, a quota failure waits 6 hours, 3 failures in a row halt. A failed, void or inconclusive
experiment is recorded and the programme continues. Deleting a session loses nothing: every step is in the pushed files.
Submission needs a Claude or ChatGPT session with the connector; while none is available nothing new is submitted, and the next
available one resumes from these files.
