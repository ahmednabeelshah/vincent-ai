# Controller status, 2026-12-24

## Live (real runs)
- Batch 2 submitted: Databricks run `422269984476165` (job 802778021441688, task run 1049938041238414), commit
  `05cbfd577de40e71091f135a6d874e49fbfd95e6`, reviewed research CI `51538601846`. CPU only. Result not yet known.
- Scheduled task "Vincent controller step" (01:17 and 13:17 UTC) now runs `scripts/controller_next.py` and the "One step" section of
  RESEARCH_CONTROLLER.md. The record of submissions is `research/controller/SUBMISSIONS.json`.
- CI: controller `51574380302`, main consumer tests `51574486834`, main watcher probe `51574486823` (all success).

## Recovery checked during the live batch 2 run (11:34 to 11:43 UTC)
- Fresh session with no memory (session `cse_01SQpfB8tYsGzfPZaotaYpqX`): rebuilt state from the pushed files, read run 422269984476165
  as RUNNING, decided `wait`, submitted and pushed nothing.
- Slot gate: `cpu_prepare` for the batch 3 notebook answered `HOLD_READINESS`, 1 active run.
- Batch 3 staged: commit `525ce9a7c35aecff22395fc5ea21b6ee1f9ce230`, reviewed research CI `51576855342`, receipt written by Actions.
- Cross job checkpoint restore, from batch 1's report: chain units reached steps 500 and 750 with class OK, which requires resuming
  at the step an earlier job saved with unchanged history (`chain_plan.verify`).

## Tested only by simulation
Quota cooldown, bounded retries, lease expiry, notebook hold, slot release (`tests/test_controller_ingest.py`); recovery of a segment
interrupted mid way (`tests/test_research_controller.py`); watcher cross job discovery (main `research/controller/test_watch.py`).
No unattended collect and successor submission has happened yet.

## Open
- GitHub watcher: its read-only service principal has CAN_VIEW only on job 791539388474967. Each batch is a new job, so it cannot see
  batch 2 until the gateway grants it CAN_VIEW when it creates a job (request in issue 86). The scheduled task does not depend on the watcher.
- Submission needs a Claude or ChatGPT session with the Databricks connector. If its sign-in expires, only the owner can renew it.
- Checkpoint sync protocol (issue 86) stays disabled; this controller writes only its own `controller_v1` ledger and chain states.
