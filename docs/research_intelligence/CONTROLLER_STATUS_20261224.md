# Controller status, 2026-12-24

## Live (real runs)
- Batch 2 submitted: Databricks run `422269984476165` (job 802778021441688, task run 1049938041238414), commit
  `05cbfd577de40e71091f135a6d874e49fbfd95e6`, reviewed research CI `51538601846`. CPU only. Result not yet known.
- Scheduled task "Vincent controller step" (01:17 and 13:17 UTC) now runs `scripts/controller_next.py` and the "One step" section of
  RESEARCH_CONTROLLER.md. The record of submissions is `research/controller/SUBMISSIONS.json`.
- CI: controller `51574380302`, main consumer tests `51574486834`, main watcher probe `51574486823` (all success).

## Tested only by simulation
Submit lease, quota cooldown, bounded retries, resume after an outage (`tests/test_controller_ingest.py`); interrupted segment
recovery (`tests/test_research_controller.py`); watcher cross job discovery (main `research/controller/test_watch.py`).
No unattended collect and successor submission has happened yet.

## Open
- GitHub watcher: its read-only service principal has CAN_VIEW only on job 791539388474967. Each batch is a new job, so it cannot see
  batch 2 until a workspace admin grants it view on the gateway's jobs. The scheduled task does not depend on the watcher.
- Submission needs a Claude or ChatGPT session with the Databricks connector. If its sign-in expires, only the owner can renew it.
- Checkpoint sync protocol (issue 86) stays disabled; this controller writes only its own `controller_v1` ledger and chain states.
