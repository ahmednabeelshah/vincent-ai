# Databricks completion watcher (2026-12-23)

## Scope

A lightweight GitHub Actions watcher polls one pinned Databricks Jobs run every 15 minutes. It is read-only against Databricks: GET `/api/2.1/jobs/runs/get` while running, then GET `/api/2.1/jobs/runs/get-output` for the pinned task only after successful terminal completion. It never submits, cancels, edits or restarts a Databricks job.

Pinned active run: batch 1, run 715219516282053, job 791539388474967, task 886977148969384, source commit 8c28288c764f7e7876bd663c1b03bebe057f3e01. The current connector read observed RUNNING, CPU-only, A10=false and no quota denial.

## Completion path

1. `scripts/databricks_completion_watcher.py` loads `research/controller/ACTIVE_RUN.json`.
2. It verifies run, job and task identities against the Jobs API response. While nonterminal, it returns RUNNING and does not fetch notebook output or write a result.
3. A terminal non-success state is recorded as FAILED; no result JSON is published.
4. On TERMINATED/SUCCESS, it fetches the task output, parses and validates the controller envelope, CPU/safety flags, required numeric quality-gate fields and invariants.
5. It atomically writes the validated notebook JSON unchanged to `research/controller/results/1_715219516282053.json`. Existing result files and terminal watcher state are deduplication guards.
6. The result-path push activates the existing `vincent-research-controller.yml` workflow, which ingests the result and invokes the existing durable Claude trigger. The watcher itself contains no Claude API call. While the run is RUNNING, it creates no result-path commit, so no Claude event can fire.

## Credentials and scheduling limitations

The workflow expects GitHub Actions secrets `DATABRICKS_HOST` and `DATABRICKS_READONLY_TOKEN`. The token must belong to a principal with view/read access to the specified job/run and task output only, without job management, run submission, cancellation or checkpoint write privileges. The workflow fails closed with BLOCKED_CREDENTIALS if either secret is absent. Secret presence and effective Databricks permissions cannot be inspected from this repository connection; no credential is assumed.

The workflow contains a 15-minute cron and workflow_dispatch. GitHub scheduled workflows execute only from the repository's default branch. This implementation branch is `research/cpu-bridge-folding-20261223`; therefore its cron is not active until the workflow is present on the default branch. Do not merge or promote this branch without owner authorization. A workflow_dispatch on this branch can exercise the workflow after the read-only secrets are configured.

## Tests and safeguards

`tests/test_databricks_completion_watcher.py` mocks running, successful terminal, failed terminal, identity mismatch, malformed output and missing credentials. CI receipt: GitHub Actions run 51363963408 on commit 9bcfb3a1e9340c91c4e25f880e606529f547ba5a passed 6 mocked watcher tests and 20 existing controller/trigger tests, including the final pinned-batch validation. The Claude trigger step skipped this tests-only change. The tests do not call Databricks. No paid compute, GPU, Claude request, checkpoint access/write, frontier-system change or 12-hour backup schedule change is part of this watcher.
