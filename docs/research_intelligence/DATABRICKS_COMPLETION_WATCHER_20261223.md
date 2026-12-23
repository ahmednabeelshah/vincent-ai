# Databricks completion watcher: main-branch staging

## Current pinned run

- Batch 1, parent run 715219516282053, job 791539388474967, task 886977148969384.
- Source commit: 8c28288c764f7e7876bd663c1b03bebe057f3e01.
- Latest authorized Vincent MCP read: parent and task are RUNNING; CPU-only, A10 disabled, no provider quota denial.

## Authentication design

The existing Vincent MCP Databricks OAuth connection is verified for registered run-status reads, but its bearer token is not exposed to GitHub Actions and must not be copied or exported. This workflow uses Databricks OAuth token federation for GitHub Actions (OIDC), avoiding a long-lived PAT or client secret.

Required GitHub repository variables (not secrets):
- `DATABRICKS_HOST`: HTTPS origin of the secondary Databricks workspace.
- `DATABRICKS_CLIENT_ID`: application ID of the Databricks service principal.

Required Databricks setup:
1. Reuse an existing service principal if its application ID and administrator control are known; otherwise create a dedicated watcher-only service principal and add it to the secondary workspace.
2. Grant that principal `CAN_VIEW` on job 791539388474967 only. Do not grant CAN_MANAGE_RUN, CAN_EDIT, CAN_MANAGE, workspace admin, cluster permissions, or checkpoint access. Databricks documents CAN_VIEW as allowing viewing job results while not allowing run/cancel or edit actions.
3. Create a GitHub OIDC federation policy for issuer `https://token.actions.githubusercontent.com`, audience equal to the Databricks account ID, and the exact main-branch subject for this repository. Repository ID is 1485417682 and owner ID is 264768073; because this repository was created after July 15, 2026, confirm the immutable subject format in the GitHub OIDC claims before creating the policy:
   `repo:ahmednabeelshah@264768073/vincent-ai@1485417682:ref:refs/heads/main`.
4. No Databricks PAT, OAuth client secret, or GitHub secret is needed. The workflow requests an ephemeral GitHub OIDC token only in the poll job.

The workflow is fail-closed behind repository variable `VINCENT_DATABRICKS_WATCHER_ENABLED`. Leave it unset or false until owner approval. A manual `workflow_dispatch` with `probe_only=true` performs one read-only status poll and, if terminal-success, validates task output without writing watcher state or publishing results. It does not enable recurring polling. The recurring schedule remains dormant while the variable is false.

## Poll and publication

The script and mocked tests live under `research/controller/` rather than the broad `scripts/**` and `tests/**` paths. This deliberately avoids triggering the existing main-branch self-correction workflow (which can launch its local 27B CPU backend when selected checks fail). The watcher script uses only Databricks SDK `jobs.get_run` and `jobs.get_run_output` (both GET operations). It verifies parent/job/task identity and optional source commit. It never submits, repairs, cancels, edits, or starts compute. It does not read or write Databricks checkpoints.

While RUNNING, it records watcher state only and never reads task output. On TERMINATED/SUCCESS, it reads the pinned task output, validates the CPU-only and non-promotion safety envelope, exact batch number, required quality-gate fields and numeric invariants, then atomically writes the result to `research/controller/results/1_715219516282053.json`. Failed terminal states never publish. Existing results are validated before deduplication.

## Main-branch integration blocker

At the time this PR was prepared, `main` does not contain:
- `.github/workflows/vincent-research-controller.yml`
- `scripts/claude_routine_trigger.py`
- `research/controller/STATE.json` or `research/controller/CLAUDE_TRIGGER_STATE.json`
- `vincent/learning_control/controller.py` or its research notebook/source dependencies.

Those files exist on `research/cpu-bridge-folding-20261223`, not on `main`. Therefore a result pushed by this watcher to main would not invoke the existing report/Claude controller. GitHub also suppresses downstream workflow runs caused by pushes made with the default `GITHUB_TOKEN`; a future integration must explicitly dispatch the consumer workflow or use an appropriately scoped GitHub App token, and retain the durable one-event trigger ledger. This PR intentionally does not invent or port that separate controller stack.

Consequently this PR is a guarded staging proposal, not an end-to-end activation. Do not set the enable variable until the main-branch result consumer and exactly-once dispatch path are integrated and verified.

## Schedule compatibility

The existing frontier autonomy is a separate GitHub Actions workflow and state system. Its 15-minute cycle is externally dispatched to `vincent-unified-experiment-queue.yml`; observed main-branch dispatches on Dec 23 include 14:15, 14:30, 14:45 and 15:00 UTC. That workflow has concurrency group `vincent-unified-continuous-${github.ref}`; this watcher uses `vincent-databricks-completion-watcher`, writes only `research/controller/**`, and does not alter frontier files or state. The workflows may start in the same 15-minute window but do not share a concurrency group or mutable data path.

The repository workflow inventory did not expose a separate 12-hour backup workflow. This PR changes no existing schedule. Its recurring watcher remains gated off until explicit approval.

## Verification

Mocked tests cover RUNNING, successful terminal publication, deduplication, failed terminal state, job/task identity mismatch, source-commit mismatch, malformed output, batch mismatch, missing configuration and validation of an existing result. These tests do not call Databricks. Live status is verified through the existing MCP; task-output authorization remains unverified until the WIF principal is configured and a read-only API check succeeds.
