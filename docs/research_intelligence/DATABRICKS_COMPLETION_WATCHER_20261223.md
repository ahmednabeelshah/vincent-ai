# Databricks completion watcher: main-branch staging

## Current pinned run

- Batch 1, parent run 715219516282053, job 791539388474967, task 886977148969384.
- Source commit: 8c28288c764f7e7876bd663c1b03bebe057f3e01.
- Latest authorized Vincent MCP read: parent and task are RUNNING; CPU-only, A10 disabled, no provider quota denial.

## Authentication design

The existing Vincent MCP Databricks OAuth connection is verified: the connection probe reports OAuth verified and secondary run-read verified, and run 715219516282053 is readable. Its capability report shows checkpoint scope present but checkpoint permission absent in the token; this watcher does not request or use checkpoint access. The MCP bearer token is not exposed to GitHub Actions and must not be copied or exported. This workflow uses Databricks OAuth token federation for GitHub Actions (OIDC), avoiding a long-lived PAT or client secret.

Required GitHub repository variables (not secrets):
- `DATABRICKS_HOST`: HTTPS origin of the secondary Databricks workspace.
- `DATABRICKS_CLIENT_ID`: application ID of the Databricks service principal.

Required Databricks setup:
1. Reuse an existing service principal if its application ID and administrator control are known; otherwise create a dedicated watcher-only service principal and add it to the secondary workspace.
2. Grant that principal `CAN_VIEW` on job 791539388474967 only. Do not grant CAN_MANAGE_RUN, CAN_EDIT, CAN_MANAGE, workspace admin, cluster permissions, or checkpoint access. Databricks documents CAN_VIEW as allowing viewing job results while not allowing run/cancel or edit actions.
3. In the Databricks account console, create a federation policy on that service principal. Use issuer `https://token.actions.githubusercontent.com`, audience equal to the Databricks account ID, and the exact main-branch subject. This repository was created on 2026-12-06, after GitHub's July 15, 2026 immutable-subject change; owner ID is 264768073 and repository ID is 1485417682. Expected subject:
   `repo:ahmednabeelshah@264768073/vincent-ai@1485417682:ref:refs/heads/main`.
   With the Databricks CLI already authenticated as an account admin, the policy command is:
   `databricks account service-principal-federation-policy create <SERVICE_PRINCIPAL_NUMERIC_ID> --json '{"oidc_policy":{"issuer":"https://token.actions.githubusercontent.com","audiences":["<DATABRICKS_ACCOUNT_ID>"],"subject":"repo:ahmednabeelshah@264768073/vincent-ai@1485417682:ref:refs/heads/main"}}'`
4. In GitHub repository Settings → Secrets and variables → Actions → Variables, set `DATABRICKS_HOST` to the workspace origin and `DATABRICKS_CLIENT_ID` to the service principal application ID. Leave `VINCENT_DATABRICKS_WATCHER_ENABLED` unset or set it to `false` until approval. No Databricks PAT, OAuth client secret, or GitHub secret is needed. The workflow requests an ephemeral GitHub OIDC token only in the poll job.

To verify permissions without submitting a job, grant `CAN_VIEW` on the exact job and run the manual `probe_only=true` workflow dispatch after the OIDC policy and variables are configured. It performs only GET requests and writes nothing. If the run is still RUNNING, it verifies run-status access but cannot yet exercise task-output retrieval; output-read verification must wait until terminal success. The workflow is fail-closed behind repository variable `VINCENT_DATABRICKS_WATCHER_ENABLED`. Leave it unset or false until owner approval. A manual `workflow_dispatch` with `probe_only=true` performs one read-only status poll and, if terminal-success, validates task output without writing watcher state or publishing results. It does not enable recurring polling. The recurring schedule remains dormant while the variable is false.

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

Mocked tests cover RUNNING, successful terminal publication, deduplication, failed terminal state, job/task identity mismatch, source-commit mismatch, malformed output, batch mismatch, missing configuration, validation of an existing result and non-mutating probe mode. Local pytest execution: 11 passed. GitHub Actions run 51367420477 also passed all 11 mocked tests on the isolated PR branch. An initial workflow YAML parsing issue was corrected before this successful run. These tests do not call Databricks. Live status is verified through the existing MCP; task-output authorization remains unverified until the WIF principal is configured and a read-only API check succeeds.
