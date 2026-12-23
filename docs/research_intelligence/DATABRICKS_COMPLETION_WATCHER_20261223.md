# Databricks completion watcher: main-branch staging

## Current run and future-batch discovery

- Initial pin: batch 1, parent run 715219516282053, job 791539388474967, task 886977148969384, source commit 8c28288c764f7e7876bd663c1b03bebe057f3e01.
- Active run record also pins task key `vincent`, source branch `research/cpu-bridge-folding-20261223`, and `monitor_future_runs=true`.
- After a successful batch, the watcher calls the read-only Jobs `list_runs` operation for the same job. It accepts exactly one new parent run, then verifies job ID, task key, source branch and 40-character source commit before updating `ACTIVE_RUN.json` to batch+1. It then follows that run until terminal state, reads output only after TERMINATED/SUCCESS, and dispatches the result consumer once per published batch.
- No manual active-run re-pinning is required for later batches. New research runs must continue using this existing job ID, task key and source branch. Zero or multiple unseen runs, a different branch/task, or invalid source metadata fail closed and stop monitoring for manual review.
- Latest authorized Vincent MCP read: parent run 715219516282053 and task 886977148969384 remain RUNNING; CPU-only, A10 disabled, no provider quota denial.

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

The script and mocked tests live under `research/controller/` rather than the broad `scripts/**` and `tests/**` paths. This deliberately avoids triggering the existing main-branch self-correction workflow (which can launch its local 27B CPU backend when selected checks fail). The watcher script uses only Databricks SDK Jobs `get_run`, `list_runs` and `get_run_output` read operations. It verifies parent/job/task identity, task key, exact source branch and source commit. It never submits, repairs, cancels, edits, or starts compute. It does not read or write Databricks checkpoints.

While RUNNING, it records watcher state only and never reads task output. On TERMINATED/SUCCESS, it reads the task output, validates the CPU-only and non-promotion safety envelope, exact expected batch number, required quality-gate fields and numeric invariants, then atomically writes `research/controller/results/<batch>_<run_id>.json`. The watcher receipt records schema, batch, run ID, job ID, task run ID, source commit, source branch, task key, terminal state and result path. Failed terminal states never publish. An existing result is deduplicated only when its full identity/terminal receipt is already present; otherwise the watcher rechecks the live run and task output before restoring a receipt. A separate dispatch ledger records the consumer workflow run request per batch so normal 15-minute polling does not issue repeated workflow dispatches; ambiguous dispatch retries are still protected by the consumer's durable Claude event ledger.

## Main-branch consumer integration

The isolated consumer bridge was merged into main by [PR #37](https://github.com/ahmednabeelshah/vincent-ai/pull/37), commit `da4020e22eea89c682d61460a7c03946632336f5`. It ports only the existing result reporter, chain planner, Claude routine trigger and durable trigger ledger. It does not merge unrelated research-branch notebooks, experiments, registries or checkpoint code.

The merged watcher workflow on main includes the explicit post-publication caller:
- After the result and terminal-success watcher receipt are committed to main, the watcher checks both files and dispatches `vincent-databricks-result-consumer.yml` using `gh workflow run` with `batch`, `run_id`, `publication_sha` and `fire=true`.
- The caller requests `actions:write` only to create this explicit workflow_dispatch. GitHub documents workflow_dispatch as an exception to GITHUB_TOKEN's normal suppression of downstream workflow runs; the consumer workflow must already exist on the default branch.
- PR #37 merged first, followed by PR #36; both merges completed with no content conflicts.

The consumer validates the exact active-run pin, watcher PUBLISHED/TERMINATED/SUCCESS state, publication commit ancestry and result/watcher/active-run blob identity, latest batch, controller COMPLETE status, safety envelope and every unit's class-0 integrity receipt. It accepts legacy schema 1 and rolling schema 2 receipts; schema 2 additionally requires exact task key, source branch and future-run monitor policy. It preserves the existing ledger, commits a write-ahead reservation before any Claude request, and fences workflow reruns with both GitHub run ID and run attempt. Consumer and watcher share the same GitHub concurrency group to serialize main-branch writes. Ambiguous partial failures require manual reconciliation and are never automatically replayed.

Claude remains disabled by `VINCENT_CLAUDE_TRIGGER_ENABLED`, unset/false. Watcher polling remains disabled by `VINCENT_DATABRICKS_WATCHER_ENABLED`, also unset/false. No Claude API request has been made.

The published result payload does not contain a raw checkpoint digest. The bridge validates the controller's class-0 checkpoint-integrity attestation and exact source/run/task identity, but does not independently hash checkpoint bytes. An independent digest requires a separate reviewed notebook/result-schema change.

## Schedule compatibility

The existing frontier autonomy is a separate GitHub Actions workflow and state system. Its 15-minute cycle is externally dispatched to `vincent-unified-experiment-queue.yml`. That workflow has concurrency group `vincent-unified-continuous-${github.ref}`; this watcher uses `vincent-databricks-completion-watcher`, writes only `research/controller/**`, and does not alter frontier files or state. The consumer bridge is configured to share the watcher pipeline concurrency group so watcher publication and consumer ledger writes serialize; this group is still independent of the frontier workflow. Both systems may start in the same 15-minute window but do not share mutable data paths or leases.

The repository workflow inventory did not expose a separate 12-hour backup workflow. No existing backup schedule was modified. The watcher workflow is active at the GitHub definition level, but the recurring poll job remains skipped because its activation variable is false.

## Verification

Mocked watcher tests cover RUNNING, successful terminal publication, deduplication, failed terminal state, job/task/source identity, malformed output, batch mismatch, missing configuration, result recovery, non-mutating probe, future-run discovery, idle polling, wrong branch/task and multiple unseen runs. GitHub Actions run [51375091830](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51375091830) passed 22 tests, plus YAML and embedded shell syntax checks. Consumer bridge CI [51370962971](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51370962971) passed 25 tests and parsed both bridge workflow YAML files. These are mocked/offline tests and do not call Databricks or Claude. Live parent run status is verified through the existing MCP; task-output authorization remains unverified until the WIF principal is configured and a read-only API check succeeds.


## Integration verification and current activation state (2026-12-23 IST)

- Main-branch watcher CI [51375818714](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51375818714): 22 tests passed; watcher workflow YAML and embedded shell scripts parsed.
- Main-branch consumer CI [51377327015](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51377327015): 29 tests passed; Python import graph and both consumer workflow YAML files parsed.
- That CI run inspected only presence/boolean status of repository config, never emitted any secret or variable values: `DATABRICKS_HOST` absent; `DATABRICKS_CLIENT_ID` absent; `VINCENT_DATABRICKS_WATCHER_ENABLED` false/unset; `VINCENT_CLAUDE_TRIGGER_ENABLED` false/unset; both existing Claude routine secrets are present.
- Both workflows are enabled at the GitHub workflow-definition level, but the watcher poll job is skipped by its false activation variable. No automatic polling, output read, publication or Claude dispatch has occurred.
- Latest authorized Databricks MCP status: run 715219516282053 and task 886977148969384 still RUNNING, CPU-only, A10 disabled, quota flags false. Task output cannot yet be tested until terminal SUCCESS.
- The existing Vincent MCP read token is not exposed to GitHub and no Databricks account-admin/OIDC federation or job-permission administration methods are available through the connected tools. No watcher service principal, federation policy, or `CAN_VIEW` ACL was created. Do not substitute the training service principal.
- No checkpoint contents or digests were read or modified. No Databricks job was submitted, repaired or canceled. The separate 15-minute frontier system and external 12-hour backup schedule were not edited.


## Final main verification (2026-12-23 IST)

- Consumer CI [51377327015](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51377327015): 29 passed; YAML validated; the watcher/consumer shared concurrency group assertion passed.
- Activation prerequisite check in that run: Databricks host absent, service-principal client ID absent, watcher flag false, Claude flag false, and both Claude routine secrets present. Only booleans were emitted; no values were exposed.
- Workflow definitions are active, but watcher polling and Claude calls remain gated off.
- No task output was retrieved, no result published, and no Claude request made.
