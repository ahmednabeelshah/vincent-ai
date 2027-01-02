# Databricks completion watcher: main-branch staging

## Current run and future-batch discovery

- Initial pin: batch 1, parent run 715219516282053, job 791539388474967, task 886977148969384, source commit 8c28288c764f7e7876bd663c1b03bebe057f3e01.
- Active run record also pins task key `vincent`, source branch `research/cpu-bridge-folding-20261223`, and `monitor_future_runs=true`.
- After a successful batch, the watcher calls the read-only Jobs `list_runs` operation for the same job. It accepts exactly one new parent run, then verifies job ID, task key and the resolved 40-character source commit before updating `ACTIVE_RUN.json` to batch+1. If Databricks returns a branch field, it must match the pinned branch. Because the Jobs run/task and current Job responses can omit `git_branch`, the workflow separately verifies with GitHub's read-only compare API that the resolved run commit is an ancestor of the pinned Git branch before activation or publication. It then follows that run until terminal state, reads output only after TERMINATED/SUCCESS, and dispatches the result consumer once per published batch.
- No manual active-run re-pinning is required for later batches. New research runs must continue using this existing job ID, task key and source branch. Zero or multiple unseen runs, a different branch/task, or invalid source metadata fail closed and stop monitoring for manual review.
- Latest authorized Vincent MCP read: parent run 715219516282053 and task 886977148969384 remain RUNNING; CPU-only, A10 disabled, no provider quota denial.

## Authentication design

The watcher uses OAuth 2.0 machine-to-machine authentication with the dedicated Vincent Watcher service principal. GitHub Actions supplies:

- Repository variables: `DATABRICKS_HOST` (HTTPS workspace origin) and `DATABRICKS_CLIENT_ID` (service-principal application ID).
- Repository secret: `DATABRICKS_CLIENT_SECRET` (OAuth M2M client secret).

The pinned Databricks SDK is configured explicitly with `auth_type="oauth-m2m"` and requests only the `jobs:read` OAuth scope (GET/HEAD operations). This matches a service-principal OAuth secret scoped to Jobs → Read and prevents the SDK default `all-apis` request. It does not fall back to a PAT or GitHub OIDC. The client secret is read only from the GitHub Actions secret context and is never printed or persisted to repository files. The watcher workflow no longer requests `id-token: write`. Its job retains `contents: write` for result receipts and `actions: write` only for the explicit consumer workflow dispatch.

Databricks authorization is limited to `CAN_VIEW` on job 791539388474967. The watcher calls only Jobs `get_run`, `list_runs` and `get_run_output` GET operations. It does not submit, repair, cancel, edit, or start a Databricks job; it has no checkpoint access and does not use a training service principal.

## Authentication and activation sequence

1. A main-branch push changing the watcher workflow, watcher script or active-run pin causes one automatic `--probe-only` invocation. It uses OAuth M2M with the `jobs:read` scope and verifies the pinned parent/task identity and resolved source commit.
2. Before any subsequent monitoring/publication step, a read-only GitHub compare request proves that the exact resolved Databricks run commit is an ancestor of the configured source branch (`ahead` or `identical`). This substitutes for `git_branch`, which the Databricks run/task and Job responses may omit. A reported mismatch or failed compare stops the workflow.
3. The main-branch schedule is active at `*/15 * * * *`. Scheduled runs poll run status every 15 minutes using the dedicated watcher service principal. No repository-variable mutation is required; GitHub's provided `GITHUB_TOKEN` returned HTTP 403 for Actions variables update, so the workflow uses explicit event gates instead of pretending those variables were set.
4. While the run is RUNNING, the watcher performs status-only reads and does not call `get_run_output`. It reads task output only after `TERMINATED/SUCCESS`, validates the CPU-only/non-promotion envelope, exact batch, source/task identity, quality gate and integrity receipts, then publishes the result and watcher receipt.
5. Only a published terminal COMPLETE result is eligible for consumer dispatch. The watcher preserves the per-batch dispatch ledger and sends `fire=true` only after it has confirmed `WATCHER_STATE.json` is `PUBLISHED`. The consumer runs its own independent validation of publication ancestry/blob identity, active-run pin, terminal watcher receipt, COMPLETE payload and per-unit integrity receipts before any Claude action.
6. The consumer's `fire` input defaults to false. When explicitly passed true by the validated watcher path, the consumer commits its durable write-ahead Claude reservation before invoking the existing Claude routine and then persists the outcome. Its existing exactly-once state ledger, cooldown, ambiguous-outcome fencing and shared concurrency group remain in force. A HOLD, invalid payload, failed run, missing terminal output, or failed publication never reaches the reserve/fire steps.
7. A manual `workflow_dispatch` with `probe_only=true` remains read-only and does not publish or dispatch. The separate external 12-hour backup schedule is not part of this workflow and is not modified.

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

Claude is not called on RUNNING, HOLD, invalid output or failed publication. The watcher passes `fire=true` only after terminal COMPLETE publication; the consumer independently validates the publication, writes its durable exactly-once reservation and only then calls the existing Claude routine. No Claude API request has been made as of this verification.

The published result payload does not contain a raw checkpoint digest. The bridge validates the controller's class-0 checkpoint-integrity attestation and exact source/run/task identity, but does not independently hash checkpoint bytes. An independent digest requires a separate reviewed notebook/result-schema change.

## Schedule compatibility

The existing frontier autonomy is a separate GitHub Actions workflow and state system. Its 15-minute cycle is externally dispatched to `vincent-unified-experiment-queue.yml`. That workflow has concurrency group `vincent-unified-continuous-${github.ref}`; this watcher uses `vincent-databricks-completion-watcher`, writes only `research/controller/**`, and does not alter frontier files or state. The consumer bridge is configured to share the watcher pipeline concurrency group so watcher publication and consumer ledger writes serialize; this group is still independent of the frontier workflow. Both systems may start in the same 15-minute window but do not share mutable data paths or leases.

The repository workflow inventory did not expose a separate 12-hour backup workflow. No existing backup schedule was modified. The watcher workflow uses its native 15-minute schedule after the successful read-only M2M and branch-ancestry validations; no repository-variable write is required.

## Verification

Mocked watcher tests cover RUNNING, successful terminal publication, deduplication, failed terminal state, job/task/source identity, malformed output, batch mismatch, missing configuration, result recovery, non-mutating probe, future-run discovery, idle polling, wrong branch/task and multiple unseen runs. GitHub Actions run [51375091830](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51375091830) passed 22 tests, plus YAML and embedded shell syntax checks. Consumer bridge CI [51370962971](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51370962971) passed 25 tests and parsed both bridge workflow YAML files. These are mocked/offline tests and do not call Databricks or Claude. Live parent run status is verified through the existing MCP; task-output authorization remains unverified until the WIF principal is configured and a read-only API check succeeds.


## Integration verification and current activation state (2026-12-23 IST)

- Main-branch watcher CI [51375818714](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51375818714): 22 tests passed; watcher workflow YAML and embedded shell scripts parsed.
- Main-branch consumer CI [51377327015](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51377327015): 29 tests passed; Python import graph and both consumer workflow YAML files parsed.
- The earlier CI run's repository-variable inspection was stale and predates the owner-configured `DATABRICKS_HOST`/`DATABRICKS_CLIENT_ID` values and `DATABRICKS_CLIENT_SECRET` secret; do not use that older receipt as evidence of current credential state.
- The first live M2M read-only probe from GitHub Actions succeeded with `jobs:read`: pinned parent run `715219516282053` reported `RUNNING`; task key `vincent` and task run `886977148969384` matched, the resolved task snapshot commit matched the pinned SHA, and GitHub compare verified that SHA is on `research/cpu-bridge-folding-20261223`. Terminal output is not available until the run reaches `TERMINATED/SUCCESS`.
- Latest authorized Databricks MCP status: run 715219516282053 and task 886977148969384 still RUNNING, CPU-only, A10 disabled, quota flags false. Task output cannot yet be tested until terminal SUCCESS.
- The existing Vincent MCP read token is not exposed to GitHub and no Databricks account-admin/OIDC federation or job-permission administration methods are available through the connected tools. No watcher service principal, federation policy, or `CAN_VIEW` ACL was created. Do not substitute the training service principal.
- No checkpoint contents or digests were read or modified. No Databricks job was submitted, repaired or canceled. The separate 15-minute frontier system and external 12-hour backup schedule were not edited.


## Final main verification (2026-12-23 IST)

- OAuth M2M uses explicit `auth_type="oauth-m2m"` and only the `jobs:read` scope. The watcher workflow has no `id-token: write` permission or GitHub OIDC path.
- GitHub Actions post-merge read-only probe [51409768184](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51409768184) completed successfully: Databricks `get_run` returned `RUNNING`; the exact resolved task snapshot commit matched the active pin; the GitHub compare step proved that commit is reachable from `research/cpu-bridge-folding-20261223`. The workflow definition (ID 465603697) is active with `*/15 * * * *`.
- PR #48 merged the GitHub ancestry gate; PR #49 merged the native recurring schedule and explicit Claude fire gate. The failed repository-variable writes were removed; no Actions-variable mutation is required.
- Claude dispatch is initiated only after a watcher PUBLISHED terminal-success result, then independently validated by the consumer for exact publication/identity, COMPLETE status, safety envelope and per-unit integrity receipts before its write-ahead reservation and durable exactly-once trigger ledger. No Claude API request has been made.
- The Databricks run and task remain RUNNING (parent 715219516282053, task 886977148969384, key `vincent`). Task output was not requested while RUNNING; `get_run_output` access remains unverified until TERMINATED/SUCCESS.
- No checkpoints read/written, no Databricks job mutation, no compute submitted, no paid compute enabled. Separate 15-minute frontier workflow and the existing 12-hour backup are unchanged.
