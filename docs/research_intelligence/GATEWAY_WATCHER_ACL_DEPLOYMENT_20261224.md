# Gateway deployment: watcher view access (PR 96), 2026-12-24

| Item | Value |
|---|---|
| Source | merge `c621045124f30ca86a706e74f0da0b59283015fe` |
| Worker | `vincent-general-mcp` |
| Live version | `e25953dd-14d1-46a7-9153-21c059b05f1b` (138) |
| Deployment | `284ba279-afce-4649-a58c-5a80b51e4d3d`, 100% |
| Rollback target | `69dafa95-6260-46d9-bd3c-41ab80af5918` (137) |
| Changed module | `general-databricks-transport.mjs`, blob `d0b57f56` to `59724af6` |
| Unchanged | 40 modules, 55 bindings, handlers, Durable Object export, runtime, cron |
| Added binding | `VINCENT_WATCHER_SP_ID` (plain text, Vincent Watcher application id) |

## Checked after deployment
- `vincent_general_capabilities` and `vincent_general_connection_probe` pass.
- Worker events on the new version (scheduled, fetch, RPC) are `ok`, no errors.
- `vincent_general_cpu_prepare` of the batch 3 source: `HOLD_READINESS`, 1 active run. Nothing created.
- Batch 2 run `422269984476165` still running.

## Open
- `CAN_VIEW` is unverified until a new CPU job exists (batch 3). A refused grant is silent: the job is created without it.
- Batch 2 job `802778021441688` predates the grant. Unless an admin adds Can view, the watcher cannot see batch 2 and will label the batch 3 run as batch 2.
- No scheduled watcher run was visible after the discovery fix `fe7d029` at 13:25 UTC.

## Deploying again
Three live modules differ from `research/continuous-operations-v5-20261222`: `general-worker.mjs`, `general-production-entry.mjs`, `general-owner-monitor.mjs`. Do not deploy that tree whole. Replace single modules and inherit bindings from the active version.
