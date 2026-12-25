# Final MCP Deployment Bundle — 2026-12-25 UTC

Status: **Implemented, Offline-Tested, UC Grants Verified Live, NOT Deployed** (Cloudflare token and `18be4dba...` OAuth secret are absent in this VM).

## 1. Exact SHA-256 Digests (`fix/mcp-monitoring-recovery-20261225`)

| File | SHA-256 |
|---|---|
| `infra/vincent-general-mcp/run-registration.mjs` | `af389aba34113f167626f73074856d3b5d70528695fbe2583e6c48da3e7ecaa8` |
| `cloudflare/worker-patches/checkpoint-authz.mjs` | `5d5b41decc5bb7386b075bbae87c6db7c903c20797f072d123ef442240a63a14` |
| `cloudflare/worker-patches/checkpoint-read-only.mjs` | `1068578c76a00a491b99ffe4adcc913341efb4fdd154bfd05880510872c33c5b` |
| `cloudflare/worker-patches/prepare-general-worker.mjs` | `c618363a819c2bd799e075c672c73906c8f3071af54627821ff06acda09ba2fc` |
| `cloudflare/worker-patches/prepare-unified-general-worker.mjs` | `f4026bc8fe7a0a8c4f1484a06ad2c1087c381e3ed94ceeab63feefd7b411b145` |

Test receipt: `node --test infra/vincent-general-mcp/run-registration.test.mjs` -> **5/5 passed** (138ms).

## 2. Live Unity Catalog Verification (`18be4dba-8724-4a92-aae1-461d83bb3e1b`)

- `catalog workspace`: `USE_CATALOG` (unchanged)
- `schema workspace.default`: `USE_SCHEMA` (unchanged)
- `volume workspace.default.vincent_checkpoint_sync`: `READ_VOLUME`, `WRITE_VOLUME` (unchanged)
- `volume workspace.default.vincent_parent_readonly`: **`READ_VOLUME` ONLY** (direct grant verified; read-only preserved, `WRITE_VOLUME` absent)
- `volume workspace.default.vincent_checkpoints`: `{}` (zero privileges)

No Auth0 RBAC change needed: `checkpoint-read-only.mjs` authorizes via the signed OAuth `scope` claim (`vincent:checkpoint:read`), not `permissions[]`.

## 3. Verified vs Unverified vs Undeployed

- **Verified**: UC effective & direct grants via Databricks admin API; Batch 3 (`421849029666980`, job `944927129470496`) `RUNNING` and untouched; all 4 security defects fixed & unit-tested (`5/5` pass); unified patcher dry-run `DRY_PATCH_OK`.
- **Unverified in this VM**: Token-minted `18be4dba...` SP `LIST`/`GET` on `vincent_parent_readonly` (requires Worker secret `VINCENT_CHECKPOINT_EXPORT_CLIENT_SECRET`); latest live Cloudflare Worker version ID (must be queried live by ChatGPT before deploying; do not assume `e25953dd-14d1-46a7-9153-21c059b05f1b` is still latest).
- **Undeployed**: `run-registration.mjs` + `checkpoint-read-only.mjs` + `prepare-unified-general-worker.mjs` are staged only.

## 4. Exact Deployment Procedure for ChatGPT

1. **Snapshot live baseline**: Fetch current active deployment ID, version ID, all existing modules, and all bindings (preserving `56/56` bindings, secrets, compatibility date, routes, and `VincentGpuJournal` SQLite DO namespace with zero migrations/deletions). Record this live version ID as the **rollback target**.
2. **Verify digests**: Re-check all 5 SHA-256 digests in Section 1 and verify live `general-worker.mjs` digest before patching (`5b11a62cbdad60cd5fb1deaa9afefc15e06c73df3bb94a9061cf75f034f80e27` or stop on drift).
3. **Patch & wire DO**: Run `prepareUnifiedGeneralWorker(liveGeneralWorkerSource)`, wire `makeDurableExternalRunStore(this.ctx.storage).registerExternalRun(id, meta)` on `VincentGpuJournal`, and bundle `run-registration.mjs` + `checkpoint-read-only.mjs` + patched `general-worker.mjs`.
4. **Deploy new version** (100% traffic only after upload verification). Never overwrite secrets or delete `VINCENT_GENERAL_MONITOR_RUN_IDS`.
5. **Post-deploy live checks (zero new training jobs)**:
   - `vincent_general_run_status({ run_id: 421849029666980 })` -> `RUNNING`
   - `vincent_general_checkpoint_read({ volume: "parent_readonly", action: "list", path: "native_sampled_recovery_v9b" })` -> bounded JSON listing
   - `vincent_general_checkpoint_read({ volume: "parent_readonly", action: "manifest", path: "native_sampled_recovery_v9b/VINCent_COMPLETE.json" })` -> SHA-256 `7c01060895a799abf779dda3887e5fff8c76903e7d485367b35d0a4234ea9e93`
   - Foreign/unapproved run rejection -> `Monitoring not authorized`
   - Existing `tools/list` confirms `vincent_general_register_run`, `vincent_general_checkpoint_read`, and CPU prepare tools.
6. **Rollback**: Promote the snapshotted live version ID from Step 1 back to 100% traffic immediately on any regression or auth failure.
