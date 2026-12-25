# Final Assembled MCP Worker Deployment Bundle — 2026-12-25 UTC

Status: **SOURCE REPAIRS IN PROGRESS; NOT DEPLOYED**. The previously staged version 140 omitted the active scheduled handler. The exact handler was recovered from active version 139 and restored in the candidate source. The checkpoint export dependency is now included in this source tree.

## 1. Exact SHA-256 Digests (`fix/mcp-monitoring-recovery-20261225` + checkpoint validation)

| Module | SHA-256 |
|---|---|
| `infra/vincent-general-mcp/general-worker.mjs` | `df58f0d53e919c88094ff4f4f6479b339892d39d031193896ed80dde4f26b402` |
| `infra/vincent-general-mcp/general-journal-do.mjs` | `d919c6b46a83031cb9a10f8eb886c08cac2bbe40ca0e290c9d87dbda9a453b4e` |
| `infra/vincent-general-mcp/general-databricks-transport.mjs` | `71ec694d895b82532df8bcdbd9e7475a896cfc6d061602745a8d95958532a11f` |
| `infra/vincent-general-mcp/general-production-entry.mjs` | `b02fbdff61bcf23ab7e5a2a46c99a7bf45b82554bedfc4bc42ce15f6c0f7af1e` |
| `infra/vincent-general-mcp/run-registration.mjs` | `af389aba34113f167626f73074856d3b5d70528695fbe2583e6c48da3e7ecaa8` |
| `infra/vincent-general-mcp/checkpoint-read-only.mjs` | `b2f6e1337947b77e863b90266efbbd5e83bac00f9203123082e55a8cfe45a80b` |
| `infra/vincent-general-mcp/checkpoint-export.mjs` | `0d09ef9b16b89e9e88495042bcb21e676cf5730d312f3b58b1078c69d960742a` |
| `infra/vincent-general-mcp/checkpoint-authz.mjs` | `5d5b41decc5bb7386b075bbae87c6db7c903c20797f072d123ef442240a63a14` |

## 2. Verified Integration Tests

Executed against the complete sibling module tree from `infra/opencode-oauth-pkce-20261222` with `node-cloudflare.test-helper.js`:
- Prior assembly suite: **7/7 PASSED, 0 FAILED, 0 SKIPPED** (224.9ms). After restoring the exact active scheduled handler, new local regressions passed **4/4** across checkpoint token validation and schedule/feedback preservation.
- Caught and fixed two real integration bugs prior to deploy:
  1. `REGISTER_RUN_TOOL` dispatch moved above the static tool allowlist guard (`general-worker.mjs:299`) so `tools/call` succeeds instead of returning `-32602`.
  2. Added `verifyCommit=null` to `createWorker({...})` destructured parameters (`general-worker.mjs:173`) fixing out-of-scope `opts.verifyCommit` `ReferenceError`.
- Covers: `401` unauth rejection, `tools/list` (`vincent_general_checkpoint_read`, `vincent_general_register_run`), Batch 2 static allowlist, Batch 3 auto-verify + durable DO persistence + **simulated Worker restart** recovery, repeated registration idempotency (`ALREADY_REGISTERED`), missing `vincent:execute` scope rejection, owner/path/digest/pinned-workflow GitHub verification, no `creator_user_name` fallback, ambiguous compute rejection, and DO `tx.rollback()` on conflict/readback failure.

## 3. Live Rollback Baseline (Verified through Cloudflare API)

- Current active version (rollback target): **`186597d7-59d1-4498-8169-41e04994bc48`**
- Existing bindings: **56/56** preserved on the active version (including `VINCENT_CHECKPOINT_EXPORT_CLIENT_SECRET`, `VINCENT_GENERAL_MONITOR_RUN_IDS`, and the `VincentGpuJournal` SQLite DO namespace — zero migrations/deletions).
- Active 5-minute cron is `*/5 * * * *`; the exact version 139 `scheduled()` call to `sharedJournal(env).tickAutonomous()` and `/v1/autonomous-feedback` route are retained in the corrected source.
- No Auth0 changes required (`vincent:checkpoint:read` scope verified). The current export identity mismatch remains the only owner-level blocker: Cloudflare binding `25bdd244-46f5-4d44-a661-d040d7624235` does not match the `READ_VOLUME` grant to `18be4dba-8724-4a92-aae1-461d83bb3e1b`.

## 4. Deployment Gate and Rollback

1. Snapshot active version `186597d7-59d1-4498-8169-41e04994bc48`, preserve 56 bindings, 41 existing production modules, and SQLite DO.
2. Upload the corrected source with all 8 pinned modules and inherited bindings. Do not promote until the Databricks export principal is aligned with its read-only volume grant and live LIST/GET checks succeed.
3. Promote only after non-production checks confirm scheduled/fetch handlers, all bindings, DO export, and read-only checkpoint receipts.
4. Post-deploy live checks (zero duplicate training jobs):
   - `vincent_general_run_status({ run_id: 421849029666980 })` -> `RUNNING`
   - `vincent_general_registered_runs({})` -> includes `421849029666980`
   - `vincent_general_register_run({ run_id: 421849029666980 })` -> `ALREADY_REGISTERED` (`duplicate_prevented: true`)
   - `vincent_general_run_status({ run_id: 999999 })` -> `Monitoring not authorized`
   - `vincent_general_checkpoint_read({ volume: "parent_readonly", action: "list", path: "native_sampled_recovery_v9b" })` -> bounded listing
   - `vincent_general_checkpoint_read({ volume: "parent_readonly", action: "manifest", path: "native_sampled_recovery_v9b/VINCent_COMPLETE.json" })` -> SHA-256 `7c01060895a799abf779dda3887e5fff8c76903e7d485367b35d0a4234ea9e93`
5. Roll back to version `186597d7-59d1-4498-8169-41e04994bc48` on any failure.
