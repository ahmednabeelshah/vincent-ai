# Vincent GPU MCP V8 — staged deployment, 2026-12-10

Purpose: remove the Android/Termux dependency for private Vincent Quant operations. No commercial UI or general-purpose model work.

- Isolated branch `dev/vincent-gpu-mcp-v8` from Qwen readiness commit `68ce556570f9585ae4d2e7c2e124a71d5c04c8a2`. No changes to main, Qwen runtime, Rupaiyya or its existing CPU/GPU connectors.
- Source: `infra/vincent-gpu-mcp/worker.mjs`. Security tests: `worker.test.mjs`. GitHub Actions run [48540912821](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/48540912821), job 149132512783, passed syntax check and 9/9 mocked CPU tests, zero failed/skipped, source commit `9a3cc4c82cdd7fe1bd87e360bcc65a44c1a2a128`. No live Databricks calls.
- Separate Cloudflare Worker `vincent-gpu-mcp` uploaded successfully, workers.dev enabled and previews disabled. MCP URL: https://vincent-gpu-mcp.shahnabeel9210.workers.dev/mcp . Cloudflare settings readback confirms GPU execution, ACL attestation and budget attestation all remain false. Public health HTTP probe via available browser tool could not access the endpoint; runtime probe remains unverified.
- Existing standby Worker already has dedicated Vincent GPU service-principal bindings. Only nonsecret AUTH0_ISSUER, AUTH0_ALLOWED_SUB and VINCENT_GPU_CLIENT_ID were copied between Worker settings. No secret values read, printed, copied or exposed. New Worker does not yet have AUTH0_CLIENT_ID or VINCENT_GPU_CLIENT_SECRET; Cloudflare secret values cannot be retrieved from existing Worker.
- Auth0: configure separate API audience exactly the new MCP URL, RS256, scopes vincent:read and vincent:execute, exact owner subject and permitted OAuth client. Reuse authorized client where possible; connection requires owner action. OAuth client ID and dedicated GPU service-principal OAuth secret must be set on new Worker in Cloudflare dashboard by owner (or trusted admin). Do not paste secrets in chat. If old secret is unavailable, create another secret for existing principal without revoking the old secret.
- Current conservative run 474820182373119 previously passed; optimized run 905205669370426 last known submitted. Both IDs explicitly read-allowlisted. No new GPU job submitted, no existing run canceled/edited, no Databricks ACL changes.
- Worker exposes authenticated capability, read status, preflight and a single-plan submit implementation. Submit requires additional vincent:execute scope, exact unexpired administrator-controlled grant, explicit ACL/budget/execution flags, known runs terminal, matching repository URL/head/path and notebook object, passing exact readiness report for training; fixed notebook SHA256, single GPU, no silent fallback, timeout, zero retries and stable Databricks idempotency key. These are CPU-tested only. Worker requests scoped Databricks OAuth `jobs workspace`; live acceptance and effective principal rights are NOT yet verified. No arbitrary notebook source, job editing, credential change or API proxy.
- Known limitations before enabling write: current training prerequisite allowlist contains the two existing RTX runs only (A10 validation can be planned, A10 training requires reviewed future run registration). Dynamic run status currently relies on active grant, add durable run registration/receipt recovery after grant expiry. Idempotency is per fixed plan, not a globally atomic GPU budget or cross-plan lock; add durable lease and reconcile active submissions before changing a grant. Validate actual Serverless single-GPU access, runtime timeout, current run visibility, pinned Git-folder and volume permissions, cost ceilings, V8 notebook license acknowledgment, server-side scheduling/recovery and authenticated live read-only transport. V8 runs its own receipt/profile checks and fresh stress before learning; matching fingerprint is not proof of the same physical serverless instance. Do not activate GPU writes or claim production readiness until these are verified. Existing CPU executor and V6 saved job remain untouched.

Next: complete one-time OAuth/secret connection, test read-only status for both existing runs, resolve any access blockers without broadening privileges, finish durable launch/recovery/scheduling controls, then approve bounded standing Qwen V8 plan. New fusion models require their own reviewed pinned plans. No GPU execution without owner authorization.

## A10G training recovery authorization (2026-12-11)

Databricks readiness run `912077984954743` terminated successfully with 14 PASS gates, gate 12 marked NOT_APPLICABLE, and an `a10g_v7` READY verdict. The former recovery workflow required a readiness-only standing grant, constructed its own training grant with a fixed deadline, and reused a license acknowledgment from the skipped RTX training task. The generic MCP grant still has its original readiness-run allowlist.

After review, a Cloudflare administrator must configure the private `VincentA10Recovery` Workflow deployment through its administrator-managed environment bindings:

- Set `VINCENT_GPU_A10_RECOVERY_APPROVAL` to `vincent-v8-mcp-recovery-627461729533330-a10g-r1`.
- Set `VINCENT_GPU_A10_RECOVERY_GRANT` to a JSON object with exactly these fields.

| Field | Required value |
| --- | --- |
| `stage` | `"train"` |
| `platform` | `"a10g"` |
| `mode` | `"conservative"` |
| `timeout_seconds` | `43200` |
| `not_before`, `expires` | Integer Unix seconds. Active window of at most 24 hours with at least one hour remaining at submission. |
| `validation_run_id` | `912077984954743` |
| `license_ack` | Explicit acknowledgment of the pinned Qwen3-32B license for this run, using the notebook's `<name> <YYYY-MM-DD>` format. |

- Verify the dedicated Databricks principal's effective ACL and the single-A10 budget, then set `VINCENT_GPU_EXECUTION_ENABLED`, `VINCENT_GPU_ACL_ATTESTED`, and `VINCENT_GPU_BUDGET_ATTESTED` to the string `true`. Keep credentials in the deployment's existing secret bindings.
- A separately authorized administrator may invoke the private Workflow after deployment review. Retire the recovery grant and approval when the authorized run is reconciled. Resolve ambiguous submission by reconciling the fixed run identity and idempotency token before any repeat invocation.

The workflow rechecks the approval immediately before submission. The fixed 12-hour job runs a 30-minute CPU checkpoint audit before a single A10 train task. The audit pins both completed learning rates (`1e-05`, `2e-05`) and the `5e-05` optimizer checkpoint `ckpt-00000250-faaf42be7b1f`. The pinned notebook uses the existing checkpoint destination, skips completed candidates and restores the unfinished candidate from step 250. A changed audit, checkpoint, readiness report, notebook pin, or unreconciled prior RTX training blocks the run. Retries and hardware fallback remain disabled for compute.

Local verification passed all 25 GPU MCP tests and all 6 CPU checkpoint audit tests. Recovery execution remains pending the administrator grant and deployment review.

## ChatGPT status repair for the existing Qwen recovery run — 2026-12-11

Cloudflare Workflows reported `Databricks OAuth transport failed` for the original monitor. The private ChatGPT connector successfully read both pinned RTX readiness runs, but explicitly denied the A10G parent and task IDs. The Vercel account has the Vincent web project and Databricks-native probe previews. Neither provides a Vincent Databricks status tool. The native probe remains connectivity-only.

This branch adds opt-in read-only monitoring for Databricks parent run `685738115387835`. The administrator can set `VINCENT_GPU_A10_STATUS_RUN_ID=685738115387835` on the existing private Worker after deploying the reviewed revision. Keep the existing OAuth client, subject, scopes and Databricks principal. The handler verifies the fixed parent ID, job ID, run name and both task IDs before returning only lifecycle and result fields. It accepts no other dynamically supplied run ID, fetches no output, and grants no submission authority. The configuration is independent of the expired training grant. Validate from the existing ChatGPT connector with an authenticated status call after deployment. This branch was tested locally against the full 30-test CPU Worker suite. No live configuration or run was changed.

Keep Vincent the priority and restrict its GPU work to the secondary Databricks workspace. Use A10G first for individual models and reserve RTX PRO 6000 for unified model fusion and final validation. Vincent's end goal is a unified learned representation that retains the individual models' capabilities. Use the existing authorized Cloudflare or Vercel route when one becomes unavailable. Access denials require the applicable approved read or execution grant. Keep credentials private and preserve checkpoints, quality gates, GitHub handoffs and the existing job identity.

## Durable registration for future MCP submissions

The existing MCP submit handler requires an administrator-bound SQLite Durable Object named `VINCENT_RUN_REGISTRY`, class `VincentRunRegistry` exported by `admin-entry.mjs`. The registry serializes claims for the secondary workspace and persists approved run ownership separately from execution-grant expiry. Reconcile by polling the registered parent run. A verified terminal parent and child release the lease. An ambiguous submit keeps the lease closed pending administrator reconciliation against Databricks. The existing A10G parent uses its separate pinned read path.

31 local CPU tests passed. The Worker and binding are staged in source only. Before activation, smoke-test the binding, reconcile existing jobs, and restrict execution to this one submission path. Legacy administrator Workflows do not share this lease. Vercel failover requires forwarding through the same authorized coordinator before any execution is enabled there. No GPU job has been submitted by this change.
