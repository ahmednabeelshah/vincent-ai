# External integrations and activation gates

## Supabase

The connected account currently exposes the existing Rupaiyya project. Vincent Qwen Studio requires a separate, dedicated Supabase project; do not reuse or modify Rupaiyya. The migration under supabase/migrations/ prepares owner-scoped project/task/event/provider-usage tables with RLS, idempotency and an approval status. It has not been applied. The current Worker validates bearer sessions remotely against Supabase Auth /auth/v1/user; it never trusts browser-supplied JWT claims. Durable queue/checkpoint state is currently stored in the isolated Cloudflare Durable Object, not in these prepared Supabase tables.

Required Worker values after separate project provisioning: SUPABASE_URL, SUPABASE_PUBLISHABLE_KEY, ALLOWED_ORIGIN, plus frontend public variables NEXT_PUBLIC_SUPABASE_URL and NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY. Never expose a Supabase service-role key to the browser.

## Cloudflare Worker and Durable Object

Worker name: vincent-qwen-studio-api. The code is prepared but has not been deployed or bound to a live Durable Object. Cloudflare plan/usage availability has not been independently verified. Do not deploy until the free-tier cost conditions and Durable Object pricing/limits are confirmed and owner-authorized.

The manual deploy workflow requires CF_ZERO_COST_CONFIRMED=true, CF_API_TOKEN, and CF_ACCOUNT_ID. Use a scoped token for the intended account only. These values are not configured in this task, and no deployment was attempted.

Required Worker bindings/values include the Durable Object binding STUDIO_STATE, SUPABASE_URL, SUPABASE_PUBLISHABLE_KEY, ALLOWED_ORIGIN, ALLOWED_REPOSITORIES, and the app origin. Required random secrets include STUDIO_CONTROLLER_SECRET and APPROVAL_HMAC_SECRET (each at least 32 characters).

## GitHub worker and approval controller

The new workflow is .github/workflows/vincent-qwen-studio-worker.yml. It has workflow_dispatch and repository_dispatch triggers, contents: read, disabled checkout credential persistence and a 20-minute job ceiling. It clones only public/non-archived target repositories, pins the base SHA, checks out an isolated local branch and runs untrusted test commands under nobody with a minimal environment. It calls the Worker controller for leases, heartbeats, Qwen requests, progress, checkpoints and completion.

The workflow file is currently only on feature/vincent-qwen-studio-20261220. GitHub requires a dispatchable workflow to exist on the repository default branch. No workflow registration or main-branch change was made; automatic dispatch therefore remains blocked until explicitly authorized.

Credentials are separate by purpose:
- STUDIO_CONTROLLER_SECRET: shared between the Worker and GitHub Actions runner; controls internal lease/progress/inference/checkpoint endpoints.
- GITHUB_DISPATCH_TOKEN: separate token limited to Actions write for ahmednabeelshah/vincent-ai; stored only as a Cloudflare Worker secret. STUDIO_WORKER_DISPATCH_REF must be main after the workflow is registered there.
- GITHUB_WRITE_TOKEN: a separate repository-scoped contents-write token for approved target repositories; stored only as a Cloudflare Worker secret. It is not used in the Actions test process.
- APPROVAL_HMAC_SECRET: random HMAC key for short-lived one-use approvals.

The Worker checks the exact ALLOWED_REPOSITORIES list. The execution runner currently rejects private/archived repositories and only tests public source. The publish route revalidates the task owner, passing test receipt, checkpoint hash, task branch, base SHA, public repository and branch nonexistence. It creates only studio/<task-id> and never merges. None of these credentials are configured; no GitHub task write was executed.

## Qwen-only inference

**No Qwen model is currently enabled.** The previous OpenRouter candidate `qwen/qwen3-coder:free` is disabled because OpenRouter removed that free route in November 2026. The Qwen 480B route remains disabled. The policy now fails closed for every model until a live, authorized Qwen endpoint and enforceable zero-cost billing are verified.

The official Alibaba Model Studio Qwen-Coder guide documents `qwen3-coder-next` through the DashScope-compatible API and describes a 1-million-token, 90-day free quota for new users in the China (Beijing) region. The current Model Studio pricing page separately states that its listed `qwen3-coder-flash` series has no free quota. This does not establish that the owner's account or the exact `qwen3-coder-next` endpoint has a usable free quota. A DashScope API key, region/workspace endpoint, account eligibility check, provider-specific quota-exhaustion control and a verified zero-billing contract are all absent. The DashScope adapter is not implemented or enabled.

The existing OpenRouter adapter requires exact provider model identity and a numeric per-request cost of zero. Do not reuse that response contract to infer DashScope is free. Do not set `ALLOW_INFERENCE` or `QWEN_ACCOUNT_ZERO_COST_CONFIRMED`, and do not call any provider, until an owner-authorized account has a confirmed free-only setting that prevents paid overage. The internal quota ledger is not billing evidence. No live provider request or model response was made.

## Google Drive

The Worker has OAuth connect/callback routes, one-use random OAuth state in Durable Object storage, AES-256-GCM encrypted per-user refresh/access tokens, token refresh and a resumable upload endpoint. It requests only https://www.googleapis.com/auth/drive.file. Uploads are capped at 5 MiB and require exact Content-Length. Required values/secrets: GOOGLE_CLIENT_ID, GOOGLE_CLIENT_SECRET, GOOGLE_REDIRECT_URI, DRIVE_TOKEN_ENCRYPTION_KEY (base64-encoded 32-byte key), DRIVE_FOLDER_ID, and STUDIO_APP_ORIGIN. None are configured or live-tested.

## Exact-model and recovery hardening — 2026-12-20

Coding-task state and checkpoints now bind the original Qwen480 model and immutable revision. Legacy model IDs and mismatched checkpoints fail closed, and a persisted failed test resumes the next bounded repair. Approval requires a fresh recognized test command with numeric zero process exit and a sequenced receipt; direct worker success cannot bypass owner publication. These are public mock-component safeguards, not actual Qwen intelligence/evaluation or free-inference proof. The target remains disabled; no live provider or autonomous cadence is authorized by this change.
