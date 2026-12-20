# External integrations and activation gates

## Supabase

The connected account currently exposes one active project named **Rupaiyya**. This Studio must not reuse or modify it. The migration under `supabase/migrations/` is prepared for a separate, dedicated project only. It creates owner-scoped tables and enables RLS. No project was created and no migration was applied. The Worker validates bearer sessions against Supabase Auth's /auth/v1/user endpoint; it does not trust browser-supplied JWT claims. Set SUPABASE_URL and SUPABASE_PUBLISHABLE_KEY only after provisioning a separate Studio project.

## Cloudflare

The Worker is isolated as `vincent-qwen-studio-api`. The manual Wrangler workflow requires:
- GitHub Actions variable `CF_ZERO_COST_CONFIRMED=true`, set only after the Cloudflare free-plan and resource conditions are verified.
- Actions secrets `CF_API_TOKEN` and `CF_ACCOUNT_ID`.
- A narrowly scoped token for Worker Scripts edit on the intended account.
- A separate Worker secret `OPENROUTER_API_KEY`; never put it in GitHub source or browser variables.

The current Cloudflare connector cannot read subscription/billing plan because the connector scope request is not allowed. No deployment was performed.

## Google Drive

The Worker now has OAuth connect/callback routes, one-time random OAuth state held in Durable Object storage, AES-256-GCM encrypted per-user refresh/access tokens, token refresh, and a resumable upload endpoint. It requests only https://www.googleapis.com/auth/drive.file and requires an explicitly configured DRIVE_FOLDER_ID. Uploads are capped at 5 MiB and require Content-Length to be present and exact. No Google credentials, redirect URI, encryption key, or Drive folder have been configured; the integration is not active or tested against a live Google account. Required secrets/config: GOOGLE_CLIENT_ID, GOOGLE_CLIENT_SECRET, GOOGLE_REDIRECT_URI, DRIVE_TOKEN_ENCRYPTION_KEY (base64-encoded 32-byte key), DRIVE_FOLDER_ID, STUDIO_APP_ORIGIN.

## GitHub repository operations

The Worker supports one narrow branch-creation operation. Every call requires a Supabase-authenticated user and exact ALLOWED_REPOSITORIES allowlist. The user first requests a five-minute HMAC-signed, one-use approval token bound to user ID, task ID, repository, operation and branch name. Execution consumes the nonce in Durable Object storage before calling GitHub. Only branches under studio/ can be created, from the repository main ref. No file writes, commits, PR merges, protected-branch changes or production deployment are exposed. Requires a dedicated repository-scoped GITHUB_WRITE_TOKEN and APPROVAL_HMAC_SECRET (at least 32 characters); neither is configured. Controller execution additionally requires STUDIO_CONTROLLER_SECRET. The connected GitHub CI token remains contents: read. This is an approval-gated branch primitive, not yet an autonomous coding agent.

## Qwen inference and quota ledger

The Worker requires a Supabase-authenticated user, reserves a durable per-minute and per-day quota slot before inference, and records token counts only after the provider returns the exact Qwen model ID and numeric cost of zero. Limits are 20 requests/minute and 50/day for this Worker. Reservations are conservative: provider errors or unverifiable-cost responses still consume a slot. Qwen480 remains disabled. This ledger measures only calls through this Worker; it cannot reconcile requests made outside Studio on the same OpenRouter account or prove that the provider will never bill. Do not enable ALLOW_INFERENCE=true until the provider account's free-model restrictions and account-level quota are independently confirmed. Cloudflare Durable Object zero-cost availability is also unverified.
