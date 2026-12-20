# External integrations and activation gates

## Supabase

The connected account currently exposes one active project named **Rupaiyya**. This Studio must not reuse or modify it. The migration under `supabase/migrations/` is prepared for a separate, dedicated project only. It creates owner-scoped tables and enables RLS. No project was created and no migration was applied.

## Cloudflare

The Worker is isolated as `vincent-qwen-studio-api`. The manual Wrangler workflow requires:
- GitHub Actions variable `CF_ZERO_COST_CONFIRMED=true`, set only after the Cloudflare free-plan and resource conditions are verified.
- Actions secrets `CF_API_TOKEN` and `CF_ACCOUNT_ID`.
- A narrowly scoped token for Worker Scripts edit on the intended account.
- A separate Worker secret `OPENROUTER_API_KEY`; never put it in GitHub source or browser variables.

The current Cloudflare connector cannot read subscription/billing plan because the connector scope request is not allowed. No deployment was performed.

## Google Drive

No Drive connector/OAuth client is configured in this implementation. Do not request broad Drive access or upload private checkpoints. Future integration should use the minimum file permissions and only an explicitly selected Studio folder.

## GitHub repository operations

Current CI is read-only (`contents: read`). No repository-write token, PR creation, branch mutation, or autonomous commit capability is enabled in the app. Future write operations must use a dedicated fine-grained token, explicit repository allowlist, isolated branches, and human approval before PR or protected-branch changes.

## Qwen inference

The Worker uses the exact Qwen free model ID only. Qwen480 remains disabled. Inference is disabled unless the operator explicitly sets `ALLOW_INFERENCE=true`; do not enable it until authentication and quota controls are implemented. Provider response cost must be explicitly numeric zero; unknown cost is rejected. This response check is not a substitute for an upstream free-model guarantee, so inference remains unconfigured until provider/account controls and access are verified.
