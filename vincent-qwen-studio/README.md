# Vincent Qwen Coding Studio

Isolated Next.js static PWA plus a separate Cloudflare Worker API. This project is under `vincent-qwen-studio/`; it does not alter Vincent Native, Rupaiyya, existing Workers, production aliases, or the root deployment configuration.

## Current implementation boundary

- Qwen-only model allowlist; generic routers and non-Qwen fallback are rejected.
- `qwen/qwen3-coder:free` is the only enabled inference model.
- Qwen3-Coder-480B candidate is deliberately disabled pending exact live model-ID, access, and zero-cost verification.
- Every upstream response must identify the exact requested model and provide explicit numeric zero-cost metadata; absent cost metadata fails closed.
- Inference is disabled by default and requires explicit Worker variable `ALLOW_INFERENCE=true`; do not enable it before authentication and quota controls exist.
- API key exists only as Worker secret `OPENROUTER_API_KEY`; never put it in browser code or Git.
- No paid fallback, trial, billing activation, GPU, or paid compute.
- Autonomous GitHub writes, persistent queue, Supabase auth/storage, and Drive integration are not enabled in this foundation.

## Local development

```sh
npm install
npm test
npm run dev
```

In another terminal, run the Worker locally with an OpenRouter key supplied through a local, untracked Wrangler secret. Do not use a production key in local logs. Configure `NEXT_PUBLIC_VINCENT_API_URL` for the browser API origin.

## Cloudflare deployment preparation

Worker name is fixed to `vincent-qwen-studio-api`; no existing Worker is updated. The static frontend has a separate isolated Pages project name, `vincent-qwen-studio`. Both Wrangler workflows are manual only and require repository variable `CF_ZERO_COST_CONFIRMED=true` plus Actions secrets `CF_API_TOKEN` and `CF_ACCOUNT_ID`. Use a scoped token limited to this account and Workers/Pages deployment. Set `OPENROUTER_API_KEY` separately as a Worker secret only after reviewing the free-provider contract. Deployment is not authorized until Cloudflare free-plan cost conditions are verified. Never grant billing-write permissions.

## Verification caveat

The OpenRouter API can change response usage fields. This implementation intentionally rejects responses where zero cost cannot be proven. No inference success or free availability is claimed by offline tests.
