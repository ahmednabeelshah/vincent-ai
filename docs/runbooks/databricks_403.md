# Databricks HTTP 403 across all models: diagnosis and fix

Status: the code fix is on branch `dev/quant-intelligence`. **Production (Vercel, `main`) is unchanged.**
No live Vercel or Databricks credential was available to the assistant, so the root cause in the
production environment has **not** been observed. It is the owner's job to run step 1.

## What changed in code
- `vincent/providers/databricks.py`:
  - Token normalization repairs whitespace, surrounding quotes, CR/LF and an accidental `Bearer `
    prefix pasted into the Vercel variable.
  - Host validation rejects the account console, `?o=` query strings, paths and `http://`.
  - OAuth M2M support (`DATABRICKS_CLIENT_ID` + `DATABRICKS_CLIENT_SECRET`) mints tokens, caches
    them, refreshes them early and refreshes once after a rejection. This removes PAT-expiry 403s.
  - Classification of 401/403 bodies: `invalid_token`, `token_expired`, `ip_blocked`,
    `tokens_disabled`, `workspace_feature_unavailable`, `endpoint_permission_denied`,
    `forbidden_unclassified`.
  - Authorization circuit breaker:
    - Provider-scope failures skip all Databricks models for 10 minutes. Endpoint-scope failures
      skip that endpoint for 30 minutes.
    - Unclassified 403s on 2 or more endpoints escalate to provider scope.
    - A success clears the breaker.
- `orchestrator.py`:
  - Routing skips denied providers and endpoints with no network round trip, so the request falls
    through to already-configured fallbacks (Gemini, OpenRouter free models).
  - When every provider is denied, the error names the reason instead of returning a generic 502.
  - No new paid provider is added.
- `GET /api/diagnostics/providers[?probe=true]`:
  - Requires `VINCENT_API_KEY`; refused in anonymous mode.
  - Probe mode uses free management GETs only and never invokes a model.
  - Output contains credential fingerprints only. Principal names are hashed and response
    excerpts are redacted.
- `scripts/provider_diagnostics.py`: the same diagnostics as a CLI for the owner.
  - `--invoke` needs `--allow-paid-inference`.
- Tests: `tests/test_provider_auth.py`, run against a local fake Databricks server.

## 1. Owner: diagnose production (values never leave your machine)
```bash
vercel env pull .env.vercel.production --environment=production
python scripts/provider_diagnostics.py --env-file .env.vercel.production           # static, no network
python scripts/provider_diagnostics.py --env-file .env.vercel.production --probe   # free GETs
rm .env.vercel.production
```
Read `verdict.status` and `verdict.reason`:

| verdict / reason | Meaning | Fix |
|---|---|---|
| `misconfigured` + `host_invalid` | `DATABRICKS_HOST` is not the bare workspace origin | Set it to `https://<workspace>.cloud.databricks.com` with no path or `?o=` |
| `token_*` findings | Copy/paste defect in the Vercel variable | Re-enter the value with no quotes or newline |
| `credential_rejected` / `invalid_token` | Token revoked, wrong, or from another workspace than the host | New PAT from **this** workspace, or OAuth M2M |
| `credential_rejected` / `token_expired` | PAT lifetime ended | New PAT, or OAuth M2M (refreshes automatically) |
| `credential_rejected` / `ip_blocked` | Workspace IP access list blocks Vercel egress | Allow Vercel egress (static IPs / Secure Compute) or exempt this token |
| `tokens_disabled` | Admin disabled PATs for this user | Admin grants token usage, or use a service principal |
| `all_endpoints_denied` | Token is fine but lacks access | Grant **CAN QUERY** on each serving endpoint, check FMAPI region availability |
| `partial` | Some endpoints are denied or retired | Grant per endpoint, or update `REGISTRY` ids |

If the identity check passes locally but production still gets 403, the likely cause is an IP
access list: Vercel's IP differs from yours. After deploying this branch to a **Preview**
environment, call `GET /api/diagnostics/providers?probe=true` with the API key from Vercel itself.

## 2. Recommended durable credential
Create a service principal and grant it CAN QUERY on the endpoints. Then set
`DATABRICKS_CLIENT_ID` and `DATABRICKS_CLIENT_SECRET` in Vercel; they take precedence over
`DATABRICKS_TOKEN`.

## 3. Validate before production
1. Deploy the branch as a Vercel **Preview**.
2. Run the probe through the preview endpoint.
3. Run one chat request.
4. Check `routing.authorization_breaker` is empty.

Only then should the change be merged to production; that merge needs the owner's approval.
Pay-per-token invocation checks (`--invoke --allow-paid-inference`) need owner authorization.
