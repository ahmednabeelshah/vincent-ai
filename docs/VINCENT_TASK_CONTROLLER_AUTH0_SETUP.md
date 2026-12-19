# Vincent Task Controller — Auth0 cutover

This setup reuses the existing Vincent Auth0 tenant and identity, but creates a separate Task Controller resource server. It must not modify Vincent General MCP.

## 1. Register the API

In the existing Auth0 tenant, create a Custom API:

- Name: `Vincent Task Controller`
- Identifier (audience): `https://vincent-task-controller.shahnabeel9210.workers.dev/mcp`
- Signing algorithm: RS256
- Enable RBAC.
- Enable **Add Permissions in the Access Token**.
- Ensure issued access tokens include the requested scopes in the standard `scope` claim. The Worker checks `scope` and independently intersects it with the D1 agent's allowed scopes.

Add these permissions:

```text
instructions:read
tasks:read
tasks:claim
tasks:progress
tasks:complete
tasks:verify
tasks:assign
agents:read
```

## 2. Create separate OAuth clients

Create one Auth0 application/client per agent identity. Do not reuse one client ID for multiple agents; the Worker maps the token's `azp` (or `client_id`) to exactly one D1 identity.

| Agent | Auth0 client mapping | Allowed scopes |
|---|---|---|
| coordinator | `<COORDINATOR_CLIENT_ID>` → `coordinator` | `instructions:read tasks:assign tasks:read tasks:verify agents:read` |
| claude | `<CLAUDE_CLIENT_ID>` → `claude` | `instructions:read tasks:read tasks:claim tasks:progress tasks:complete tasks:verify` |
| gemini | `<ANTIGRAVITY_CLIENT_ID>` → `gemini` | `instructions:read tasks:read tasks:claim tasks:progress tasks:complete tasks:verify` |
| muse | `<MUSE_CLIENT_ID>` → `muse` | `instructions:read tasks:read tasks:claim tasks:progress tasks:complete tasks:verify` |

ChatGPT Free does not support a direct custom MCP server connection, so `chatgpt_free` uses the GitHub Issues fallback. If a future eligible ChatGPT Business or Enterprise/Edu workspace is used, register a separate client for that connector and add its client ID to the map; use the callback URI shown by ChatGPT during setup rather than guessing one.

For Claude, register `https://claude.ai/api/mcp/auth_callback` as an allowed callback URI. For Antigravity, register `https://antigravity.google/oauth-callback`. Configure refresh-token/offline access where the client requires long-lived connectivity. Do not put client secrets in this repository.

## 3. Configure the isolated Worker

Set these non-secret variables only on `vincent-task-controller`:

- `AUTH0_TASK_AUDIENCE`: the API Identifier above.
- `AUTH0_TASK_CLIENTS`: JSON object mapping each public OAuth client ID to exactly one agent ID, e.g. `{"<COORDINATOR_CLIENT_ID>":"coordinator","<CLAUDE_CLIENT_ID>":"claude","<ANTIGRAVITY_CLIENT_ID>":"gemini","<MUSE_CLIENT_ID>":"muse"}`.
- Reuse the existing `AUTH0_ISSUER` and `AUTH0_ALLOWED_SUB` values from Vincent General MCP. Do not edit those values on Vincent General MCP; configure equivalent bindings on the Task Controller only.

The branch implementation verifies RS256 signatures against the issuer's JWKS, then checks issuer, subject, exact audience, client identity, token lifetime and scopes. When either Task Controller Auth0 setting is present, the Worker rejects legacy `vct_` bearer credentials.

The Worker exposes `/.well-known/oauth-protected-resource` and a `WWW-Authenticate` resource-metadata challenge for OAuth-capable clients. Its metadata resource must equal the API audience exactly.

## 4. Verify before enabling clients

1. Deploy only the Task Controller Worker from the reviewed branch after Auth0 API/client setup is complete.
2. Confirm the protected-resource metadata returns the exact audience, issuer and supported scopes.
3. Verify an Auth0 token for each client: correct `iss`, `sub`, `aud`, `azp`, expiry and scope.
4. Verify each client sees only its D1 identity's tools.
5. Verify wrong audience, wrong subject, wrong client, missing scope, expired token and legacy bearer credentials are rejected.
6. Run the external HTTPS health and MCP initialize smoke workflow, then test one authenticated read-only `vincent_instructions` call per client.
7. Do not enable task assignment or mutation testing until each client passes the read-only test.

## Owner-side blocker

No Auth0 Management API connection is available in this environment. The API, permissions, applications and client grants above cannot be created from the Cloudflare/GitHub connections alone. The Task Controller source is prepared, but the Auth0 cutover and live client compatibility remain unverified until an authorized owner completes this setup.
