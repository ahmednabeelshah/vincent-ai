# OpenCode v2.6.7 OAuth repair, staged 2026-12-22 IST

Status: Infrastructure deployed and verified; phone-side OpenCode authentication pending. Historical sections below describe earlier staging before deployment. Do not deploy the archived branch bundle. The live deployment 5397d509-6570-43a5-a9a9-bdd275cb4799 (version 2fe4f709-c1e2-408f-a8dd-cd7130b43921) is 100% and differs from the archive at ceabe33ab0476799ee2e44ac07c0973ce89f9680. It must be re-read just before any deployment; preserve every current module, binding, trigger, secret, existing client and settings. Production unchanged. Current connector probe verified Databricks OAuth and secondary run read, with scoped active inventory 1 (not global). No compute was started. Existing Claude CPU campaign untouched.

## 2026-12-23 IST: deployed and verified infrastructure; phone OAuth pending

- Owner created the grant; Auth0 dashboard confirmed exactly **1/3 user-delegated permissions**, selected `vincent:read`; `vincent:execute` and `vincent:checkpoint:read` not selected, client and anonymous both 0/3. First-party Native client with exact localhost redirect; authorization code only (implicit and refresh grant disabled), public client authentication None, OIDC conformant, tenant Resource Parameter Compatibility Profile enabled and DCR remains disabled. No existing app or tenant policy changed.
- Deployment-matched four-anchor delta: `scripts/patch_live_opencode_worker.mjs` at 30accb0b765dd17f5454e7252d10d122d32fc4ad. Actual pre/post module SHA-256 d28b07b541bf7a96127a767b5040dfd82627d07911c23c3368cda881626ab34b / 5b11a62cbdad60cd5fb1deaa9afefc15e06c73df3bb94a9061cf75f034f80e27. Local tests 3/3 passed on the exact patched module. First upload preflight stopped harmlessly on extra local heredoc newline; corrected byte pin, repeated tests, then uploaded.
- Cloudflare version 137, 69dafa95-6260-46d9-bd3c-41ab80af5918, deployment 402f949d-d75f-41a5-9213-676f50d350a6, 100%. Verified 41 live modules with exactly general-worker.mjs changed; 54 prior binding records identical, 1 dedicated client binding added (secret values inherited, not read), runtime and named handler records identical. Rollback version 136, 2fe4f709-c1e2-408f-a8dd-cd7130b43921. Existing ChatGPT Vincent MCP connection probe returned databricks_oauth_verified=true, secondary_run_read_verified=true; visible active inventory 1, not globally attested. No job submitted, stopped, or modified by this repair. Claude live client independent re-login not exercised; its ID, authentication route and config stayed unchanged.
- OpenCode phone-side authorization, tool discovery and authenticated probe remain to be completed by owner in Debian, using the commands below. No bearer tokens or authorization codes should be sent in chat. Public client ID may be copied from Auth0 native client dashboard. This is infrastructure verification, NOT a claim of end-to-end OpenCode success.

## Subsequent authenticated Auth0 dashboard update

Owner completed secure GitHub sign-in. Created first-party Native application **Vincent OpenCode** without payment, and saved exact loopback callback http://127.0.0.1:19876/callback; non-verifiable callback user confirmation remains enabled. Existing applications unchanged. New app shows 0/3 user-delegated, 0/3 client, 0/3 anonymous permissions on Vincent General MCP. Grant Access control was blocked by action risk review before selection; clicking the read chip while grant disabled did not change state. Do not grant all or use machine/anonymous access. Need explicitly verify only vincent:read selected before saving; check public token-endpoint auth method, auth code PKCE, owner connection and audience compatibility. Public client ID is available in the dashboard, not a secret; intentionally not recorded publicly. No production Worker change, no OAuth verification yet. The previous signed-out/new-client blocker below is superseded by this update. Auth0 development trial shows 7 days remaining; no paid upgrade was made; verify free-tier feature continuity.

## Implementation and tests
- Source-only optional AUTH0_OPENCODE_CLIENT_ID, distinct from the two existing clients. Same signature/JWKS, issuer, caller subject, audience, lifetime and read-scope checks. New client cannot use execute/checkpoint scopes even if present in signed token; early MCP gate exposes only connection probe and denies all other calls, including cached tool names. Unset or malformed/duplicate binding grants no new access.
- On exact repository source commit 0c5fd2c8becd3d8a5ae09a03d13f005b77aac235, Node 24 local test `node --import ./node-cloudflare.test-helper.js --test opencode-oauth.test.mjs`: 3 passed, 0 failed. Real RSA signatures, mocked JWKS and Databricks probe, legacy discovery comparison, invalid caller/audience/scope/expiry rejection. NOT a live OpenCode test.
- Apply **only the reviewed delta** to current immutable deployment-matched source, not the full archived worker. Verify byte match, run existing full MCP suite and new tests, then deploy a single preserved-module version with rollback to current version. Verify existing ChatGPT and Claude clients and the dedicated OpenCode flow. Do not disable security or enable DCR.

## Auth0 owner step
Auth0 dashboard was signed out. Create a separate Native/public application named Vincent OpenCode, token endpoint auth method None, authorization code + S256 PKCE only (refresh only if required); exact allowed callback `http://127.0.0.1:19876/callback`. Enable only the owner authentication connection, retain API RBAC and existing owner subject; no new privileged grants. Verify existing Auth0 resource parameter compatibility for the exact MCP API audience, do not change tenant-wide settings blindly. No client secret. The client ID is public but keep it in local config and Worker binding instead of publishing credentials. Do not change existing clients. After provisioning, record only the public client ID privately for deployment.

## Termux Debian commands (only AFTER client provisioning and tested Worker admission)
From the cloned Vincent repository, after deployment verification, run:
```sh
git fetch origin infra/opencode-oauth-pkce-20261222
git show FETCH_HEAD:scripts/configure_opencode_v2.py | python3 -
opencode mcp logout vincent
opencode mcp auth vincent
opencode mcp list
```
Helper prompts for the public ID, updates only the existing Vincent server, makes a private backup and fails closed for non-JSON/ambiguous config. If it stops, manually apply the snippet below; don't overwrite the whole configuration.

Use the v2 schema (snake_case keys, mcp.servers), as documented in https://opencode.ai/docs/mcp-servers/. Edit the existing global config without overwriting other settings. In the existing `mcp.servers.vincent` object add:
```json
"oauth": {
  "client_id": "DEDICATED_PUBLIC_CLIENT_ID",
  "scope": "vincent:read",
  "callback_port": 19876,
  "redirect_uri": "http://127.0.0.1:19876/callback"
}
```
```sh
opencode mcp logout vincent
opencode mcp auth vincent
opencode mcp list
```
Authenticate in Android browser; paste loopback callback URL only into OpenCode's prompt if browser cannot reach it. Never share the callback code or access token in chat. Request only `vincent_general_connection_probe` after successful discovery and verify both read results true. No execution tool tests against production.

References: https://opencode.ai/docs/mcp-servers/ ; https://auth0.com/docs/get-started/authentication-and-authorization-flow/authorization-code-flow-with-pkce ; https://support.auth0.com/center/s/article/mcp-audience-error-with-auth0 .
