# Checkpoint OAuth authorization repair, 2026-12-25

## Verified implementation findings

The deployed Cloudflare Worker is `vincent-general-mcp`, version `e25953dd-14d1-46a7-9153-21c059b05f1b` at 100% traffic (deployment `284ba279-afce-4649-a58c-5a80b51e4d3d`, created 2026-12-24 13:25:14 UTC). Read-only inspection of the deployed bundle established:

1. `makeAuthenticator` validates the JWT signature, issuer, fixed subject, allowed client, audience, lifetime and requested `scope`. It does not authorize from an unverified claim.
2. `checkpointCallerStatus` checks the dedicated scope in `p.scope`, then calls the same authenticator for `vincent:checkpoint:read`. Separately, it sets `checkpoint_permission_in_token` only if the standard Auth0 `permissions[]` claim contains that string.
3. `checkpointConsent` gates on the verified `vincent:checkpoint:read` scope and the existing `vincent:execute` scope. It does not gate on `p.permissions`. It performs no file read.
4. The live MCP diagnostic returned `scope_verified=true`, `execute_scope_preserved=true`, and `file_access_attempted=false`. Capabilities reported `checkpoint_scope_in_token=true` and `checkpoint_permission_in_token=false`.
5. The deployed Worker bundle contains no Files API directory/file read implementation and no call site using `VINCENT_CHECKPOINT_EXPORT_CLIENT_ID` / `VINCENT_CHECKPOINT_EXPORT_CLIENT_SECRET`. Those bindings exist in Worker settings, but are currently unused by the deployed module set. The current MCP tool is an authorization-only diagnostic, not a checkpoint reader.

## Root cause

The immediate missing-claim cause is an Auth0 token-claim configuration/contract mismatch, not evidence of a Unity Catalog ACL failure. The access token carries the dedicated OAuth scope, which the Worker verifies, but it does not carry the separate standard Auth0 RBAC `permissions[]` projection. Auth0 documents that custom-API access tokens do not include `permissions` by default; the API's RBAC setting and **Add Permissions in the Access Token** control that claim. A scope grant and an RBAC permissions claim are distinct token fields.

The connected MCP diagnostics do not expose Auth0 API RBAC settings or grant type, and the Cloudflare Worker has no Auth0 Management API credential. Therefore this session cannot honestly assert whether RBAC is disabled, the Add Permissions toggle is off, or the owner identity lacks an assigned permission. No Auth0 setting was changed.

## Isolated implementation in this PR

- Added `cloudflare/worker-patches/checkpoint-authz.mjs`, a pure claim-projection helper. It distinguishes (a) the raw RBAC claim, (b) the dedicated OAuth scope, and (c) authorization after the existing cryptographic scope verifier succeeds.
- The helper never converts an unverified `scope` string into authorization. It requires the caller to pass the result of the Worker authenticator.
- Added five Node tests covering scope-only, invalid/unverified scope, permissions-only, both claims, and malformed claim types.
- Added a bounded read-only Files API adapter and an MCP tool handler pinned to the dedicated Volume. It uses the dedicated export service principal, requests the narrow `files:read` OAuth scope (not `all-apis`), uses GET only, rejects traversal/non-JSON paths, caps directory and manifest reads, hashes manifest bytes, and returns only whitelisted manifest metadata. Six mocked tests cover the Files API adapter and MCP authorization handler; no credentials or network reads are used in tests. The exact General Worker import/list/dispatch integration is documented separately in `cloudflare/worker-patches/GENERAL_WORKER_INTEGRATION.md`.
- This patch is not yet imported into the deployed Worker. Production Worker deployment is deliberately not performed in this branch.

## Actual checkpoint-read blocker

Even after the Auth0 permissions claim is corrected, actual checkpoint access is not yet implemented in the deployed General MCP Worker. The current `vincent_general_checkpoint_authorize` tool explicitly performs no file access. The dedicated export client bindings are present but unused. The read-only adapter and MCP tool handler are implemented and offline-tested, but the deployed Worker is not yet wired to them or exposing the tool. Follow the integration recipe and review it before deployment. It must be restricted to `/Volumes/workspace/default/vincent_checkpoint_sync`, use the dedicated service principal, never expose credentials, never write, and return only sanitized inventory/manifest integrity receipts.

The CPU research route remains independent: `research-cpu-v1` does not require the checkpoint permission claim. No Databricks job, checkpoint read/write, promotion, production deployment, or additional spend occurred.

## Auth0 configuration required before a fresh claim check

For the exact Auth0 API whose Identifier equals the MCP audience:
- Confirm RBAC is enabled.
- Enable **Add Permissions in the Access Token**.
- Confirm the API defines `vincent:checkpoint:read`.
- Confirm the authenticated owner identity has that permission through an assigned role/permission grant.
- Reauthorize the MCP client and verify a newly issued access token. Preserve `vincent:read` and `vincent:execute`; do not broaden other clients.

This is a new Auth0 authorization-server configuration, not a Databricks ACL grant or an MCP reconnection. It requires Auth0 dashboard/Management API access not available through the connected tools in this session.

## Databricks API scope and cost boundary

The adapter requests `files:read`, not `all-apis`. Databricks documents `:read` as allowing only GET/HEAD operations and states that token scopes do not replace the service principal's object privileges. The Files API documentation notes data-transfer charges may apply. The current adapter limits metadata reads to 1 MiB for the directory listing and 4 MiB per manifest, but production access remains disabled until the free-edition cost boundary is confirmed and the Worker deployment is explicitly approved.

## Authoritative references

- Auth0: a custom API access token omits the standard `permissions` claim by default unless RBAC and **Add Permissions in the Access Token** are configured: https://support.auth0.com/center/s/article/How-to-Add-the-Permissions-Claim-to-an-Access-Token
- Databricks: `:read` scope modifiers permit only GET/HEAD; scopes do not replace Unity Catalog object privileges: https://docs.databricks.com/aws/en/dev-tools/auth/scope-modifiers
- Databricks Files API: directory listing and file download are GET operations; the API documentation warns that data transfer charges may apply: https://docs.databricks.com/api/files/v2/file

## Test evidence

- Node test files: `tests/checkpoint-authz.test.mjs` (5 cases) and `tests/checkpoint-read-only.test.mjs` (6 cases). All 11 passed in GitHub Actions run `51722932943`.
- Production Worker unchanged; no live read access claim is made.
- Existing PR #107 native suite remains 65 passed at its previously verified source head; those results do not cover live checkpoint access.

## CPU notebook preparation status

Prepared `notebooks/research/cpu_checkpoint_read_probe.py` with owner review trailer digest `6197a83da726599ea1524d83814121101102db347d0e7f357187d7ae7a994194`. It fails closed unless the notebook's Databricks run-as identity is exactly `vincent-checkpoint-sync`; it lists only the dedicated Volume root, reads at most two small JSON manifest files, and never reads tensor payloads or writes. Review workflow run `51723532230` passed the exact immutable source digest check but failed at the existing frozen archive-integrity step because `Vincent_V9B_R1.zip` is not present in the public repository/branch. The archive check was not weakened or bypassed. No successful review receipt, CPU PREPARE, Databricks job, Volume read or matched native benchmark exists.
