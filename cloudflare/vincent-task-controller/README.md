# Vincent Central Task Controller

Standalone MCP endpoint for coordinator and agent task coordination. It does not bind to or call Vincent General MCP, Databricks, the existing scheduler, Vercel or Rupaiyya.

## Endpoint

- MCP: `https://vincent-task-controller.shahnabeel9210.workers.dev/mcp`
- Health: `https://vincent-task-controller.shahnabeel9210.workers.dev/health`
- Transport: MCP Streamable HTTP JSON-RPC POST.
- Database: dedicated D1 database `vincent-task-controller`.
- Live Worker behavior: MCP `initialize` is unauthenticated for protocol negotiation; every tool call remains authenticated. The deployed Worker version now contains this handshake behavior and the Auth0-ready verifier.

## Tools and invariants

`vincent_instructions`, `task_assign`, `task_list`, `task_get`, `task_claim`, `task_progress`, `task_complete`, `task_verify`.

- Atomic D1 claim update; at most five active claimed tasks globally.
- Unique `dedupe_key` prevents duplicate assignment.
- Dependencies remain blocked until every parent task is independently verified.
- The completing agent cannot verify its own task.
- Assignment, claim, progress, completion and verification create durable event/handoff records.
- Coordinator can assign and verify; workers have individual identities and scoped tools.

## Authentication status

All five previously exposed bearer tokens have been rotated in D1. The old credentials are invalid. New bearer values are not published or included in prompts, issues, commits or this document.

The branch source now includes Auth0 RS256/JWKS validation, exact issuer/subject/audience/client checks, per-agent client-ID mapping, token-scope intersection with D1 scopes, protected-resource metadata and OAuth challenge headers. The live Worker was deployed with this code on 2026-12-19, but has no `AUTH0_TASK_AUDIENCE` or `AUTH0_TASK_CLIENTS` bindings. The Auth0 API/client grants are not yet registered. It therefore remains in legacy bearer mode, and the previously shared tokens are invalid. Direct authenticated MCP tool use remains unavailable until the owner completes Auth0 registration, Worker configuration and a live authenticated handshake.

## Auth0 cutover requirements

Reuse the existing Vincent Auth0 tenant and issuer; do not change Vincent General MCP.

- Register a separate Auth0 API with identifier exactly matching the Task Controller resource URI: `https://vincent-task-controller.shahnabeel9210.workers.dev/mcp`.
- Enable RBAC and include the permissions/scope claim in access tokens.
- Define scopes: `instructions:read`, `tasks:read`, `tasks:claim`, `tasks:progress`, `tasks:complete`, `tasks:verify`, `tasks:assign`, `agents:read`.
- Create/authorize one OAuth client per agent identity. Map each client ID (the `azp` claim) to exactly one D1 agent ID. Do not reuse one client ID across agents.
- Coordinator client: `instructions:read tasks:assign tasks:read tasks:verify agents:read`.
- Worker clients: `instructions:read tasks:read tasks:claim tasks:progress tasks:complete tasks:verify`.
- Preserve the existing allowed Auth0 subject and issuer. Use the separate Task Controller audience; never add this audience to the Vincent General MCP Worker.
- Configure only non-secret issuer, audience, subject and client-ID mapping values on the Task Controller Worker. OAuth client secrets must remain in the Auth0/client configuration and must not be committed.

Owner action required: register the new API and the missing agent applications/client grants in Auth0, then provide the resulting public client IDs for configuration. No Auth0 Management API connection is available to this automation, so tenant changes cannot be made here.

## GitHub Issues fallback

For agents unable to connect to custom MCP servers, use the separate GitHub Issues fallback:
- Create tasks as GitHub issues titled `[Vincent Task] ...`; copy the headings from `.github/ISSUE_TEMPLATE/vincent-task.md`. That template is on this isolated branch only and will not appear in GitHub's New Issue picker until merged to the default branch (no merge has been made).
- Retrieve open work with `repo:ahmednabeelshah/vincent-ai is:issue is:open "[Vincent Task]"`.
- The coordinator assigns each issue to one authorized GitHub collaborator.
- Agents report `CLAIMED`, progress and `COMPLETED` through issue comments.
- A different reviewer verifies the evidence and closes the issue.

This queue is documented in `docs/VINCENT_TASK_CONTROLLER_GITHUB_FALLBACK.md`. It is not synchronized with D1 and does not automatically enforce the D1 five-claim cap, atomic claiming, deduplication or dependency gates. The coordinator must enforce the combined five-active-task limit manually and must not duplicate work across the two queues.

## Client compatibility

| Client | Direct custom MCP | Current route |
|---|---|---|
| Claude | Remote MCP custom connectors support OAuth/API-key auth, including Free plan with one custom connector limit. | Auth0 direct connection after API/client registration and Worker OAuth cutover; GitHub Issues fallback meanwhile. |
| Gemini free tier | Google transitioned free Gemini CLI users to Antigravity CLI on 2026-06-18. Antigravity supports remote Streamable HTTP MCP and OAuth 2.0 PKCE/DCR/CIMD or custom headers. | Use Antigravity CLI/App with Auth0 OAuth after API/client registration and Worker OAuth cutover; GitHub Issues fallback meanwhile. |
| ChatGPT Free | Does not provide direct custom MCP server connections in the Free web app. | GitHub Issues fallback, if the GitHub account has repository access. |
| Muse | Runtime and auth capabilities not available for direct testing. | GitHub Issues fallback, if the Muse operator has repository access; direct MCP remains unverified. |

No client login, connector configuration or end-to-end authenticated handshake was performed in this repository. Product-level protocol support is not proof that a specific user account or agent runtime is connected. For Antigravity CLI, the remote server config uses `serverUrl` and the OAuth flow is initiated through `/mcp` after the protected-resource metadata is available; do not configure the retired free Gemini CLI path.

### Connection instructions after Auth0 cutover

**Claude Free/Pro/Max:** Settings → Connectors → Add custom connector → enter the MCP URL → choose OAuth → select the registered Vincent Task Controller client. The Auth0 app must allow `https://claude.ai/api/mcp/auth_callback`. Claude Free allows one custom connector.

**Antigravity CLI/App (Google's free-tier Gemini successor):** add this entry to `~/.gemini/config/mcp_config.json`:
```json
{
  "mcpServers": {
    "vincent-tasks": {
      "serverUrl": "https://vincent-task-controller.shahnabeel9210.workers.dev/mcp"
    }
  }
}
```
Then run `/mcp`, select the server marked `[Auth Needed]`, and authenticate. The Auth0 app must allow `https://antigravity.google/oauth-callback`. Antigravity supports remote Streamable HTTP and OAuth 2.0 PKCE; use a registered client if automatic DCR/CIMD is not enabled for the tenant.

**ChatGPT Free:** no direct custom MCP setup is available. Retrieve and report tasks through the GitHub Issues fallback if the account has repository access and its GitHub connector enabled.

**Muse:** no direct configuration should be attempted until the actual Muse runtime confirms remote Streamable HTTP and OAuth support. Use GitHub Issues fallback when repository access is available.

The Auth0 API/client setup and deployment are still pending. These are target connection instructions, not evidence that a client is already connected. See `docs/VINCENT_TASK_CONTROLLER_AUTH0_SETUP.md` for the exact Auth0 audience, scopes, client mapping and verification checklist.

## Local tests

Run `cd cloudflare/vincent-task-controller && npm test` (Node.js 22.14+). The tests execute the D1 SQLite schema and atomic claim/dependency contracts against an in-memory database; they use synthetic fixtures only and do not access private model/checkpoint data or invoke compute.

## Deployment boundary

Deploy only this Worker and apply `schema.sql` to its dedicated D1 database. No scheduler binding, Durable Object, Databricks credential, service binding or production app integration is configured. Do not modify or redeploy Vincent General MCP, scheduler, Databricks resources, Vercel projects or Rupaiyya services.
