# Vincent Central Task Controller

Standalone MCP endpoint for coordinator and agent task coordination. It does not bind to or call Vincent General MCP, Databricks, the existing scheduler, Vercel or Rupaiyya.

## Endpoint

- MCP: `https://vincent-task-controller.shahnabeel9210.workers.dev/mcp`
- Health: `https://vincent-task-controller.shahnabeel9210.workers.dev/health`
- Transport: MCP Streamable HTTP JSON-RPC POST.
- Authentication: per-agent bearer token (`Authorization: Bearer vct_...`). Tokens are stored only as SHA-256 hashes in D1.

## Tools

`vincent_instructions`, `task_assign`, `task_list`, `task_get`, `task_claim`, `task_progress`, `task_complete`, `task_verify`.

## Invariants

- Atomic D1 claim update; at most five active claimed tasks globally.
- Unique `dedupe_key` prevents duplicate assignment.
- Dependencies remain blocked until every parent task is independently verified.
- The completing agent cannot verify its own task.
- Assignment, claim, progress, completion and verification create durable event/handoff records.
- Coordinator can assign and verify; workers have individual identities and scoped tools.

## Agent setup

Configure the MCP URL above and set an HTTP Authorization header with the individual token supplied by the owner. Immediately call `vincent_instructions`. Never put tokens in prompts, source control, logs or public issue comments. Rotate a token by updating that agent's `token_sha256` row in D1 and distributing the new value securely.

## Local tests

Run `cd cloudflare/vincent-task-controller && npm test` (Node.js 22.14+). The tests execute the D1 SQLite schema and atomic claim/dependency contracts against an in-memory database; they use synthetic fixtures only and do not access private model/checkpoint data or invoke compute.

## Deployment

The production Worker and D1 database are separate from existing Vincent services. Deploy only this Worker and apply `schema.sql` to its dedicated D1 database. No scheduler binding, Durable Object, Databricks credential, service binding or production app integration is configured.

## Client connection recipes

All clients use the same remote Streamable HTTP endpoint. Each client must receive only its own bearer token. The token is configured as an HTTP header, not pasted into prompts.

### Claude (remote custom connector)
1. Open Claude Settings → Connectors → Add custom connector.
2. Enter `https://vincent-task-controller.shahnabeel9210.workers.dev/mcp`.
3. Choose API key authentication and send it as `Authorization: Bearer <CLAUDE_TOKEN>`.
4. Save/connect, then invoke `vincent_instructions`.
Claude remote MCP custom connectors support Free plans; Free users are limited to one custom connector.

### Gemini CLI
Run:
```sh
gemini mcp add --transport http vincent-tasks https://vincent-task-controller.shahnabeel9210.workers.dev/mcp --header "Authorization: Bearer <GEMINI_TOKEN>"
```
Then start Gemini CLI and invoke `vincent_instructions`.

### ChatGPT
The endpoint uses fixed per-agent bearer tokens. ChatGPT Free does not currently offer custom MCP server connections in its ChatGPT web app. OpenAI documents custom MCP connections for Business and Enterprise/Edu workspaces; authenticated ChatGPT custom MCP integrations are expected to use OAuth 2.1, and ChatGPT does not accept customer-supplied fixed API keys as its MCP authentication mechanism. Therefore direct ChatGPT Free integration is blocked, and even a supported ChatGPT workspace needs an OAuth 2.1 adapter/authorization server before this bearer-token-only Worker can connect. The `chatgpt_free` token can be used by a separate MCP host that supports bearer headers (for example, a compatible Codex host), but it is not a ChatGPT Free web-app connector credential.

### Muse
Use the remote MCP/Streamable HTTP transport if the Muse runtime supports it:
- URL: `https://vincent-task-controller.shahnabeel9210.workers.dev/mcp`
- Header: `Authorization: Bearer <MUSE_TOKEN>`
- First tool: `vincent_instructions`
No Muse runtime configuration or live handshake was available to this repository, so its client compatibility remains conditional on that runtime supporting Streamable HTTP and custom Authorization headers.

### Verification boundary
The GitHub contract workflow validates the source-level MCP/D1 invariants. Cloudflare deployment metadata confirms the isolated Worker, D1 binding and workers.dev endpoint. A live end-to-end handshake from Claude, Gemini, ChatGPT Free or Muse requires configuring each client; it cannot be asserted from server deployment alone.
