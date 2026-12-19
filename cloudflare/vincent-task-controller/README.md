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

Run `node --test cloudflare/vincent-task-controller/test/*.test.js`. The tests use synthetic fixtures only; they do not access private model/checkpoint data or invoke compute.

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
The remote endpoint is compatible with MCP Streamable HTTP and bearer authentication. However, the current ChatGPT custom MCP connector feature is documented for Business and Enterprise/Edu workspaces, not ChatGPT Free. On a supported workspace, add a custom MCP server at the URL above and configure bearer authentication using the Free ChatGPT agent's token. For a Free ChatGPT account, direct in-product custom-MCP connection is unavailable; use an MCP-capable Codex/host client or a supported ChatGPT workspace instead. Do not share the coordinator token with the ChatGPT worker identity.

### Muse
Use the remote MCP/Streamable HTTP transport if the Muse runtime supports it:
- URL: `https://vincent-task-controller.shahnabeel9210.workers.dev/mcp`
- Header: `Authorization: Bearer <MUSE_TOKEN>`
- First tool: `vincent_instructions`
No Muse runtime configuration or live handshake was available to this repository, so its client compatibility remains conditional on that runtime supporting Streamable HTTP and custom Authorization headers.

### Verification boundary
The GitHub contract workflow validates the source-level MCP/D1 invariants. Cloudflare deployment metadata confirms the isolated Worker, D1 binding and workers.dev endpoint. A live end-to-end handshake from Claude, Gemini, ChatGPT Free or Muse requires configuring each client; it cannot be asserted from server deployment alone.
