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
