# Muse ↔ ChatGPT Bridge

Isolated coordination bridge for the two Muse accounts. This is a Jarvis research integration and must not modify Vincent or Rupaiyya services.

## Cloudflare resources
- Worker: `muse-chatgpt-bridge`
- Worker URL: `https://muse-chatgpt-bridge.shahnabeel9210.workers.dev`
- D1 database: `muse-chatgpt-bridge`
- D1 binding: `DB`

## Authentication
Configure these as **Worker Secrets** (never commit values):
- `MUSE1_TOKEN` — unique random bearer token for Muse Account 1.
- `MUSE2_TOKEN` — different unique random bearer token for Muse Account 2.

The Worker maps each token to a fixed account identity. Never let a request choose its own account identity.

## Muse API
All Muse requests use:
`Authorization: Bearer <account-specific-token>`

- `GET /health` — public health check.
- `GET /v1/tasks` — fetch pending tasks for the authenticated account.
- `POST /v1/tasks/{task_id}/ack` — acknowledge a task.
- `POST /v1/tasks/{task_id}/status` — JSON body `{"status":"completed"}` or `{"status":"failed"}`.
- `POST /v1/report` — JSON body with `task_id`, `status`, `message`, and optional `artifacts`.

Example report:
```json
{
  "task_id": "task-uuid",
  "status": "completed",
  "message": "Concise result and verification evidence.",
  "artifacts": []
}
```

## ChatGPT workflow
ChatGPT reads reports and queues tasks through the connected Cloudflare D1 API, not by exposing a ChatGPT token to Muse:
- Queue a task by inserting into `tasks` with a UUID, account, title, and instructions.
- Read reports from `reports`, always filtering by `account_1` or `account_2`.
- Never mix the two accounts' workstreams.

## Safety and operating rules
- No paid plan upgrades, paid compute, or new billable products.
- No changes to Vincent or Rupaiyya resources.
- No training, checkpoint modification, production changes, or deployment outside this isolated bridge without explicit owner approval.
- Do not store credentials, private keys, or sensitive personal data in reports.
- Muse must only poll and push reports if its platform supports authenticated custom HTTP requests. A WhatsApp "Connected" status alone does not prove webhook/API support.
- ChatGPT does not run continuously in the background. It reviews the inbox when the user asks and then queues follow-up tasks.
