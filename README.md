# Vincent

Standalone, zero-cost AI platform: task-aware model orchestrator, stateless FastAPI backend for Vercel, built-in web chat, and a Chrome extension.

## Deploy (Vercel)
1. Import the repo into Vercel (it uses `@vercel/python` via `vercel.json`).
2. Set env vars: `DATABRICKS_HOST`, `DATABRICKS_TOKEN`; optional `GEMINI_API_KEY`, `OPENROUTER_API_KEY`, `VINCENT_API_KEY`.
3. Open your URL for the web app.

## API
- `GET /health`, `GET /api/models`
- `POST /api/chat` `{message, history[], model:"auto"|id, exclude_models[], verify}`
- `POST /v1/chat/completions` (OpenAI-compatible), `GET /v1/models`
- Auth (only when `VINCENT_API_KEY` is set): `X-Vincent-Key: <key>` or `Authorization: Bearer <key>`.

The client sends the full `history` each call, so memory works across models on stateless serverless.

## Chrome extension
`chrome://extensions` → Developer mode → Load unpacked → `chrome-extension/`. Click ⚙, enter your Vercel URL (and key). Works as popup or side panel.

## Tests
```bash
pip install -r requirements.txt httpx pytest && pytest tests
```
