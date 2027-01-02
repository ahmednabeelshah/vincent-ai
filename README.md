# Vincent

Standalone, zero-cost AI platform: task-aware model orchestrator, stateless FastAPI backend for Vercel, built-in web chat, and a Chrome extension.

> **Security change:** the API is now **fail-closed**. Without `VINCENT_API_KEY` every authenticated endpoint returns 503 unless
> `VINCENT_ALLOW_ANONYMOUS=1` is set (local dev only). Failed-key attempts are throttled (10/min/client). Set `VINCENT_API_KEY` in Vercel
> and enter it in the web UI/extension settings, or the existing deployment will stop answering.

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

## Self-training (background job)
`scripts/self_train.py` generates hard engineering prompts (`gpt_120b`, fallbacks `gemini_pro`, `or_r1`), solves each with the
frontier pipeline, keeps only solutions that are non-degraded, auditor-`PASS`ed and stub-free, and saves them to the
experience memory (Upstash when `UPSTASH_REDIS_REST_URL`/`TOKEN` are set) and to `data/self_train_dataset.jsonl` (ShareGPT).
```bash
python scripts/self_train.py --count 10 --topic "async orderbook engines"
```
Works from a GitHub Actions step or a Databricks notebook (`%sh`) as long as the provider env vars are set. Export everything
for LoRA with `GET /api/training-data?format=sharegpt` (needs `VINCENT_API_KEY`).


## Vincent intelligence stack (v0.2)
Everything below lives in `vincent/` (the Vercel orchestrator/API/frontend are unchanged except the auth fix and token-usage accounting).

| Area | Where | Docs |
|---|---|---|
| Objective verifiers (math, code sandbox, IFEval-style, factual, hallucination) | `vincent/verifiers.py` | `docs/CONCEPTS.md` §1 |
| Evaluation lab (suites, CIs, regression gate, ablation, routing/expert metrics) | `vincent/evalab/` | §2 |
| Dataset factory (dedupe, decontamination, scoring, synthetic, resumable) | `vincent/datafactory/` | §3 |
| Engine (trainable router, adaptive test-time compute, calibration, tools, memory/RAG) | `vincent/engine/` | §4-6 |
| Training (SFT, LoRA/QLoRA, KD, DML, DPO, GRPO/RLVR, rejection sampling, merging, MoE, curriculum, HPO, estimator) | `vincent/training/` | §7-14 |
| Standalone OpenAI-compatible API (own weights, streaming, versions, `reasoning_effort`) | `vincent/serve/` | §15 |
| Databricks notebooks (dry-run by default) | `notebooks/`, `configs/` | `docs/PLAN_7DAY_VINCENT1.md` |
| License gate (fail-closed) | `licenses.yaml`, `vincent/licensing.py` | |

```bash
pip install -r requirements.txt torch transformers peft pyyaml sympy httpx pytest
pytest tests -q                                   # 170 tests, CPU only
python experiments/cpu_experiments.py             # real tiny-model training experiments -> docs/results/cpu_experiments.json
python scripts/train.py sft --config configs/sft_qwen3_32b_qlora.yaml        # DRY RUN: license + GPU memory/time plan
uvicorn vincent.serve.app:app_from_env --factory --port 8080                 # standalone API (needs models.yaml, VINCENT_API_KEY)
```
Results and their limits: `docs/RESULTS.md`. Estimates: `docs/GPU_ESTIMATES.md`. Audit: `docs/00_AUDIT_AND_PLAN.md`.

## Jarvis User-Specific Parameter Adaptation (Basis)

Owner direction, 2027-01-02: Jarvis should become user-specific within the same 27B parameter budget. Parameters that are not useful for the owner should be identified, pruned or repurposed, and replaced with useful owner-specific parameters through training, so total size does not grow.

Jarvis should eventually do this itself: observe its own mistakes, corrections, rewards and remarks, decide what to keep, forget or relearn, and update only the useful parts. This is the basis for future work. It is a direction, not yet implemented or validated. Harness, memory (DRMB), checker and verified evaluation come first; no training or parameter change without owner approval and measured tests.

