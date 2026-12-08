# Standalone Vincent: own weights end to end, and the real-model evaluation harness

Status 2026-12-08. Everything below runs on CPU and offline: no downloads, no GPU, no paid API calls.

## What is real and what is pending

| Step | Status | Evidence |
|---|---|---|
| Train Vincent's own weights | **Real, toy scale.** A TinyLM (byte-level decoder, about 0.3M parameters) is trained on CPU for 600 steps (about 15 s) on 2-operand addition. | `scripts/vincent_standalone.py demo` |
| Checkpoint with manifest/hash | **Real.** `weights.pt` plus `manifest.json` (SHA-256 per file, config, training metadata, training-data hash). The registry pins the manifest's own SHA-256. Loading re-hashes every file and refuses a tampered, missing or unlisted weight file. Weights load with `weights_only=True`. | `vincent/training/checkpoint.py`, `tests/test_standalone.py` |
| Register in `serve/registry` | **Real.** New `tinylm` backend, which requires `manifest_sha256`. `transformers` versions accept an optional `manifest_sha256`, verified before loading. `upstream` keys can come from `api_key_env`. | `vincent/serve/registry.py` |
| Serve through `vincent/serve/app` | **Real.** uvicorn runs on localhost and serves chat completions and SSE streaming, with fail-closed auth (401 without a key). Opt-in per-key chat quotas (`VINCENT_CHAT_QUOTAS=1`) reserve the worst case before generation and answer 429 when it would exceed the quota. `/v1/agent/runs` runs on a one-file git workspace with an operator contract, and `/v1/agent/usage` reports usage. | demo `serve` block; `test_chat_quotas_opt_in` |
| Evaluate via realeval against the local endpoint | **Real.** The model is evaluated over HTTP on a custom held-out addition suite and on the math, logic and long-context suites. Results are recorded in resultsdb. | demo `eval` block |
| HF/transformers path | **Path verified on a tiny random local Llama** with a locally trained BPE tokenizer. A PEFT LoRA adapter is merged on CPU and saved as safetensors with a manifest, then served through `TransformersBackend` behind the same API. The test checks that only the LoRA-targeted weights changed and that tampering is refused. vLLM commands (merged checkpoint, or base plus `--enable-lora`) and the matching `upstream` registry entry are generated but **not launched**. | `hf-demo`, `test_hf_lora_merge_manifest_and_serve` |
| GPU training of the 32B model (Qwen3-32B base, staged recipe) | **Pending.** Needs a GPU cluster, licence `verified_on` filled in by a human, and owner authorisation. See `configs/staged_recipe_qwen3_32b.yaml` (`launchable: false`). | none yet |
| Real served-model results (hosted providers or local vLLM) | **Pending owner authorisation.** The harness is ready but has not been run against any paid or real endpoint. | none yet |

### Measured on the toy model (CPU, seed 0, 600 steps; one run)

- **Held-out addition:** 116/142 (81.7%), Wilson 95% interval [74.5, 87.2]. The held-out pairs are a hash split of all a+b pairs with a, b in [0, 30] and are never seen in training. Accuracy served over HTTP matches the in-process greedy accuracy of the same weights exactly (asserted in the test).
- **Reasoning suites:** math 0/4, logic 0/4 and long-context 0/4, as expected. The model has a 64-token context and only knows addition. These numbers show the path works; they say nothing about capability.
- **`/v1/agent/runs`:** the run completes with status `failed` (the candidate failed independent verification), which is the correct outcome for this model.

## Real-model evaluation harness: `python -m vincent.benchmarks.realeval`

- **Models file** (`--models`, YAML/JSON). Each model gives `id`, `base_url` (OpenAI-compatible, for example `https://api.provider/v1` or a vLLM server at `http://127.0.0.1:8000/v1`), `model`, `price_per_mtok: {input, output}` (required; use 0 for local endpoints), and optionally `api_key_env`, `temperature`, `max_tokens`, `timeout`, `context_tokens` and `label`. An inline `api_key`, a URL with credentials or a query string, or a missing price are rejected. Keys are only read from the named environment variable and are never stored.
- **Refusal by default.** Without `--allow-provider-calls`, the CLI prints the plan (item ids, suite hashes, prompt hash, plan hash) and a worst-case cost estimate per model and suite, then exits 2. The flag also requires `--max-requests`, `--max-tokens` and `--max-usd`.
- **Cost cap before each call.** The worst case is a prompt estimate of UTF-8 bytes / 3 plus per-message overhead, plus `max_tokens`. It is checked against all three caps before sending. The budget is then charged the reported usage, or the worst case if usage is missing or the call failed. Caps are cumulative across resumed attempts.
  - Limitation: if a provider's real prompt token count exceeds the estimate, which is unlikely for bytes/3 on English text and code, actual spend can pass a cap by that difference on the final call.
- **Deterministic plan and resume.** Items are sampled with a seeded RNG and sorted by id. Each unit `(model, suite, item, sample)` gets a derived request `seed`. `<out>/journal.jsonl` is bound to the plan hash, with one fsynced line per charge and per result. Re-running the same command skips finished units; a different plan is refused.
- **Suites** (`vincent/benchmarks/realeval/suites.py`):
  - `math`: reasoning_bench v1, exact sympy check.
  - `coding`: reasoning_bench v1, run in the real sandbox. `skipped` means unverified and is never a pass.
  - `logic`: syllogisms and total-order puzzles.
  - `planning`: a scripted rooms/key/chest environment, played over several turns with `ACTION:` lines. Success is decided by the environment, and steps over optimal are recorded.
  - `selfcorrect`: math and order puzzles. A wrong first attempt gets verifier feedback that does not leak the gold answer, then one retry. Both first-attempt and final accuracy are reported.
  - `longctx`: needle retrieval from `evalab.tasks.gen_long_context`, plus count/sum aggregation over log lines.
  - `custom`: operator JSONL.
- **Metrics per (model, suite):** accuracy with Wilson 95% interval, latency p50/p95 (nearest rank), prompt/completion/total tokens, accuracy per 1k tokens, USD, errors, skipped, and the fraction of calls with reported usage.
- **resultsdb:** one row per (model, suite) in workstream `realeval`. The config records the plan hash, suite SHA-256, prompt SHA-256, item ids, model (URL without credentials), temperature, `max_tokens`, seed, samples and harness version. Rows whose model has `label: harness-test` get status `harness_test`; incomplete runs get `incomplete`.
- **Tests** (`tests/test_realeval.py`) are **harness tests, not results.** They run against an in-process fake OpenAI-compatible server that answers from known golds and the environment's reference policy. They cover:
  - refusal sends nothing;
  - request, token and USD caps refuse before sending;
  - resume restores spend;
  - a mismatched plan is refused;
  - unknown usage is charged at the worst case;
  - an unreachable endpoint is an error, not a pass;
  - all suites score 100% on reference answers;
  - keys never reach resultsdb.

  The TinyLM run in `tests/test_standalone.py` exercises the same harness against Vincent's own served weights.

## Running the next real step (needs owner authorisation)

```bash
export PROVIDER_KEY=...   # never in the models file
python -m vincent.benchmarks.realeval --models ops/models.yaml --n-per-suite 16 --out runs/realeval/2027-01   # plan + cost only
python -m vincent.benchmarks.realeval --models ops/models.yaml --n-per-suite 16 --out runs/realeval/2027-01 \
    --allow-provider-calls --max-requests 600 --max-tokens 1500000 --max-usd 5
# real weights later: merge LoRA on a big-RAM box, then serve with vLLM
python scripts/vincent_standalone.py hf-merge --base /models/qwen3-32b --adapter /ckpt/lora --out /ckpt/merged --dtype bfloat16
python scripts/vincent_standalone.py vllm-config --model /ckpt/merged --name vincent-32b --tp 4
```

The suites are small (8 to 32 items each), so read the Wilson intervals, not the point estimates.

## Serving: reasoning in chat completions and guard rails (2026-12-08)

- **Reasoning is opt-in** per request (`"vincent": {"effort": "none|low|medium|high|auto|early_stop", "verify": true,
  "max_samples": N, "decompose": bool, "task_id": "..."}`, or the legacy `reasoning_effort`) and per deployment (a
  version's `reasoning:` block in models.yaml: `enabled`, `default_effort`, `max_samples`, `verify_by_default`, `suite`,
  `code_execution`, `code_seconds`; env `VINCENT_REASONING=0` turns it off). Code: `vincent/serve/reasoning.py`.
- It works on every registry backend. It covers decomposition, self-consistency with Beta early stopping, exact
  symbolic answer grouping, and `auto` = probe-then-escalate.
- **Operator verifiers only:**
  - the exact-prompt code contracts in `VINCENT_CODE_CONTRACTS`, run in the sandbox;
  - the reasoning_bench suite by exact question text or `task_id`: math through the exact sympy checker, code through
    the sandboxed hidden cases, with code_selection ranking unverified candidates.
- A verified candidate beats any plurality. If no candidate verifies, self-correction sends the verdict back; the
  verdict never contains the gold answer, and a correction is adopted only if it verifies. Prompts with no verifier
  answer `verified: null, verification.status: "unverifiable"`.
- **Response metadata** (`vincent`): samples, calls, selection rule, agreement k/n, confidence (k+1)/(n+2) (halved
  when verification failed), trace, and internal usage.
- **Accounting:** `usage` counts every internal call. With `VINCENT_CHAT_QUOTAS=1` the worst case of all internal
  calls is reserved before any work. The meter refuses a call that could exceed the reservation, so the settled
  usage is never more than what was reserved.
- **Streaming:** with `stream=true`, the internal work runs first and the final answer is then streamed. The last
  chunk carries `usage` and `vincent`.
- **Guard rails** (`vincent/serve/governor.py`):
  - OpenAI error shape; validation errors answer 400; `n`, `max_completion_tokens` and `finish_reason: length` work.
  - Limits: body size 413, prompt bytes 413, `max_tokens` cap 400.
  - Per-request deadline (`VINCENT_REQUEST_TIMEOUT_S`) answers 504, or an SSE error event when streaming.
  - Admission control answers 429 + Retry-After (`VINCENT_MAX_CONCURRENCY`, `..._PER_KEY`).
  - When the client disconnects, generation is cancelled (TransformersBackend through a StoppingCriteria) and the
    quota reservation is settled.
  - Backend errors are sanitized to a 502.
  - A model that fails to load (for example a manifest hash mismatch) answers 503 and is not cached.
- **Tests:** `tests/test_serve_robustness.py` (all 20 failed on f592edb) and `tests/test_serve_reasoning.py`.
- **Limitation:** a backend blocked inside one call cannot be pre-empted from Python. It is abandoned in a daemon
  thread, while the request's admission slot is released at the deadline.
