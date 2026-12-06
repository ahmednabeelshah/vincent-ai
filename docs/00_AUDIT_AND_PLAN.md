# Vincent — Architecture Audit, Baseline & Implementation Plan

Status: **awaiting approval**. Nothing outside `docs/` has been changed. Branch: `claude/admiring-hypatia-iloc4j`.

## 1. What exists today (3,016 LOC Python/JS, 93 passing tests)

| Component | File | Summary |
|---|---|---|
| Orchestrator | `orchestrator.py` (1017) | Regex intent router → fallback chains over 12 *hosted* models (Databricks / Gemini / OpenRouter); 3-stage "Deep Code" pipeline (Architect → Coder → Auditor); identity scrubbing; stub detection |
| Memory | `memory_store.py` (213) | Verified-experience store (JSONL or Upstash), BGE embeddings via Databricks, cosine/keyword retrieval |
| API | `api/index.py` (200) | FastAPI on Vercel; `/api/chat`, OpenAI-style `/v1/chat/completions` |
| Self-training | `scripts/self_train.py` (259) | Prompt curriculum → pipeline → filter → ShareGPT/memory |
| Frontend | `web/`, `chrome-extension/` | **Out of scope — will not be modified** |

**Key fact: Vincent owns no weights.** Every token comes from a third-party endpoint. "Self-training" currently only grows a retrieval memory and exports a ShareGPT file; nothing is ever trained. The environment has no torch/transformers/GPU, 4 CPU cores, 15 GB RAM.

## 2. Findings

### Critical
1. **No model of its own.** There is no training code, inference backend, or model versioning. Mission 7 ("works without external APIs") is impossible today.
2. **"Verified" ≠ verified.** Acceptance = an LLM auditor said PASS + regex found no stubs. Code is never executed; math/logic answers are never checked. Training on this yields teacher-error imitation. A real verifier layer (sandboxed code execution with tests, numeric/symbolic answer checking) is the highest-leverage fix.
3. **No evaluation.** No benchmark, held-out set, regression gate or contamination check exists, so "intelligence improvement" cannot currently be measured.
4. **No usage accounting.** `/v1/chat/completions` returns `usage: 0/0/0`; streaming is fake (one chunk after full completion); `reasoning_effort` is unsupported.

### High
5. **Router is brittle.** Probe (below) shows misses on math word problems and logic puzzles (sent to `fast_chat`). No confidence, no learned component, no feedback loop.
6. **Fixed compute policy.** `verify` is a user flag; pipeline is chosen by keyword. No adaptive test-time compute, no self-consistency, no confidence calibration, no "skip work on easy prompts".
7. **Memory scaling.** `add()` does an O(n) scan per write; search is pure-Python cosine (≈49 ms for 300×1024 dims); 300-record scan window and 2,000-record Upstash cap; single-record similarity threshold untuned; no hierarchy/summarisation; retrieval only for code intents.
8. **Self-train dataset has no dedupe beyond exact ID**, no difficulty labels, no decontamination, no quality score; `append_dataset` rereads the whole file per write.
9. **Identity scrubber false positives** (regex): "I am a Google engineer…" → "I am Vincent engineer…"; "My name is Llama Rancher" → "Vincent Rancher". Needs a conservative rewrite (and tests) — it also mutates user-requested text.

### Medium
10. Global mutable cooldown/state (`_COOLDOWN_UNTIL`, `_EMBED_FAIL_UNTIL`) is per-process; wrong on serverless and not thread-safe.
11. `_primary()`/`_filter()` logic duplicates; `chat()` is a 130-line function mixing routing, retrieval, pipeline, persistence.
12. `requirements.txt` pins only `fastapi`; no lockfile; no CI config; `pydantic`/`httpx` implied.
13. Stub detector flags legitimate `class E(Exception): pass`.
14. CORS `*` + optional auth: when `VINCENT_API_KEY` unset the API (and paid upstream tokens) is open.

## 3. Baseline measured offline (no API calls)

| Metric | Value | Caveat |
|---|---|---|
| Existing unit tests | 93 / 93 pass (2.1 s) | tests use mocks; they test plumbing, not intelligence |
| Router accuracy, 25 author-labelled prompts | 21/25 = 84 % | **tiny, author-labelled, indicative only**; misses: math word problem, syllogism, "explain to a 10-year-old", Rust-vs-Go trade-offs |
| Memory search, 300 × 1024-d, pure Python | ≈49 ms | single run |
| Memory add, 2,200-record store | ≈0.3 ms/add | O(n) dedupe grows linearly |

**Not measurable yet (and will not be invented):** accuracy on math/code/science/logic/IF/factuality/long-context/hallucination, latency/token cost per tier, expert utilisation. These need the eval lab (Mission 6) and, for hosted-model baselines, API calls you must authorise. The first honest baseline of the *current* system on public benchmarks requires your go-ahead for API spend.

## 4. Licensing / provider-terms gate (must clear before distillation)

Recorded per-model in a machine-readable `licenses.yaml` that the data factory **refuses to bypass**. Initial read (to be verified against current texts before any run — I will not rely on memory for the final gate):

* **Apache-2.0-style open weights (gpt-oss, most Qwen3 sizes):** output use for training generally permitted → preferred teachers and student bases.
* **Llama 3.x community license:** output-for-training allowed with naming/attribution obligations; conflicts with Vincent's "never name the model" identity rule if Llama-derived weights ship. Treat as *restricted*.
* **Gemma terms of use:** use-based restrictions; review before use as teacher.
* **Gemini API / OpenRouter free routes:** provider terms commonly prohibit using outputs to build competing models; free OpenRouter routes vary per underlying model. Default: **excluded as distillation teachers** until verified; usable as non-training judges only.
* Databricks-hosted endpoints inherit the underlying model's license plus Databricks terms.

Recommendation: **student base = Apache-2.0 model; teachers = Apache-2.0 models only.** The API-teacher registry carries `trainable_use: allowed|restricted|unknown`; `unknown` defaults to blocked.

## 5. Implementation plan (priority order)

New code lives in a `vincent/` package alongside the existing files; `orchestrator.py`, `api/index.py`, `memory_store.py` and the frontend keep working (all 93 tests stay green; any change to them is additive/flagged).

| # | Phase | Deliverables | CPU-verifiable now? |
|---|---|---|---|
| P0 | Safety net | CI-less `pytest` gate, ruff config, scrubber false-positive fix + tests, `usage` accounting | yes |
| P1 | **Eval lab** (Mission 6) | task schema, **verifiers** (sandboxed code exec, math/numeric/symbolic equivalence, MCQ, IFEval-style constraint checks, exact/fuzzy factual), held-out split manager, regression gate, ablation runner, latency/token ledger, mock-model harness; dataset loaders for public benchmarks (download off by default) | yes (mock + tiny fixtures) |
| P2 | **Data factory** (Mission 3) | streaming/resumable JSONL pipeline with checkpoints; MinHash/LSH + exact dedupe; n-gram decontamination vs eval sets; difficulty classifier (pass-rate + heuristic features); quality score; verified-only acceptance via P1 verifiers; synthetic generators (arithmetic/logic/code-with-tests programmatic generators need no LLM) | yes |
| P3 | **Intelligence engine** (Mission 5) | learned router (logistic/MLP on embeddings, hashing fallback; trainable from logged routing outcomes), complexity estimator, adaptive compute budget, self-consistency & best-of-N with independent verifier, self-correction loop, calibration (temperature scaling / ECE), tool use (sandboxed Python calculator), hierarchical+semantic memory with ANN index (numpy), multi-agent debate; mock-provider tests proving call-count savings on easy prompts | yes |
| P4 | **Training framework** (Missions 2 & 4) | config schema; memory/time estimator for 96 GB; SFT, LoRA/QLoRA, multi-teacher distillation (logit + sequence level), DML, DPO, GRPO, RLVR, rejection sampling, SLERP/TIES/DARE merge, adapter fusion, MoE router + load-balancing loss, curriculum scheduler, checkpoint-resume, early stopping. Algorithms are written in torch and **unit-tested on tiny CPU models** (torch-cpu install ≈ 200 MB — needs your OK); merging/estimator/curriculum/data logic is numpy-testable without torch | partly (needs torch-cpu) |
| P5 | **Standalone API** (Mission 7) | `vincent_serve/`: OpenAI-compatible server with real SSE token streaming, `reasoning_effort` → compute tier, model registry/versioning (`vincent-1@v3`), backends: `mock`, `openai-compatible upstream` (vLLM/Databricks serving), `transformers` (lazy import); usage counts; auth; API-free mode when local weights are configured | yes (mock backend, TestClient) |
| P6 | **Databricks notebooks** (Mission 8) | generated `.py` notebooks (Databricks source format) for: env check, data build, SFT/LoRA, distill, DPO/GRPO, merge, eval, serve; all support `--dry-run` + resume | syntax/dry-run only |
| P7 | **Docs & plan** | per-concept doc (math, implementation, limits, eval method); architecture doc; GPU memory & time estimates (formula-based, with stated assumptions); **7-day Vincent-1 plan** | yes |

Each phase = its own commit(s) on this branch, tests green before the next.

## 6. Honest scope limits

* Real intelligence gains come from GPU training on verified data. Everything here is **built and unit-tested on CPU**; no claim of "closing the frontier gap" will be made without measured eval deltas, which require GPU runs you authorise.
* Realistic target for a 7–8 B / ~30 B-MoE open base after SFT+RLVR on verified math/code data: strong gains on those domains versus the base model, not parity with frontier models. The plan reports measured deltas only.
* GPU estimates will be formulas with explicit assumptions, labelled as estimates until a profiled dry run exists.

## 7. Decisions needed from you

1. Approve this plan (or edit priorities).
2. OK to `pip install torch` (CPU wheel) + `transformers`/`peft` in this sandbox for tiny-model algorithm tests? (≈ 0.5–1 GB download.)
3. Student base family preference: **Qwen3 (Apache-2.0)** recommended; confirm or choose another.
4. Authorise API calls for a hosted-model baseline run? Default: no — offline only.
