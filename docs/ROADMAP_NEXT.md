# Roadmap: Vincent Code Agent, extended context, usage optimisation, autonomous self-improvement

Planning only. No implementation was started. Everything below needs explicit human authorisation before any GPU, paid API, large download or AWS use; no `web/`, `chrome-extension/`, or Vercel-path changes (`api/index.py`, `orchestrator.py`, `memory_store.py`). Evidence from this repo is tiny-model/simulated unless stated; treat it as mechanics, not capability.

## Principle: build by composition. Reuse map (do NOT re-implement)
| Need | Reuse | Notes |
|---|---|---|
| Agent loop, tools, recovery, multi-agent | `vincent/agents/{runtime,tools,policies,coord,world}.py` | Tool registry (JSON-schema, permissions), plan-and-execute with repair, snapshot rollback, loop detection. Currently drives a **simulated** world and mock policies; real work = new tool adapters + real-LLM policy |
| Code execution + checking | `vincent/verifiers.py` (`run_python`, `verify_code`), `vincent/security/{sandbox,reward_hacking}.py` | Hardened verifier; no FS namespace (run in disposable container) |
| Code data + unit-test tasks | `datafactory/generators/{coding,agentic}.py`, `benchmarks/adapters/code.py` (HumanEval/MBPP/LiveCodeBench), SWE-bench adapter (needs docker) | |
| Extended context / memory | `vincent/memory/{store,retrieval,compression,graph,procedural,conflict}.py`, `engine/memory.py`, `datafactory/generators/long_context.py`, `benchmarks` LongBench adapter | Hybrid BM25+hash RRF retrieval, budgeted extractive compression (tiny-world result only), tombstones, provenance guard |
| Context length / KV / throughput | `serve/infra/{kv_decoder,paged,scheduler,speculative,quant}.py`, `training/gpu/*` (KV-cache and max-sequence estimator), `configs/serve/*.yaml` | CPU mechanics; vLLM/SGLang configs never run |
| Usage optimisation | `engine/{engine,reasoning,router}.py` (effort tiers, adaptive self-consistency, calibration), `routing/*` (logreg 0.866 held-out), `serve/infra/budget.py`, `ModelSelector` bandit, `security/api_guard.py` (rate/size/max_tokens) | |
| Self-improvement loop | `improve/{engine,skills,stats,resultsdb}.py`, `training/{trainer,hpo,curriculum,jobs,recipes}.py`, `training/algolab`, `evalab` regression gate, `serve/registry.py` promotion + `serve/infra/hotswap.py` canary rollback, `scripts/self_train.py` (Vercel-side audit helper) | Loop exists; see known flaws below |
| Safety | `security/{injection,memory_guard,integrity,secret_scan}.py`, `licensing.py` gate | |
| Eval/CI | `evalab` (Wilson, paired bootstrap, gate), `benchmarks`, `improve/resultsdb.py` | |

## Priority 0: gates (no compute)
1. Human fills `verified_on` in `licenses.yaml` after reading current terms; verify `ws_review` citations.
2. Fix known defects before building on them: unbounded `serve/auth._fails`; MoE aux loss over padding; regression-gate multiplicity (Holm/min domain size); sandbox FS isolation (run in container).

## P1: Vincent Code Agent (highest value, mostly integration)
1. **Real tool adapters** for `agents/tools.py`: sandboxed shell/file edit/test-runner/git-read inside a disposable container (reuse `security/sandbox.py` patterns, path-traversal checks from `agents/world.py`). No network by default.
2. **LLM policy** implementing the existing policy interface using Qwen3 function-calling via the OpenAI-compatible backend (`serve/backends.UpstreamBackend`, vLLM). Keep recovery/monitoring/rollback from `agents/runtime.py`.
3. **Task/eval set**: reuse `generators/coding.py` (bug-fix + unit tests), HumanEval/MBPP/LiveCodeBench adapters; SWE-bench Lite only where docker is available. Success = hidden tests pass (`verify_code`), never self-reported.
4. **Safety defaults**: command allow-list, diff-size and step budgets (`agents/runtime` budgets), prompt-injection spotlighting of file contents (`security/injection.py`), secret scan on diffs.
5. Honest baseline first: base Qwen3 with the loop, then compare adaptive variants. The mock-policy results in `docs/results/ws_agents.json` do NOT predict real agent performance.

## P2: Extended context
1. Measure before building: Qwen3 native context and YaRN/rope-scaling behaviour on a real model (Day-1 GPU task); LongBench adapter + synthetic needle/aggregation tasks (`generators/long_context.py`) as the eval.
2. Repo-scale context via **retrieval, not just longer windows**: index code with `memory/retrieval.py` (BM25 + hash dense; swap in a neural embedder behind `engine/embed.HashEmbedder` interface), compress with `memory/compression.py`, keep a per-task working set with `memory/store.py` provenance. Compression gain is only shown for entity-named queries on synthetic data: re-evaluate on code questions.
3. Serving side: prefix caching, paged KV, FP8 KV (`serve/infra`, `training/gpu` estimator: Qwen3-32B bf16 ≈ 11 concurrent 8k sequences on 96 GB; FP8+FP8-KV ≈ 52, all estimates).
4. Long-context fine-tuning only after the baseline shows a gap; use `training/gpu` plans (activation offload) and the licence gate.

## P3: Usage optimisation
1. Log every request (tokens, latency, route, outcome) via the existing usage accounting in `serve/app.py`; store in `improve/resultsdb.py`.
2. Route with `routing/` (cascade: cheap model first, escalate on low calibrated confidence); retrain on logged outcomes (LinUCB/bandit code exists). Needs a real model pool to mean anything.
3. Adaptive effort: keep best-of-N/self-consistency with Beta early stopping (`engine/reasoning.py`); do not adopt PRM-guided tree search (PRM near chance in `ws_reasoning`).
4. Caching: prefix cache hit rate 0.86 on shared prompts (tiny, `ws_infer`); add response/semantic cache only with the memory conflict/provenance rules.
5. Budgets/guards: `security/api_guard.py` limits, `serve/infra/budget.py` thinking budgets; add per-key quotas (new, small).

## P4: Autonomous self-improvement (only after P1 gives a real signal)
Known flaws to fix FIRST (from `ws_improve`): clean targeted candidate rejected 12/12 for forgetting; gate does not catch symmetric label noise; `replay_min_acc` had no effect; bootstrap CI optimistic (item noise only).
1. Make verifier pass a hard **promotion precondition**; stronger replay; ≥5 seeds; Holm correction (`improve/stats.py` has Holm/BH).
2. Rebuild the missing autonomous-experiment runner (hypothesis, bounded executor, Welch+Holm, reproduce-on-new-seeds). Spec is in `docs/research/ws_improve.md`; the original code was lost.
3. Data for self-improvement = verified rejection-sampled solutions + failing-test traces from P1 (RFT gave the largest tiny-model gain). Preference/DPO is an ablation only.
4. Promote only through `serve/registry.promote` + canary (`hotswap`); auto-rollback on SLO/eval regression. Weight changes never auto-deploy without human sign-off.
5. Human-in-the-loop limits: GPU/paid budget caps, kill switch, audit log in resultsdb.

## Sequencing and rough cost
| Step | Needs | Est. |
|---|---|---|
| P0 | human + small code fixes | CPU only |
| Day-1 GPU calibration + real base-model baselines (agent loop, long-context, benchmarks) | GPU authorisation | ~6 GPU h (estimate) |
| P1 adapters + policy | GPU for serving a model | mostly engineering |
| P2/P3 | after baseline | engineering + small GPU |
| P4 | after P1 signal | GPU hours scale with training; plan in `docs/PLAN_7DAY_VINCENT1.md` |

## Not worth repeating (null/negative here)
Collaborative-distillation variants (DML/ONE/KDCL/FedAvg/PCGrad), cross-task model merging, exotic architectures, PRM-guided search, DPO-first recipes, graph memory for accuracy. Revisit only with a real-scale ablation.
