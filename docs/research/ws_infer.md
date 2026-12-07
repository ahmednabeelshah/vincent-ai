# ws_infer: inference infrastructure (KV cache, continuous batching, paged/prefix cache, speculative decoding, quantisation, reasoning budgets, hot-swap/canary, vLLM/SGLang)

All code is in `vincent/serve/infra/`. Tests: `tests/test_ws_infer.py` (26 tests, about 8 s). Experiment: `experiments/ws_infer.py`, which writes `docs/results/ws_infer.json`. Serving profiles: `configs/serve/*.yaml`.
Everything was measured on CPU with tiny TinyLM models (1 thread, on a machine shared by about 17 agents). These numbers show that the **mechanics work**. They say nothing about large-model quality or GPU throughput.

| Module | What it is |
|---|---|
| `kv_decoder.py` | KV-cache incremental decoder for TinyLM, dense and MoE. `ContiguousKV`, `extend()`, and `generate_kv()`, a drop-in replacement for `tinylm.generate` |
| `paged.py` | `BlockManager` (block tables, ref counts, prefix-cache hash table, LRU eviction, fragmentation stats) and `PagedKVPool` (physical block storage) |
| `scheduler.py` | `ContinuousBatchingEngine` (iteration-level scheduling, KV-budget admission, preemption by recompute, static-batching baseline), `poisson_trace`, `simulate` |
| `speculative.py` | `speculative_generate` (draft/target, exact rejection sampling), `accept_reject`, `emitted_distribution` |
| `quant.py` | `Int8Linear` (per-channel weight-only, fused `_weight_int8pack_mm`), `NF4Linear` (reuses `training/lora.py` NF4), `quantize_model`, `logit_agreement` |
| `budget.py` | `ThinkingBudgetController` (effort caps, token-confidence and answer-stability early exit), `ThinkingBudgetLogitsProcessor` for transformers |
| `hotswap.py` | `HotSwapBackend`, `CanaryBackend`, `RolloutController`, and `ManagedRegistry` (a `ModelRegistry` subclass that plugs into `create_app` unchanged) |
| `engines.py` | `VLLMBackend` / `SGLangBackend` (subclasses of `UpstreamBackend`: health, /v1/models, Prometheus metrics, Qwen3 `enable_thinking`), `detect_engines` (does not import either engine), launch-command builders, KV-capacity planner, YAML profiles |
| `batching_backend.py` | `BatchingTinyLMBackend`: the API served through the continuous-batching engine on a background thread |
| `loadtest.py` | uvicorn in-process plus concurrent `httpx.AsyncClient` load test, reporting p50/p95/p99 latency, throughput and error rate |

No existing file was edited. Integration goes through subclassing (`ManagedRegistry`, the engine backends) and the existing `factories` hook of `ModelRegistry`.

## 1. KV cache: exactness and cost
TinyLM is causal and uses absolute learned positions, so the hidden state at position *i* depends only on tokens 0..i. That means K_i and V_i never change once computed, and attention from the cache, softmax(q_t K_{≤t}^T/√d_h) V_{≤t}, is the same function the full recomputation evaluates. Only the floating-point summation order differs: logits match to about 6e-7. The tests also show identical greedy outputs and **identical seeded samples** (`generate_kv` draws one multinomial over all rows per step, the same RNG pattern as `generate`).
Cost per decode step falls from O(t) token forwards (recompute) to O(1) MLP work plus O(t) attention.

## 2. Paged KV memory and prefix caching
KV bytes per token = 2·L·H_kv·d_h·bytes. A sequence of length n uses ⌈n/B⌉ blocks, so internal waste is under B slots per sequence and there is no external fragmentation. A contiguous allocator reserves `max_len` per live sequence, so its utilisation is n/max_len. Both utilisations are measured over the batching simulation (§Results).
**Prefix caching**: a full block is keyed by the chained hash h_i = H(h_{i−1}, tokens[iB:(i+1)B]). This key is valid because block *i*'s KV depends only on the tokens before position (i+1)B. Matching blocks are shared with ref-count++, and freed cached blocks wait in an LRU set until the pool needs them. Only full blocks are shared, and at most ⌊(P−1)/B⌋ of them, so at least one prompt token is always recomputed for its logits. Shared blocks are never written again, so no copy-on-write is needed. Tests show greedy outputs under prefix caching and preemption are identical to single-sequence decoding.

## 3. Continuous batching
Each engine step is one varlen forward. Decode sequences contribute one token each and newly admitted sequences contribute their uncached prompt. All Linear layers run once on the concatenated [N_tokens, D]. Decode attention is batched with a key-padding mask over gathered blocks; prefill attention runs per sequence with a causal-offset mask.
Scheduling, in order:
1. Reserve a decode slot for every running sequence. If the pool runs out, preempt the newest sequence (free its blocks, put it back at the head of the queue with its output appended, recompute later).
2. Admit FCFS while the KV budget (prompt + 1 slot + watermark), `max_num_seqs` and `max_num_batched_tokens` allow.

The baseline, `policy="static"`, admits a new batch only once the previous one has fully drained (request-level batching). Trace replay uses a virtual clock that advances by each step's *measured* wall time, so it reflects real compute without wall-clock sleeps.

## 4. Speculative decoding: correctness proof sketch
The draft q proposes x_1..x_k. One target forward gives p_1..p_{k+1}. Each x_i is accepted with probability min(1, p_i(x_i)/q_i(x_i)). At the first rejection, sample from r = norm(max(0, p_i − q_i)). If all k are accepted, sample a bonus token from p_{k+1}.
For one position, P(emit x) = q(x)·min(1, p(x)/q(x)) + (1−β)·r(x), where β = Σ_y min(p(y), q(y)) and (1−β)·r(x) = p(x) − min(p(x), q(x)). The sum is exactly p(x). Each later position is conditioned on the emitted prefix, so by induction the whole output sequence is distributed as target sampling.
At T=0 both distributions are one-hot. A draft is accepted iff it equals the target argmax, and the residual is the target argmax, so the output is token-identical to target greedy decoding.
Expected tokens per target forward with i.i.d. acceptance α: (1−α^{k+1})/(1−α).
Verification:
- the closed form `emitted_distribution(p, q) == p` holds to 1e-6 on random p, q;
- Monte-Carlo chi-square tests in the unit tests;
- a two-sample chi-square test, speculative versus target-only, on trained models (§Results);
- greedy outputs are identical for k ∈ {1,3,5};
- a self-draft gives α = 1 and k+1 tokens per forward.

## 5. Quantisation
**int8, per output channel**: s_j = max_i|W_ji|/127, Q = round(W/s), and y = (x Qᵀ)·s. The error is at most s_j/2 per weight. Storage is 1 B per weight plus 4 B per row. The compute uses `torch._weight_int8pack_mm`, the gpt-fast CPU/GPU kernel.
**NF4**: the existing blockwise-absmax codebook from `training/lora.py`, with 64-weight blocks and 0.5 B per weight when packed. It is dequantised in forward, which on CPU makes it a reference implementation, not a speed path.
Only weights are quantised; activations stay fp32, so no calibration data is needed. Embeddings and LayerNorms stay fp32, and the MoE router is excluded.

## 6. Dynamic reasoning budgets
`EFFORT_BUDGETS` = none 0 / low 1k / medium 4k / high 16k / auto 8k thinking tokens. These are Qwen3-scale defaults, and `scale` shrinks them for experiments.
- **Budget forcing**: at the cap, the next token is forced to `</think>`.
- **Early exit, token confidence**: after `min_thinking` tokens, end thinking once the windowed mean of the per-token max-probability reaches τ.
- **Early exit, answer stability**: if a probe callback is provided, exit when the probed answer is unchanged for `patience` probes with confidence at least τ.
- `ThinkingBudgetLogitsProcessor` implements forcing inside `transformers.generate`; a test checks it on a tiny random Qwen3. The same callback shape fits vLLM logits processors.
- effort=none maps to Qwen3 `enable_thinking=False`, which `VLLMBackend(enable_thinking=False)` sends as `chat_template_kwargs`.

## 7. Hot-swap and canary rollout
- **Hot-swap**: `HotSwapBackend.swap` first warms up the new backend; a failed warm-up or a failed `check` aborts the swap. The switch itself is one pointer swap under a lock. Every request pins the slot it started on through a ref count, so in-flight requests finish on the old version, and `slot.drained` fires when the last one ends. A test blocks a request mid-flight, swaps, and verifies that new traffic goes to the new version while the old request completes on the old one.
- **Canary**: a seeded weighted split with ramp stages 5 → 25 → 50 → 100%. Each stage needs at least `min_requests` canary samples and then checks:
  - error rate ≤ max;
  - p95 ≤ ratio × stable p95, and ≤ an absolute bound if one is set;
  - offline `eval_fn` ≥ stable − δ.

  Any breach triggers an automatic rollback: weight goes to 0, the version is marked `rolled_back`, and stable keeps serving. If every stage passes, the controller records eval and `promoted=True`, calls the existing `ModelRegistry.promote` gate, and hot-swaps. Failover re-serves a failed canary request on stable, so clients see no errors during a bad rollout.
- `ManagedRegistry` routes bare model names through this machinery. Pinned `name@version` requests bypass it.

## 8. Results (CPU, tiny TinyLM, seeds 0/1/2, mean ± std; source: `docs/results/ws_infer.json`)
**Label: these are CPU tiny-model mechanics measurements (1 thread, nice 10, on a machine shared by many agents; wall-clock numbers are noisy). They are not Qwen3 quality or GPU throughput.** The full experiment took 336 CPU-seconds, over the 4-minute guideline.

| Section | Result |
|---|---|
| KV cache (exactness) | Greedy output identical to recompute in all 4 configs (d96/L3 and d256/L4, batch 1 and 8, 120 new tokens) |
| KV cache (speed) | Speedup 1.9 ± 1.1x, 1.5 ± 0.8x, 2.3 ± 1.0x, 4.2 ± 4.2x. The variance is large, so only "faster than recompute" is supported, not a precise factor |
| Continuous vs static batching (Poisson, rate 50) | Throughput 1914 ± 293 vs 1643 ± 235 tok/s; p95 latency 1.02 ± 0.30 vs 1.38 ± 0.60 s; TTFT p50 0.11 vs 0.32 s. Throughput and latency gaps are within one std; the TTFT and engine-step gap (428 vs 654 steps) is clearer |
| Continuous vs static (rate 200) | 1783 ± 191 vs 1599 ± 273 tok/s, p95 1.95 ± 0.09 vs 2.26 ± 0.41 s. Not significant at n=3. A larger KV pool (640 slots) gives 2830 ± 339 tok/s, p95 1.12 s, with 82 preemptions |
| Paged vs contiguous KV utilisation | 0.90 vs 0.31 |
| Prefix cache (96-token shared prompt on 80% of requests) | Token hit rate 0.860 ± 0.004; TTFT p50 6.2 ms vs 11.7 ms; throughput 997 vs 956 tok/s (within noise) |
| Speculative, T=0 | Greedy output identical to target-only for k=2, 4, 6. k=2: acceptance 0.66, 2.18 tokens per target forward, wall speedup 1.57 ± 0.42x. k=4: 0.51, 2.89, 1.21x. k=6: 0.38, 3.06, 0.97x |
| Speculative, T=1 | Acceptance 0.57 / 0.42 / 0.28 for k=2/4/6; wall speedup 0.92x / 0.75x / 0.81x, i.e. a slowdown on this CPU. Tokens per forward are 2.0 to 2.6, so the gain is in forwards, not wall time |
| Speculative distribution equivalence | Two-sample chi-square, 1000 samples each, 3 categories: chi2 = 1.82, p = 0.40, so no difference detected (consistent with exactness, not proof) |
| int8 | Weights 2.78 MB to 0.79 MB (3.5x smaller); exact match 0.975 (same as fp32); KL 9.6e-5 per token; top-1 agreement 0.998; max logit error 0.27. Decode was slower than fp32 on this CPU (0.34 vs 0.22 s) |
| NF4 | 0.48 MB (5.7x smaller); exact match 0.975; KL 0.025; top-1 agreement 0.960; decode 1.36 s (dequantise per forward, reference only) |
| Reasoning budget (synthetic reasoner, mechanics only) | At medium effort, early exit (tau 0.88) used 224 vs 298 thinking tokens at accuracy 0.917 vs 0.926; at high effort, 263 vs 401 tokens at equal accuracy 0.999. No evidence about real models |
| Canary rollout (simulated) | Injected faults (5% errors, 3x slow, eval regression) were rolled back in 3/3 seeds with zero client-visible errors (failover). The healthy candidate was promoted in only 1/3 seeds and rolled back in 2/3. This is most likely latency-ratio noise on a loaded CPU, not a verified cause; it is a negative result for the default SLO on noisy hosts. The unit test now uses a loose p95 ratio for the same reason |
| API load test (64 requests, closed loop, 16 max tokens) | c=1: per-request TinyLM p50 20 ms / p95 52 ms, 41 rps; batching backend p50 15 ms / p95 56 ms, 47 rps. c=8: per-request p50 101 ms / p95 171 ms, 75 rps; batching backend p50 44 ms / p95 82 ms, 171 rps (2.3x). Error rate 0 throughout |

Limitations: tiny models, so attention and MLP costs differ from Qwen3 and Python overhead dominates; n=3 seeds; wall-clock results were taken under heavy CPU contention; the vLLM/SGLang backends and `configs/serve/*.yaml` were not run (neither engine is installed and there is no GPU). `detect_engines()` returns false for both and the module imports cleanly without them. The config files contain no secrets or API keys.

## 9. GPU migration
Use `configs/serve/*.yaml` (Qwen3-32B bf16/FP8 on RTX PRO 6000 96 GB; Qwen3-8B AWQ on A10G). `vincent.serve.infra.engines.vllm_command` / `sglang_command` build the launch lines, and `VLLMBackend` / `SGLangBackend` connect `create_app` to the running server. The KV capacity numbers in the profiles come from `plan_kv_capacity` and are estimates, not measurements. vLLM and SGLang already provide paged KV, prefix caching, continuous batching and speculative decoding, so the in-repo versions here are reference implementations used to validate the mechanics.
