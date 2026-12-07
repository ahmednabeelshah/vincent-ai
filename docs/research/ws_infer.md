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
