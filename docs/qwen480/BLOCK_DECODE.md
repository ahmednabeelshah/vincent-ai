# Model-verified block decoding research

2026-12-20. Previous offline cadence CI [50568692756](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50568692756) passed 42 tests and 7 subtests, including the five new cadence tests. It does not qualify controller activation.

Public route recheck: OpenRouter's public endpoints API for qwen/qwen3-coder:free returned an empty endpoints array, despite the free model page; NVIDIA marks the exact model's free endpoint deprecated; Hugging Face free accounts lack included inference credits. No live completion/precision/capacity evidence or private connection was obtained. Sources:
- https://openrouter.ai/api/v1/models/qwen/qwen3-coder:free/endpoints
- https://build.nvidia.com/qwen/qwen3-coder-480b-a35b-instruct
- https://huggingface.co/docs/inference-providers/main/pricing

## New experiment: reuse by exact routed expert union

Rather than fetch a full active set for each predicted token, evaluate a bounded block of candidate tokens layer-major. Each layer's original shared tensors and exact union of selected expert tensors are read once. Preserve each token's single-token arithmetic, sequential causal KV length, router and ascending expert accumulation order. Do not use batched GEMM, a smaller model, changed BF16 weights, quantization, pruning or unverified predicted tokens. Greedy next-token verification accepts only matching predictions; first mismatch emits the original model's argmax and truncates speculative KV, with EOS handling. Prefix KV is not mutated. The optional deterministic prompt-lookup draft repeats a previous continuation, not another model.

The standalone prototype rejects actual 480B configurations and blocks of more than eight inputs. No production, workflow request, checkpoint or existing forward-path change. Test on synthetic Transformers tiny weights with both eager and SDPA: exact logits and KV versus serial streaming, perfect oracle proposal (not a measured prediction rate), initial and later rejection, continued decoding, EOS, guards. CountingStore measures logical requested tensor bytes, not network throughput. Verify CI before claiming results.

This is not an alternative compute provider. Even an ideal eight-input block with identical active weights and perfectly accepted guesses only amortizes 99 decode tokens over 13 transfers (approximately 69 GB each before the observed cold prefill), or about 49 minutes at the prior effective 363 MB/s. Actual union sizes and rejections can be larger; practical long prompts, compute, scheduling and data custody make this an optimistic scenario, not proof. Full-model quality, actual acceptance and throughput remain unmeasured. Real-weight runs and autonomous controller activation are not admitted by this experiment.

## Adaptive proposal sizing and exact CI receipt — 2026-12-20

Implementation commit [6ad1805d7d4f17c511d60f3ad6033e635ba40cf3](https://github.com/ahmednabeelshah/vincent-ai/commit/6ad1805d7d4f17c511d60f3ad6033e635ba40cf3) adds `AdaptiveBlockSizer` to the synthetic-only module. It consumes `accepted`, `proposed`, and `stopped` from `verify_greedy`: grow by one after a fully accepted block; shrink to the first unaccepted position (not below the minimum) after a rejection; leave sizing unchanged at EOS. It caps at seven guesses plus one pending token (eight model inputs). It is a controller helper only; it is not connected to the actual Qwen480 streaming runner.

GitHub Actions [50570014483](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50570014483) — SUCCESS on the exact commit. Contract job: 12 range-cache tests passed. Parity job: 64 pytest tests and 7 subtests passed. The block regression enumerated input block sizes 1–8 in eager and SDPA and preserved exact logits, KV and prefix state; greedy acceptance/rejection/resume, EOS and guard cases passed.

| Synthetic block inputs | Serial logical bytes | Block logical bytes | Logical read reduction |
|---:|---:|---:|---:|
| 1 | 172,224 | 172,224 | 0.00% |
| 2 | 344,448 | 209,216 | 39.26% |
| 3 | 516,672 | 233,920 | 54.73% |
| 4 | 688,896 | 234,048 | 66.03% |
| 5 | 861,120 | 234,176 | 72.81% |
| 6 | 1,033,344 | 234,304 | 77.33% |
| 7 | 1,205,568 | 234,432 | 80.55% |
| 8 | 1,377,792 | 246,848 | 82.08% |

These are logical tensor reads from a synthetic tiny-model `CountingStore`; they are not HTTP network bytes, measured proposal acceptance, 480B model speed or end-to-end throughput. The all-oracle proposal path is a correctness fixture, not a measured predictor. The machine-readable receipt is `docs/qwen480/receipts/cache-contract-adaptive-50570014483.json`.

The existing streamer's worker pool, coalesced HTTP ranges and next-layer/next-expert prefetch remain intact. The speculative prototype still performs sequential one-token-shaped arithmetic, reads the exact selected expert union once per block, preserves ascending expert accumulation and does not use batched GEMM. No original Qwen stage runner was changed.

## Distinct-token expert-union regression — 2026-12-20

The follow-up distinct-token regression avoids the repeated-ID pattern used in the all-block-size sweep. Eight distinct IDs `[4, 9, 27, 38, 13, 21, 32, 48]` are sent through the same synthetic tiny Qwen-MoE fixture. For both eager and SDPA, block decoding matches serial logits and KV exactly and leaves caller-owned prefix KV unchanged.

GitHub Actions [50570450533](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50570450533) — SUCCESS at commit `98a6621f3ca3b824c442eb5c640ef180ce04f0c4`: contract job 12 tests; parity 67 pytest tests and 7 subtests. In the diverse-token fixture, serial evaluation made 144 expert-tensor reads; block mode made 33, corresponding to 11 distinct `(layer, expert)` pairs and exactly three gate/up/down tensors per pair. Logical tensor reads were 1,377,792 serial versus 234,560 block (82.98% reduction). No HTTP traffic or model weights were fetched. The machine-readable receipt is `docs/qwen480/receipts/cache-contract-diverse-union-50570450533.json`.

This verifies the union implementation on a varied tiny synthetic route; it does not establish the expert-union distribution or transfer savings of the 480B model. Preserve the distinction.

## Bounded asynchronous prefetch in speculative blocks — 2026-12-20

Commit `61ed7387d449daa6483fb44f66ef21d6d4939c42` adds look-ahead scheduling to `decode_block`: next-layer attention tensors, the first window of exact selected experts, one expert look-ahead while the current expert is evaluated, and final norm/head weights are requested through the existing `store.prefetch` interface. The model arithmetic and ordered per-token accumulation are unchanged.

Commit `331e3db498d30254c8d90bbf0864b298b478af30`, Actions [50571059607](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50571059607), adds and actually collects an integration test using a locally generated tiny checkpoint served over HTTP Range through two real `TensorStore`/`RangeClient` instances (four workers; prefetch window two). It compares serial single-token forwarding against block forwarding for eight distinct IDs, checks exact logits/KV and unchanged caller prefix, and asserts zero unresolved pending futures. CI SUCCESS: 12 cache contracts, 69 pytest tests, 7 subtests. Exact log marker: `tiny TensorStore speculative block: exact serial logits/KV; thread-pool prefetch futures resolved; pending=0`.

This validates the asynchronous range/prefetch code path and block correctness on a local synthetic artifact. It does not establish external-network overlap, 480B weight throughput or latency reduction.
