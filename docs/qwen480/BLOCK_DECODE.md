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
