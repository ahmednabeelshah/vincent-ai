# Qwen4-35B-A3B native neural-bank integration audit

Date: 2026-12-25 UTC  
Branch: `research/qwen4-native-bank-audit-20261225`  
Base: `2fce7f2c24e9f4df8b9dbe31f8f06a87e4d227cf`  
Status: **Official model verified; native import blocked before tensor acquisition**

## Executive decision

The requested model exists and is the strongest specifically requested official Qwen4 open-weight candidate verified in this audit: `Qwen/Qwen4-35B-A3B`. It is published by the official Qwen team, has downloadable Safetensors weights, and carries Apache-2.0 licensing.

Do not create a metadata-only bank or claim a 28th integrated bank. The current public Vincent main contains a 27-peer native architecture with a generic SwiGLU peer branch, but it does not contain an auditable Qwen4-specific extractor, source-activation calibration path, Qwen4 runtime, or current public checkpoint/model inventory that can be safely extended. Qwen4's full hybrid architecture is not represented by the current generic peer branch. No source weights were acquired or imported. The 27-bank reference remains unchanged.

## Official source and license

- Official model: https://huggingface.co/Qwen/Qwen4-35B-A3B
- Official model family repository: https://github.com/QwenLM/Qwen4
- Model revision shown by the official model file tree: `c93e56b88723044caa5fb44d752795e41f7a0cc8`.
- License: Apache-2.0 (model repository LICENSE and Hugging Face model metadata).
- Format: Transformers Safetensors; official model card states these are post-trained model weights/configuration files.
- Official Qwen release announcement states Qwen4-35B-A3B became available on Hugging Face and ModelScope on 2026-12-04.
- `model.safetensors.index.json` metadata total size: **113,646,523,896 bytes** (~113.65 GB decimal / 105.8 GiB).
- 33 Safetensors weight shards. Visible shard sizes are approximately 1.78–3.99 GB each. No shard was downloaded.

## Verified architecture

Official `config.json` at the model revision above declares:

- `architectures: Qwen4MoeForConditionalGeneration`; `model_type: qwen4_moe`.
- Text hidden size: 2,048; 40 decoder layers; padded vocabulary 248,320.
- Native context: 1,048,576 tokens.
- Layer pattern: 10 repetitions of three linear-attention/Gated DeltaNet layers followed by one Qwen Sparse Attention layer.
- Gated DeltaNet: 16 key heads and 32 value heads, head dimension 128, convolution kernel dimension 4.
- Qwen Sparse Attention: 16 query heads, 2 KV heads, head dimension 256, rotary dimension 64, indexer budget 2,048 tokens.
- MoE: 256 routed experts, top-8 routed experts per token plus one shared expert; intermediate dimension 512.
- Gated residual: four branches, low-rank dimension 256.
- Per-Layer N-gram Embedding (PLE): 10,000,000 base n-gram vocabulary, n-gram size 3, layer ID 2, split into 128 parts.
- MTP: one additional prediction layer.
- Vision encoder: 27 layers, hidden dimension 1,152, output dimension 2,048, 16 heads, patch size 16, temporal patch size 2.

The model is therefore not a conventional dense Transformer with only SwiGLU experts. The 40-layer GDN/QSA alternation, hyper-connections, PLE and multimodal vision path are part of its model behavior.

## Tokenizer and processor

The official repository includes:

- `encoding_qwen4.py` (reference encoding implementation),
- `tokenization_qwen4.py`,
- `tiktoken.model` (4.83 MB),
- `tokenizer_config.json`,
- `processing_qwen4.py`, `processor_config.json`, and `preprocessor_config.json`,
- `README-tokenizer.md`.

The official model card recommends the reference Qwen4 tokenizer/processor, which preserves the original BPE vocabulary and control-token IDs. It notes that the Jinja compatibility template may yield different token IDs even for equivalent formatted text. Vincent currently uses `VincentNeutralTokenizer`, a separate lossless byte-level BPE tokenizer with its own special tokens and ID space. Do not substitute tokenizer IDs or source embeddings without an explicit vocabulary/embedding alignment protocol.

## Tensor map and selective acquisition feasibility

The official Safetensors index contains fused expert tensors for each decoder layer, including:

- `model.language_model.layers.{i}.mlp.experts.gate_up_proj`
- `model.language_model.layers.{i}.mlp.experts.down_proj`
- `model.language_model.layers.{i}.mlp.gate.weight`
- `model.language_model.layers.{i}.mlp.shared_expert.*`

For layer 0, the index maps `gate_up_proj` to `model-00011-of-00033.safetensors` and `down_proj` to `model-00012-of-00033.safetensors`. Each visible shard is about 3.84 GB. The tensors are fused across experts rather than individually named per expert.

Using the declared hidden and intermediate dimensions, the expected per-expert SwiGLU slices are:
- fused gate/up: `[2 × 512, 2048]` = 2,097,152 coefficients;
- down: `[2048, 512]` = 1,048,576 coefficients;
- total per expert: **3,145,728 coefficients** (derived from config dimensions, not verified from downloaded tensor bytes).

The index establishes shard membership, not tensor byte offsets or content hashes. A genuinely selective one-expert extraction would require reading Safetensors headers, validating tensor metadata and offsets, then streaming only the exact byte ranges for the selected expert slices from the two source shards. No whole 114 GB model or full 3.84 GB shard download should be used merely to extract one expert. The existing public Vincent main does not expose a verified remote HTTP-range Safetensors extraction pipeline, so this operation was not attempted.

## Compatibility with Vincent native architecture

Current main inspected:

- `vincent/neural_fusion/vincent_native/architecture.py`
- `vincent/neural_fusion/vincent_native/alignment_and_compression.py`
- `vincent/neural_fusion/vincent_native/tokenizer.py`
- `vincent/native_expansion.py`
- `bridge/native_recovery.py`
- `scripts/vincent_native_v9b.py`
- `AGENTS.md`, `HANDOFF.md`, and permanent AIM documents.

What exists:
- `HeterogeneousPeerBranch` supports `swiglu_expert`, `matrix_proj` and `norm_spectral`.
- Its `swiglu_expert` loader expects three separate 2-D tensors named `gate_proj.weight`, `up_proj.weight`, `down_proj.weight`.
- The forward path is `SiLU(gate(x)) * up(x)`, then down projection.
- It stores imported peer weights as per-channel INT8 buffers or FP32 buffers.
- The bridges are initialized from spectral SVD of source weights, not paired source/student hidden-state activations.
- The current peer router is Vincent's own learned top-k router; it does not reproduce Qwen's per-layer router logits, expert selection, shared expert and balancing behavior.

Potentially reusable, but not yet implemented or validated:
- Split one selected expert's fused `gate_up_proj` into gate and up slices and map `down_proj` to the generic SwiGLU peer loader.
- Use an isolated 28th peer ID and a new candidate checkpoint namespace only after source bytes, exact shapes, hashes, precision and functional alignment are verified.

Important gaps:
- Current loader does not accept Qwen's fused 3-D expert tensors or preserve the source BF16 representation.
- A single expert branch is only a feed-forward specialist slice; it is not a complete Qwen4 model bank and cannot reproduce GDN/QSA, source routing, hyper-connections, PLE, shared expert, vision or MTP behavior.
- SVD-derived bridges alone are not evidence of function-preserving transfer. The current repository's native peer loader does not demonstrate a Qwen4 source forward/hidden-state calibration path.
- The 27-bank reference architecture and Qwen480 research are explicitly protected as immutable reference assets. This task's new owner instruction permits researching an additional isolated Qwen4 bank; it does not authorize modifying or replacing those assets.

## Proposed safe candidate design (not implemented)

1. Pin the exact official revision and license receipt; store only source metadata and hashes in the candidate manifest.
2. Choose a bounded expert/layer scope only after a preregistered source activation and task-relevance study. Do not choose an arbitrary expert based solely on index.
3. Implement a streaming Safetensors range reader that reads only header metadata and exact tensor byte ranges, verifies the whole header, byte ranges, source revision and source tensor SHA-256, and rejects malformed/overlapping/out-of-bounds ranges. Do not download full shards.
4. Implement explicit fused gate/up splitting and source dtype/scale semantics. Do not silently quantize BF16 to INT8; measure quantization error against FP32/BF16 reference.
5. Build a paired source-activation corpus from a validated Qwen4 source execution path and Vincent candidate activations, with disjoint calibration and held-out evaluation. If source execution cannot be provided within the no-cost/no-GPU constraints, stop before import rather than claiming semantic alignment.
6. Add the Qwen4 expert as an isolated peer in a candidate-only graph/checkpoint. Keep the 27-peer parent immutable. Verify restore, tensor hashes, exact inventory, routing isolation, and omission ablation.
7. Compare baseline 27-peer and candidate 28-peer models with matched prompts, data, seeds, token/step/CPU-hour budgets. Evaluate held-out reasoning, coding and knowledge tasks, retention of existing domains, route entropy/load balance, interference, wall time, CPU-hours, peak RSS and checkpoint overhead.
8. Promotion requires the existing independent scientific acceptance and checkpoint CAS/rollback gates. Speed or coefficient growth alone is not sufficient.

## Actual evidence

| Measurement | Result |
|---|---|
| Official source/license/revision | Verified; Apache-2.0; revision `c93e56b88723044caa5fb44d752795e41f7a0cc8` |
| Official config/tokenizer/index | Verified from public repository |
| Total weight size | 113,646,523,896 bytes |
| Safetensors shards | 33 |
| Candidate expert tensor shapes | Derived from config; not byte-verified |
| Source shards downloaded | 0 |
| Source tensors acquired | 0 |
| Source tensor SHA-256 | None; no tensor bytes acquired |
| Imported coefficients | **0** |
| Qwen4 candidate peer/bank created | No |
| 28th-bank checkpoint | None |
| Checkpoint receipts / writes | 0 / 0 |
| Existing 27-bank checkpoint mutation | 0 |
| Batch 3 jobs changed or submitted | 0 |
| Other existing banks changed | 0 |
| Functional/adaptive routing tests | Not run; no Qwen4 candidate |
| Interference/retention/intelligence tests | Not run; no Qwen4 candidate |
| Matched CPU training benchmark | Not run; no Qwen4 candidate |
| Paid resources / GPU | 0 / 0 |

## Blockers

- No verified source range-extraction pipeline in current main.
- No Qwen4-specific fused-expert tensor adapter in Vincent's native peer loader.
- No paired Qwen4 source activation/hidden-state path for functional bridge calibration.
- No safe candidate checkpoint lineage or public model inventory manifest in current main to extend.
- No imported tensors or candidate to test under the existing scientific acceptance gates.

**Verdict:** Qwen4-35B-A3B is available, officially open-weight and Apache-2.0 licensed. It is a credible source for a new isolated specialist peer, but the requested native bank is not integrated. The correct current inventory remains 27 banks and 617,426,443 semantic coefficients. The target of 28 banks remains a candidate objective, not an achieved state. Do not promote or claim intelligence improvement.
