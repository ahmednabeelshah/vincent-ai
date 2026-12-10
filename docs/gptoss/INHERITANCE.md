# GPT-OSS-20B: engineering inheritance from the Qwen3-32B work (G01)

This is **engineering inheritance**: code, procedures, tests and lessons. No
neural knowledge moves from Qwen3-32B to GPT-OSS-20B through anything listed here.
Knowledge transfer happens only through the distillation framework
(`vincent/distill_xarch/`, gate G16) once a trained Qwen checkpoint exists.

Audit basis: branch `claude/gpt-oss-20b` forked from `5e60ed7` (the repaired RTX
placement, merged to `main` as PR 1). I also read the remote heads of
`dev/rtx6000-final-readiness` (`68ce556`), `dev/vincent-gpu-mcp-v8` (GPU MCP server,
not modified), `dev/quant-dataset-repair`, `audit/v7-exact-tokenizer` and the
`HANDOFF.md` failure history.

## How to read the matrix

Each Qwen-side asset is classified one of four ways:
- **Reused**: imported as-is.
- **Adapted**: the same idea, new code that handles GPT-OSS specifics.
- **Replaced**: the Qwen mechanism is wrong for GPT-OSS.
- **Incompatible**: does not apply at all.

## Model and numerics

| Qwen-side asset | Class | GPT-OSS treatment and reason |
|---|---|---|
| NF4 QLoRA via bitsandbytes (`v5_offload`, `v7_memory`) | **Replaced** | The experts ship as MXFP4: E2M1 values with an E8M0 scale per 32-value block. Re-quantizing them to NF4 would add a second quantization error on top of the official one. A10G path: keep MXFP4 resident and dequantize only the selected experts (`vincent/gptoss/mxfp4.py`). RTX path: dequantize to BF16 once (~42 GB). |
| PEFT LoRA on `nn.Linear` | **Adapted** | Attention q/k/v/o are `nn.Linear` with biases, so PEFT-style LoRA applies there. Experts are fused 3-D parameters (`gate_up_proj [E,H,2I]`, `down_proj [E,I,H]`), which standard LoRA cannot wrap. We use our own per-expert low-rank adapters (`vincent/gptoss/adapters.py`). |
| FP32 head + chunked CE (`supervised_head_loss`) | **Adapted** | The vocabulary is 201,088 (vs 151,936). The idea is kept: chunked CE over assistant tokens only. `lm_head` stays unquantized, per the official `modules_to_not_convert`. |
| Placement-equivalence check (`gpu_readiness.resident`) | **Adapted** | The lesson of GPU run 99030978833817 is inherited. Readiness must measure the exact placement, precision and inputs used in training. GPT-OSS receipts bind all of these (`vincent/gptoss/receipts.py`, G11). |
| ieee-FP32 matmul context (`resident.ieee_fp32`) | **Reused** | Imported directly. |
| Qwen chat template / `encode_chat` | **Replaced** | GPT-OSS uses the harmony format (`<\|start\|>role<\|message\|>…<\|end\|>`, channels `analysis`/`final`). See `vincent/gptoss/harmony.py`. |
| Tokenizer pin audit (`audit/v7-exact-tokenizer`) | **Adapted** | Same idea: pin `tokenizer_config.json` and the chat template by sha256 (`configs/gptoss/gpt_oss_20b/PROVENANCE.json`). `tokenizer.json` could not be fetched here; it is verified on the GPU host. |
| Rotary / QK-norm specifics | **Incompatible** | GPT-OSS has no QK-norm. It uses YaRN (factor 32, theta 150k), attention sinks and alternating sliding (128)/full layers. |

## Training infrastructure

| Qwen-side asset | Class | GPT-OSS treatment and reason |
|---|---|---|
| `AdapterCheckpointStore` (resume, RNG, optimizer) | **Adapted** | Same semantics: atomic save, sha-bound manifest, RNG restore, optimizer restore. The adapter state dict now includes expert-adapter tensors (`vincent/gptoss/checkpoint.py`). |
| Sequential packing with document isolation | **Adapted** | Isolation must also hold under sliding-window layers and sinks. The packer emits per-document position ids and a block-diagonal mask, and is tested so that tokens never attend across documents. |
| Memory estimators (`gpu_readiness.profiles`) | **Adapted** | The MoE estimate is new: resident experts in MXFP4 vs BF16, routed activation memory, router logits, and the 201k-vocab head chunking (`vincent/gptoss/memory.py`). |
| Conservative/optimized profiles | **Adapted** | `configs/gptoss/*.yaml`. Thresholds are taken from the Qwen readiness work unchanged (1e-3 relative L2, 4× control, 1e-4 loss). None are relaxed. |
| Receipts (code digest, fingerprint, 14-day expiry, simulation rejection) | **Adapted** | Extended to bind the model revision, commit, source digests, dependency versions, hardware, precision, placement, optimizer, offload, thresholds, dataset sha, input characteristics and the exact training config. |
| Termux GPU controller / V8 notebook | **Adapted** | The structure is reused for `notebooks/vincent_gptoss_20b_v1.ipynb` (DRY_RUN default, guards, receipts). The existing V8 notebook and controller are untouched. |
| Early stopping / validation selection (V7) | **Adapted** | Same policy (validation-loss patience, best-checkpoint selection), re-implemented for the new adapters without touching `vincent/quant/training/*`. |

## Data and evaluation

| Qwen-side asset | Class | GPT-OSS treatment and reason |
|---|---|---|
| Quant task generators (8 families) and frozen test v1 | **Reused** (read-only) | The frozen sets are the common yardstick for Qwen, GPT-OSS and fused models. They are never modified. |
| New verified families | **Adapted** | `vincent/quantlab/`, with a contamination check against the frozen sets that must pass before writing. |
| `vincent.quant.evaluation` (paired McNemar, bootstrap CI, per-family guards) | **Reused** | Wrapped by `vincent/gptoss/evaluation.py`, which reports engineering correctness, GPU readiness, learned intelligence and trading performance as separate axes. |
| Contamination checks | **Reused** | `vincent.quant.evaluation.contamination`. |

## Verified lessons carried over

1. A readiness check that passes on a different configuration from the one used in training is worthless. Bind every receipt to the exact configuration.
2. The equivalence bound `max(1e-3, 4×control)` can widen when the control is noisy. GPT-OSS receipts record `bound_source` and reject a widened bound unless the receipt also contains a noise-floor measurement.
3. Line numbers in `HANDOFF.md` are cited by a claims audit. Append new sections at the end only.
4. Some tests pass only on transformers 5.8.1 and fail on 5.26 (the backward_end issue). The GPT-OSS code is tested on 5.26 (installed), which is the release that ships `GptOss`.
