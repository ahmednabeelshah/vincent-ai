# Qwen3-Coder-480B-A35B-Instruct lossless streaming inference (research)

Branch: `research/qwen3-coder-480b-streaming-20261219`. No production, no main merge, no GPU, no paid services.

## What this is

A byte-range streaming executor for the original BF16 weights of `Qwen/Qwen3-Coder-480B-A35B-Instruct`,
pinned to revision `9d90cf8fca1bf7b7acca42d3fc9ae694a2194069` (HF API sha and `x-repo-commit` header agree).
The model is never downloaded as whole shards and never instantiated: each tensor is fetched by HTTP `Range`
from the signed CDN URL, executed, and dropped.

* `q480/rangeio.py`: pinned-revision resolver, safetensors header parser with coverage/size validation,
  coalesced range reads, LRU RAM cache, background prefetch, SHA-256 ledger, optional double-fetch verification.
* `q480/engine.py`: native Qwen3-MoE forward (RMSNorm, GQA with q/k norm, RoPE theta 1e7, KV cache,
  softmax-then-top-8 routing with renormalisation, SwiGLU experts executed one at a time in ascending expert order,
  `index_add_` accumulation in BF16, final norm, lm_head), per-layer resumable checkpoints.
* `q480/official_ref.py`: drives the official `transformers` 4.57.1 `Qwen3Moe*` modules (meta device plus
  `load_state_dict(assign=True)`, lazy experts) with the same streamed tensors to prove numerical parity per layer.
* `q480/tinyfix.py`, `tests/`: tiny-config model written by `save_pretrained`, served by a local range server;
  bit-exactness against the official `Qwen3MoeForCausalLM` (logits, 6-token greedy generation with KV cache,
  checkpoint resume), router and expert and layer parity, stage-runner smoke tests.
* `run_stage.py`: real-weight stages `retrieval`, `router`, `expert`, `layer`, `full`.
* `ci_run.py` + `requests/*.json`: a committed request file triggers one stage on a free GitHub Actions runner
  (workflow `qwen480-streaming.yml`); results are posted to receipt issue 19 and committed under `docs/qwen480/receipts/`.

## Integrity model

Hugging Face publishes only whole-file LFS SHA-256 values, not per-tensor hashes. Evidence used:
header structure validation for all 241 shards (offsets contiguous, sizes equal shape x dtype, header coverage equals
`x-linked-size`), union of tensor names equals the index, sum of bytes equals `metadata.total_size`,
double independent fetch with fresh CDN resolution for sampled tensors, recorded per-tensor SHA-256, and one full shard
streamed through the same range client and compared with its LFS SHA-256.

## Claims policy

"Lossless" is claimed only as: bit-identical to the official BF16 `transformers` modules on identical weights and
inputs, for the layers and tokens actually measured (receipts). The full 480B model cannot be instantiated in the
official implementation on a 16 GB runner, so end-to-end official logits are not available for comparison.
