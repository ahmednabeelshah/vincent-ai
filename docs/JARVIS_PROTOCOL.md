# Jarvis A10G benchmark protocol

Isolated scaffold only. Verified upstream reference at drafting: main
`5c761bb1d68caf8c03b69501bcccb3d81cb69dfb`. No Vincent imports, changes,
deployment, scheduler, GPU launch or promotion. Do not push without owner authorization.

## Hardware and baseline

One existing authorized NVIDIA A10G (24 GB, SM86); BF16 compute, NF4
double-quantized QLoRA, rank 32, alpha 64, paged AdamW 8-bit, microbatch 1,
accumulation 16, length 1024, gradient checkpointing, FP8 disabled.
Owner-supplied historical v0 reference: 21.19 GiB and approximately
50 seconds/step; unverified here, not a measurement from this scaffold.

Use local safetensors and tokenized JSONL (input_ids and labels, with -100
for masked labels). Model, dataset, retention and candidate output must be
separate Unity Catalog /Volumes paths. No installs/downloads by code; dependency
compatibility must be checked on the target runtime. Only enable gpu_authorized
after explicit free-GPU authorization and confirmed existing capacity.

## Ordered arms

| Arm | Plan | Current implementation |
| --- | --- | --- |
| v0 | NF4 QLoRA | Baseline runner; target runtime not tested |
| v1 | Liger fused linear CE plus vision bypass | Gated; integration pending |
| v2 | FlashAttention-2 for 16 gated attention blocks, fused DeltaNet for 48 gated DeltaNet blocks | Gated; backend and dispatch validation pending |
| v3 | Packed sequences with recurrent and causal-conv resets at cu_seqlens boundaries | Boundary metadata and independent-segment oracle implemented; fused training pending |
| v4 | rsLoRA and J-FGPR / Q-GaLore rank sweeps | Gated; optimizer compatibility and sweep implementation pending |
| v5 | MAAE INT8 SwiGLU checkpointing | Gated; actual backward implementation pending |

Vision bypass must be model-class-specific and tested only on text examples.
Baseline excludes vision/visual/MTP modules from LoRA and sends no image inputs;
it does not globally patch or remove the tower. v1 must separately confirm
forward, gradient and dispatch parity before enabling a bypass.

For v2 require profiler-confirmed backend execution, not merely installed
packages. v3 must reset recurrent and causal-convolution states independently
at every cu_seqlens boundary, restart position IDs, mask cross-document
next-token labels and match an independently evaluated un-packed control in
forward and adapter gradients. The reference helper does not claim fused CUDA.
For v4 compare matching parameter/rank budgets; isolate full-weight Q-GaLore
from adapter adaptation if incompatible. v5 must quantify activation error and
gradient drift and validate held-out quality and retention before composition.
Full-parameter ABFT/BAdam/QTWE and experimental INT2–INT4 activation compression
are intentionally excluded from v0–v5.

## Evidence and execution gates

- Fix immutable source/model/data identities, split, seeds, token budget and
  training settings; record compatible dependency versions and actual dispatch.
- Use disjoint training/held-out/retention data and same seed across arms.
- Record measured synchronized step time, allocated/reserved CUDA peak bytes,
  actual input and supervised tokens per second, loss and gradient cosine.
  Gradient cosine is null until matched pre-update gradients are compared.
- Report initialization/warm-up separately from steady state. Never infer
  throughput from the historical owner-supplied reference.
- Require numerical parity followed by matched learning/retention and multiple
  seeds before any optimization is chosen. No automatic promotion.
- Baseline has a cooperative 45-minute budget, not a guaranteed process kill;
  no checkpoint writes or resumption are implemented by the starter.
- Disabled, unimplemented, authorization required, OOM, error and budget stop
  are distinct from SCREEN_COMPLETE. No fabricated benchmark metrics.
