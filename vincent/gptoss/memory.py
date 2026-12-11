"""Analytic GPU memory and compute estimates for GPT-OSS-20B adapter training (G10).

Every number here is an ESTIMATE from the pinned architecture and a profile; nothing
has been measured on a GPU. The estimator is checked on CPU against exact tensor
byte counts of tiny models (weights, packed experts, adapter state), which validates
the accounting terms but not the activation/overhead constants on real kernels.

Terms (bytes):
  non_expert_weights   embeddings, attention, router, norms, expert biases, lm_head (BF16)
  expert_weights       MXFP4 packed (blocks + scales) or BF16 dequantized
  expert_transient     dequantizing one expert's gate_up (the larger projection): uint8 unpacking with
                       FP32 lookups, then the BF16 weight; 6.2x the BF16 weight measured on CPU, budget 7x
  adapter_state        trainable params x (param + grad + Adam m + Adam v) bytes; on GPU or CPU
  checkpointed_inputs  gradient checkpointing keeps each layer's input: L x B x T x H x 2
  layer_recompute      peak inside one recomputed layer (attention scores incl. sink column,
                       q/k/v/o, routed expert intermediates for B*T*k assignments). Eager attention
                       holds ~10 bytes per [B, heads, T, T+1] score element (9.1 measured on CPU in
                       BF16, forward + backward); chunked_eager holds one block (16 bytes per block
                       element, 12.6 measured) plus per-token tensors (FP32 key/value gradient
                       accumulators, repeated k/v, dq: 24 bytes per B*heads*T*head_dim).
  logits               token CE. The trainer's default computes all positions at once: BF16 logits,
                       their FP32 copy and log-softmax, then FP32 gradients, ~12 bytes per logit
                       element (12.0 measured on CPU). With a loss chunk only one block is live (12.0).
                       (Up to this branch the estimator assumed a 1024-token chunk that the trainer
                       never used; the unchunked term is the corrected one.)
  runtime_overhead     CUDA context + allocator slack (fixed + fraction)

The reference path of the equivalence receipt runs without recomputation. With
``reference_offload`` its saved activations live in host memory (``reference_host_gib``)
and the card holds one layer's working set (``reference_path_gib``).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Optional

from vincent.gptoss.adapters import AdapterConfig, trainable_parameter_plan
from vincent.gptoss.spec import GptOssSpec, pinned_spec

GiB = 1024 ** 3


@dataclass
class MemoryPlan:
    expert_storage: str = "bf16"          # "bf16" (dequantized once) or "mxfp4" (packed, routed dequant)
    seq_len: int = 2048
    micro_batch: int = 1
    gradient_checkpointing: bool = True
    optimizer_on_gpu: bool = True
    attention: str = "eager"              # eager materializes [B, heads, T, T+1] scores; chunked_eager one block
    score_elems: int = 1 << 25            # chunked_eager block size in score elements
    ce_chunk: Optional[int] = None        # None: the trainer's unchunked loss
    reference_offload: bool = False       # equivalence reference path keeps saved activations in host memory
    context_overhead_gib: float = 1.5
    fragmentation: float = 0.10

    def to_json(self):
        return asdict(self)


def estimate(plan: MemoryPlan, adapters: AdapterConfig, spec: Optional[GptOssSpec] = None) -> Dict:
    spec = spec or pinned_spec()
    c = spec.counts()
    B, T, H = plan.micro_batch, plan.seq_len, spec.hidden_size
    L, I, k, E = spec.num_hidden_layers, spec.intermediate_size, spec.num_experts_per_tok, spec.num_local_experts
    heads, kvh, hd = spec.num_attention_heads, spec.num_key_value_heads, spec.head_dim
    bf16 = 2

    non_expert = c["bf16_parameters_in_checkpoint"] * bf16
    if plan.expert_storage == "bf16":
        experts = c["mxfp4_quantized_parameters"] * bf16
        transient = 0
    elif plan.expert_storage == "mxfp4":
        experts = spec.checkpoint_bytes()["u8_bytes"]
        transient = 7 * H * 2 * I * bf16                     # one projection at a time (memtrace: 6.2x)
    else:
        raise ValueError(f"unknown expert storage {plan.expert_storage!r}")

    trainable = trainable_parameter_plan(spec, adapters)["total"]
    adapter_state = trainable * (4 + 4 + 4 + 4)              # fp32 param, grad, Adam m, v
    adapter_gpu = adapter_state if plan.optimizer_on_gpu else trainable * (4 + 4)

    tokens = B * T
    if plan.gradient_checkpointing:
        ckpt = L * tokens * H * bf16
        layers_live = 1
    else:
        ckpt = 0
        layers_live = L
    if plan.attention == "eager":
        scores = B * heads * T * (T + 1) * 10
    elif plan.attention == "chunked_eager":
        rows = min(T, max(1, plan.score_elems // (B * heads * (T + 1))))
        scores = B * heads * rows * (T + 1) * 16 + B * heads * T * hd * 24
    else:
        raise ValueError(f"unknown attention {plan.attention!r}")
    qkvo = tokens * (heads * hd + 2 * kvh * hd + heads * hd) * bf16 * 2
    moe = tokens * k * (2 * I + I + H) * bf16 * 2 + tokens * E * 4
    norms_resid = tokens * H * bf16 * 6
    layer_peak = (scores + qkvo + moe + norms_resid) * layers_live
    ce_rows = tokens if plan.ce_chunk is None else min(plan.ce_chunk, tokens)
    logits = ce_rows * spec.vocab_size * 12 + tokens * H * 4

    subtotal = non_expert + experts + transient + adapter_gpu + ckpt + layer_peak + logits
    total = subtotal * (1 + plan.fragmentation) + plan.context_overhead_gib * GiB
    terms = {"non_expert_weights": non_expert, "expert_weights": experts, "expert_transient": transient,
             "adapter_state_on_gpu": adapter_gpu, "checkpointed_inputs": ckpt, "layer_recompute_peak": layer_peak,
             "logits_chunk": logits}
    flops_fwd = 2 * c["active_per_token"]["excluding_input_embedding"] * tokens + \
        sum(2 * B * heads * hd * T * min(T, spec.sliding_window if t == "sliding_attention" else T) * 2
            for t in spec.layer_types)
    train_factor = 4 if plan.gradient_checkpointing else 3   # fwd + bwd (2x) + recompute fwd
    # reference path (no recomputation): every layer's saved activations, offloaded or on the card
    saved_per_layer = qkvo + moe + norms_resid + (B * heads * T * (T + 1) * bf16 if plan.attention == "eager" else 0)
    one_layer = scores + qkvo + moe + norms_resid
    ref_resident = non_expert + experts + transient + adapter_gpu + logits
    if plan.reference_offload:
        ref_gpu, ref_host = ref_resident + 2 * one_layer, L * saved_per_layer
    else:
        ref_gpu, ref_host = ref_resident + L * saved_per_layer + one_layer, 0
    return {"plan": plan.to_json(), "adapters": adapters.to_json(), "trainable_parameters": trainable,
            "terms_gib": {k_: v / GiB for k_, v in terms.items()},
            "total_gib": total / GiB, "status": "ESTIMATE (analytic; not measured on GPU)",
            "reference_path_gib": (ref_gpu * (1 + plan.fragmentation)) / GiB + plan.context_overhead_gib,
            "reference_host_gib": ref_host / GiB,
            "flops_per_step": flops_fwd * train_factor,
            "adapter_state_cpu_gib": 0.0 if plan.optimizer_on_gpu else trainable * 8 / GiB}


def fits(est: Dict, card_gib: float, stop_fraction: float) -> Dict:
    budget = card_gib * stop_fraction
    return {"budget_gib": budget, "estimate_gib": est["total_gib"], "fits": est["total_gib"] <= budget,
            "headroom_gib": budget - est["total_gib"]}


def step_time_bounds(est: Dict, peak_tflops: float, mfu_range=(0.15, 0.45)) -> Dict:
    """Very rough wall-clock bounds per optimizer step from FLOPs at an assumed utilization range."""
    f = est["flops_per_step"]
    return {"seconds_optimistic": f / (peak_tflops * 1e12 * mfu_range[1]),
            "seconds_pessimistic": f / (peak_tflops * 1e12 * mfu_range[0]),
            "assumed_peak_tflops": peak_tflops, "assumed_mfu": list(mfu_range), "status": "ESTIMATE"}
