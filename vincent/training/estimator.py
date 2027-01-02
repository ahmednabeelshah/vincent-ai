"""GPU memory / time estimator for decoder LLMs (dense + MoE) on a fixed-VRAM GPU. Torch-free.

Memory model (bytes), per GPU, no sharding:
  weights      = N_params * bytes(dtype)                              (4-bit: 0.5 B + 0.0625 B/param block scales ≈ 0.5625 B)
  grads        = N_trainable * bytes(grad dtype)
  optimizer    = N_trainable * (8 B for AdamW fp32 m,v | 2 B for 8-bit Adam)  [+ 4 B fp32 master copy if full-FT in bf16 mixed]
  activations  = L * B * S * H * c_act * bytes  (c_act ≈ 34 without checkpointing [Korthikanti et al.], ≈ 2 with full
                 per-layer checkpointing + one-layer recompute working set), + logits B*S*V*(2+4) bytes (bf16 logits + fp32 loss)
  KV/others    = framework overhead 6% + CUDA context 1.5 GB
Time model: tokens*6*N_active FLOPs (fwd+bwd; +2*N for recompute when checkpointing; LoRA backward skips weight-grad of
frozen weights ≈ 4*N), at MFU * peak_flops. ALL OUTPUTS ARE ESTIMATES until calibrated by a profiled dry run on the real GPU
(`notebooks/00_env_check` prints the measured numbers to compare).
Model specs are from public model cards (as recalled; verify against config.json via `spec_from_hf_config`).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, Optional


@dataclass
class ModelSpec:
    name: str
    layers: int
    hidden: int
    heads: int
    kv_heads: int
    head_dim: int
    ffn: int                  # dense intermediate, or per-expert intermediate for MoE
    vocab: int = 151936
    n_experts: int = 0
    top_k: int = 0
    shared_ffn: int = 0
    tie_embeddings: bool = False

    def params(self) -> Dict[str, float]:
        d, L = self.hidden, self.layers
        attn = d * self.heads * self.head_dim + 2 * d * self.kv_heads * self.head_dim + self.heads * self.head_dim * d
        if self.n_experts:
            ffn_total = self.n_experts * 3 * d * self.ffn + d * self.n_experts
            ffn_active = self.top_k * 3 * d * self.ffn + d * self.n_experts
        else:
            ffn_total = ffn_active = 3 * d * self.ffn
        emb = self.vocab * d * (1 if self.tie_embeddings else 2)
        norms = L * (2 * d + 2 * self.head_dim) + d
        total = L * (attn + ffn_total) + emb + norms
        active = L * (attn + ffn_active) + emb + norms
        return {"total": total, "active": active, "attn_per_layer": attn}


SPECS: Dict[str, ModelSpec] = {s.name: s for s in [
    ModelSpec("Qwen3-0.6B", 28, 1024, 16, 8, 128, 3072, tie_embeddings=True),
    ModelSpec("Qwen3-1.7B", 28, 2048, 16, 8, 128, 6144, tie_embeddings=True),
    ModelSpec("Qwen3-4B", 36, 2560, 32, 8, 128, 9728, tie_embeddings=True),
    ModelSpec("Qwen3-8B", 36, 4096, 32, 8, 128, 12288),
    ModelSpec("Qwen3-14B", 40, 5120, 40, 8, 128, 17408),
    ModelSpec("Qwen3-32B", 64, 5120, 64, 8, 128, 25600),
    ModelSpec("Qwen3-30B-A3B", 48, 2048, 32, 4, 128, 768, n_experts=128, top_k=8),
    ModelSpec("Qwen3-235B-A22B", 94, 4096, 64, 4, 128, 1536, n_experts=128, top_k=8),
]}

BYTES = {"fp32": 4.0, "bf16": 2.0, "fp16": 2.0, "int8": 1.0, "nf4": 0.5625}
GPU_PRESETS = {"rtx_pro_6000_blackwell": {"vram_gb": 96.0, "bf16_tflops": 500.0, "note": "dense bf16 peak ~ order of 500 TFLOPS (spec-sheet, verify)"}}


@dataclass
class TrainPlan:
    method: str = "qlora"            # full | lora | qlora
    weight_dtype: str = "bf16"       # ignored for qlora (nf4)
    seq_len: int = 4096
    micro_batch: int = 1
    grad_ckpt: bool = True
    lora_r: int = 64
    lora_targets: str = "all_linear"  # attn_only | all_linear
    optimizer: str = "adamw"          # adamw | adamw8bit
    master_fp32: bool = True          # full FT mixed precision keeps fp32 master weights


def lora_params(spec: ModelSpec, r: int, targets: str) -> float:
    d, L = spec.hidden, spec.layers
    qo = r * (d + spec.heads * spec.head_dim) * 2
    kv = r * (d + spec.kv_heads * spec.head_dim) * 2
    attn = qo + kv
    if targets == "attn_only" or spec.n_experts:
        return L * attn                      # MoE: adapt attention only (experts are 128 small matrices)
    return L * (attn + 3 * r * (d + spec.ffn))


def estimate_memory(spec: ModelSpec, plan: TrainPlan, vram_gb: float = 96.0) -> Dict[str, Any]:
    P = spec.params()
    N = P["total"]
    wb = BYTES["nf4"] if plan.method == "qlora" else BYTES[plan.weight_dtype]
    weights = N * wb
    if plan.method == "full":
        trainable, grads = N, N * 2.0
        opt = N * (2.0 if plan.optimizer == "adamw8bit" else 8.0) + (N * 4.0 if plan.master_fp32 else 0.0)
    else:
        trainable = lora_params(spec, plan.lora_r, plan.lora_targets)
        grads = trainable * 4.0
        opt = trainable * (2.0 if plan.optimizer == "adamw8bit" else 8.0)   # adapters are fp32 themselves: no master copy
        weights += trainable * 4.0                                           # (was counted twice: here and in opt)
    tokens = plan.micro_batch * plan.seq_len
    act_c = 2.0 if plan.grad_ckpt else 34.0
    act = spec.layers * tokens * spec.hidden * act_c * 2.0
    if plan.grad_ckpt:
        act += tokens * (spec.hidden * 34.0 + spec.ffn * 6.0) * 2.0           # one-layer recompute working set
    act += tokens * spec.vocab * 6.0                                          # logits bf16 + fp32 loss path
    sub = weights + grads + opt + act
    total = sub * 1.06 + 1.5 * 2 ** 30
    gb = total / 2 ** 30
    return {"model": spec.name, "method": plan.method, "params_B": round(N / 1e9, 2), "active_params_B": round(P["active"] / 1e9, 2),
            "trainable_M": round(trainable / 1e6, 1), "gb": {"weights": round(weights / 2 ** 30, 1), "grads": round(grads / 2 ** 30, 1),
            "optimizer": round(opt / 2 ** 30, 1), "activations": round(act / 2 ** 30, 1), "total": round(gb, 1)},
            "fits": gb <= vram_gb * 0.95, "headroom_gb": round(vram_gb - gb, 1)}


def estimate_time(spec: ModelSpec, plan: TrainPlan, tokens: float, peak_tflops: float = 500.0, mfu: float = 0.30) -> Dict[str, Any]:
    P = spec.params()
    n = P["active"]
    flops_per_tok = (6.0 if plan.method == "full" else 4.0) * n + (2.0 * n if plan.grad_ckpt else 0.0)
    if plan.method == "qlora":
        flops_per_tok *= 1.15                                                  # dequantisation overhead (rough)
    secs = tokens * flops_per_tok / (peak_tflops * 1e12 * mfu)
    return {"tokens": tokens, "flops_per_token": flops_per_tok, "hours": round(secs / 3600, 2), "mfu_assumed": mfu,
            "tokens_per_s": round(tokens / secs, 1)}


def max_micro_batch(spec: ModelSpec, plan: TrainPlan, vram_gb: float = 96.0) -> int:
    best = 0
    for mb in range(1, 65):
        if estimate_memory(spec, TrainPlan(**{**asdict(plan), "micro_batch": mb}), vram_gb)["fits"]:
            best = mb
        else:
            break
    return best


def spec_from_hf_config(cfg: Dict[str, Any], name: str = "custom") -> ModelSpec:
    hd = cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"]
    ne = cfg.get("num_experts") or cfg.get("num_local_experts") or 0
    return ModelSpec(name, cfg["num_hidden_layers"], cfg["hidden_size"], cfg["num_attention_heads"], cfg.get("num_key_value_heads", cfg["num_attention_heads"]),
                     hd, cfg.get("moe_intermediate_size") if ne else cfg["intermediate_size"], cfg.get("vocab_size", 151936), ne,
                     cfg.get("num_experts_per_tok", 0) if ne else 0, tie_embeddings=cfg.get("tie_word_embeddings", False))
