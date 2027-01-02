"""Memory + throughput model for training and inference. Pure python, estimates only (nothing measured on a GPU).

Extends (does not modify) `vincent.training.estimator`: reuses ModelSpec / SPECS / lora_params (incl. the LoRA optimizer double-count fix).

Training memory (bytes / GPU), n = n_gpus, zero in {0,1,2,3}:
  weights  = layer_params*wbytes(dtype) + emb_params*2 (embeddings / lm_head stay bf16 when the body is quantised); /n if zero=3
             (full FT bf16: +fp32 master 4 B/param under plain AdamW; /n for zero>=1)
  grads    = full: N*2 (/n if zero>=2) ; lora: trainable*4 (fp32 adapters)
  optim    = adamw 8 B/param, adamw8bit 2 B/param (/n if zero>=1 for full FT); paged_* : state lives in host RAM, GPU term = 0 (assumes paging
             only transiently spills; throughput pays 2*state/PCIe per optimizer step)
  acts     = tokens * per_layer_bytes * L   (none)     ; selective: same minus the S^2 attention-core term ; full: tokens*L*2h + one-layer set
             per_layer elems (Qwen3, derived from the HF module graph, calibrated on a tiny CPU model, see calib.py):
               attn = 2h + 4*nq + 4*nkv  (norm in/out, q,k,v, q/k-norm in, rope out, attn out) ; mlp = 2h + 4f  (MoE: top_k*(h+4f)+E)
               eager attention adds 3*heads*S elems/token (softmax in/out); flash/SDPA-flash adds ~0.
             Korthikanti et al. 2022 reference: 34*h bytes/token/layer + 5*heads*S bytes (no flash), for MHA, ffn=4h, bf16.
  logits   = tokens*V*6 B (bf16 logits + fp32 loss) unless chunked_loss
  total    = (sum)*1.06 + 1.5 GiB CUDA context ; fits if <= 0.95*VRAM
Time: flops/token = k*N_matmul + attn ; k=6 full, 4 lora (no weight-grad of frozen W), +2 recompute under full ckpt; attn fwd = 2*L*nq*S (causal),
x3 fwd+bwd. rate = peak_bf16 * MFU * precision_speed(dtype) * small_batch_factor ; FP8 uses gpu.fp8_speedup. Offload / sharding add PCIe or link
transfer time with 80% overlap (t = max(c,x)+0.2*min(c,x)). Packing raises *useful* token fraction from mean_len/seq to ~0.98.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Any, Dict, Optional

from ..estimator import ModelSpec, SPECS, lora_params
from .hw import GPU, PREC_SPEED, PREC_WBYTES, supports_dtype

GiB = 2.0 ** 30
ALL_SPECS: Dict[str, ModelSpec] = dict(SPECS)
ALL_SPECS["Generic-70B"] = ModelSpec("Generic-70B", 80, 8192, 64, 8, 128, 28672, vocab=128256)   # Llama-70B-like dims (GQA 64/8)


@dataclass
class Plan:
    method: str = "lora"          # full | lora | qlora
    dtype: str = "bf16"           # base weight storage/compute: bf16 | fp8 | int8 | nf4 (nf4 <=> qlora)
    ckpt: str = "full"            # none | selective | full
    optimizer: str = "adamw"      # adamw | adamw8bit | paged_adamw8bit
    seq_len: int = 4096
    micro_batch: int = 1
    accum: int = 1
    lora_r: int = 64
    lora_targets: str = "all_linear"
    flash: bool = True
    chunked_loss: bool = False
    offload_act: bool = False     # checkpointed activations parked in host RAM
    offload_weights: bool = False  # layer weights streamed from host RAM (keeps 2 layers on GPU)
    zero: int = 0                 # 0 none | 1 | 2 | 3 (=FSDP full shard)
    n_gpus: int = 1
    packing: bool = True
    mean_len: int = 1024          # mean sample length (only matters when packing=False)


def valid(plan: Plan, gpu: GPU) -> Optional[str]:
    """Return a reason string if the plan is structurally invalid, else None."""
    if not supports_dtype(gpu, plan.dtype):
        return f"{plan.dtype} unsupported on {gpu.arch} (no FP8 tensor cores)"
    if (plan.method == "qlora") != (plan.dtype == "nf4"):
        return "nf4 <=> qlora"
    if plan.method == "full" and plan.dtype in ("int8", "nf4"):
        return "full FT needs bf16/fp8 weights"
    if plan.zero and plan.n_gpus == 1:
        return "zero needs n_gpus>1"
    if plan.zero == 1 and plan.method != "full":
        return "zero1 only meaningful for full FT"
    return None


def _act_per_layer_elems(s: ModelSpec, seq: int, flash: bool, ckpt: str) -> float:
    nq, nkv, h = s.heads * s.head_dim, s.kv_heads * s.head_dim, s.hidden
    attn = 2 * h + 4 * nq + 4 * nkv
    attn += (2 * h + nq + nkv) + (nq + nkv)       # HF eager-PyTorch extras: fp32 RMSNorm upcast copies (x2 elems) + rotate_half copies (calib.py)
    mlp = 2 * h + (1.4 * s.top_k * (h + 4 * s.ffn) + s.n_experts if s.n_experts else 4 * s.ffn)
    core = 0 if (flash or ckpt == "selective") else 3 * s.heads * seq
    return attn + mlp + core


def activation_bytes(s: ModelSpec, plan: Plan) -> float:
    """Activation bytes per GPU for one micro-batch (bf16 = 2 B/elem)."""
    tok = plan.micro_batch * plan.seq_len
    if plan.ckpt == "full":
        per = 2.0 * s.hidden * s.layers * tok
        if plan.offload_act:
            per = 2.0 * s.hidden * 2 * tok                   # double-buffered boundaries only
        work = _act_per_layer_elems(s, plan.seq_len, plan.flash, "none") * 2.0 * tok
        act = per + work
    else:
        act = s.layers * tok * _act_per_layer_elems(s, plan.seq_len, plan.flash, plan.ckpt) * 2.0
        if plan.offload_act:
            act = 3 * tok * _act_per_layer_elems(s, plan.seq_len, plan.flash, plan.ckpt) * 2.0
    act += tok * s.hidden * 4.0
    act += tok * s.vocab * (0.3 if plan.chunked_loss else 6.0)
    return act


def offloaded_act_bytes(s: ModelSpec, plan: Plan) -> float:
    """Bytes parked in host RAM (and moved over PCIe each direction per micro-batch) when offload_act: boundaries (full ckpt) or all saved tensors."""
    tok = plan.micro_batch * plan.seq_len
    if plan.ckpt == "full":
        return s.layers * tok * s.hidden * 2.0
    return s.layers * tok * _act_per_layer_elems(s, plan.seq_len, plan.flash, plan.ckpt) * 2.0


def korthikanti_act_bytes(s: ModelSpec, seq: int, flash: bool, ckpt: str) -> float:
    """Reference formula per token (all layers): 34h(+5*heads*S if no flash/selective); full ckpt: 2h per layer."""
    if ckpt == "full":
        return s.layers * 2.0 * s.hidden
    return s.layers * (34.0 * s.hidden + (0.0 if (flash or ckpt == "selective") else 5.0 * s.heads * seq))


def train_memory(spec: ModelSpec, plan: Plan, gpu: GPU, host_ram_gib: float = 256.0) -> Dict[str, Any]:
    P = spec.params()
    N = P["total"]
    emb = spec.vocab * spec.hidden * (1 if spec.tie_embeddings else 2)
    body = N - emb
    n = plan.n_gpus
    w = body * PREC_WBYTES[plan.dtype] + emb * 2.0
    host = 0.0
    if plan.method == "full":
        trainable = N
        if plan.dtype == "fp8":
            w = body * 3.0 + emb * 2.0                        # bf16 master (2 B) + fp8 working copy (1 B)
        grads = N * 2.0
        opt_full = N * (8.0 if plan.optimizer == "adamw" else 2.0)
        master = N * 4.0 if plan.optimizer == "adamw" else 0.0
        opt = opt_full + master
        if plan.zero >= 1:
            opt /= n
        if plan.zero >= 2:
            grads /= n
    else:
        trainable = lora_params(spec, plan.lora_r, plan.lora_targets)
        grads = trainable * 4.0
        opt = trainable * (8.0 if plan.optimizer == "adamw" else 2.0)
        w += trainable * 4.0                                  # fp32 adapters counted once (see estimator fix)
    if plan.zero == 3:
        w = w / n + 2 * (body / spec.layers) * PREC_WBYTES[plan.dtype if plan.method != "full" else "bf16"]   # + gathered layers
    if plan.offload_weights:
        host += w
        w = 2 * (body / spec.layers) * PREC_WBYTES[plan.dtype] + emb * 2.0
    if plan.optimizer.startswith("paged"):
        host += opt
        opt = 0.0
    act = activation_bytes(spec, plan)
    if plan.offload_act:
        host += offloaded_act_bytes(spec, plan)
    total = (w + grads + opt + act) * 1.06 + 1.5 * GiB
    return {"gib": {"weights": w / GiB, "grads": grads / GiB, "optimizer": opt / GiB, "activations": act / GiB, "total": total / GiB},
            "host_gib": host / GiB, "trainable": trainable, "params": N, "active_params": P["active"],
            "fits": total / GiB <= 0.95 * gpu.vram_gib and host / GiB <= host_ram_gib}


def train_time(spec: ModelSpec, plan: Plan, gpu: GPU) -> Dict[str, Any]:
    """Seconds per optimizer step and useful tokens/s (cluster-wide). Low-confidence: MFU/PCIe/overlap are assumptions."""
    P = spec.params()
    emb_in = spec.vocab * spec.hidden
    n_mm = P["active"] - emb_in
    nq = spec.heads * spec.head_dim
    k = 6.0 if plan.method == "full" else 4.0
    flops_tok = k * n_mm + (2.0 * n_mm if plan.ckpt == "full" else 0.0)
    attn = 2.0 * spec.layers * nq * plan.seq_len
    flops_tok += 3.0 * attn + (attn if plan.ckpt in ("full", "selective") and not plan.flash else 0.0) + (attn if plan.ckpt == "full" else 0.0)
    tok_micro = plan.micro_batch * plan.seq_len
    peak = gpu.bf16_tflops * 1e12
    speed = gpu.fp8_speedup if plan.dtype == "fp8" else PREC_SPEED[plan.dtype]
    small = min(1.0, (tok_micro / (tok_micro + 1024.0)) / 0.8)
    t_c = tok_micro * flops_tok / (peak * gpu.mfu * speed * small)
    mem = train_memory(spec, plan, gpu)
    body = mem["params"] - spec.vocab * spec.hidden * (1 if spec.tie_embeddings else 2)
    wb = body * PREC_WBYTES[plan.dtype]
    t_x = 0.0
    if plan.offload_act:
        t_x += 2.0 * offloaded_act_bytes(spec, plan) / (gpu.pcie_gbs * 1e9)
    if plan.offload_weights:
        t_x += wb * (2.0 + (1.0 if plan.ckpt == "full" else 0.0)) / (gpu.pcie_gbs * 1e9)
    if plan.zero == 3:
        t_x += 3.0 * wb * (plan.n_gpus - 1) / plan.n_gpus / (gpu.link_gbs * 1e9)
    t_micro = max(t_c, t_x) + 0.2 * min(t_c, t_x)
    t_opt = 0.0
    if plan.optimizer.startswith("paged"):
        t_opt += 2.0 * mem["trainable"] * 2.0 / (gpu.pcie_gbs * 1e9)
    if plan.n_gpus > 1 and plan.zero < 3:
        t_opt += 2.0 * (mem["trainable"] * (2.0 if plan.method == "full" else 4.0)) * (plan.n_gpus - 1) / plan.n_gpus / (gpu.link_gbs * 1e9)
    step = plan.accum * t_micro + t_opt
    raw = plan.n_gpus * plan.accum * tok_micro / step
    eff = 0.98 if plan.packing else min(1.0, plan.mean_len / plan.seq_len)
    return {"step_s": step, "tokens_per_s": raw * eff, "raw_tokens_per_s": raw, "useful_fraction": eff, "compute_s_micro": t_c, "transfer_s_micro": t_x,
            "bound": "transfer" if t_x > t_c else "compute", "flops_per_token": flops_tok}


def infer_estimate(spec: ModelSpec, gpu: GPU, dtype: str = "bf16", kv_dtype: str = "bf16", ctx: int = 8192, n_gpus: int = 1) -> Dict[str, Any]:
    """Weights + GQA KV cache; max concurrent sequences of `ctx` tokens; bandwidth-bound decode throughput at that concurrency."""
    if not supports_dtype(gpu, dtype):
        return {"error": f"{dtype} unsupported on {gpu.arch}"}
    P = spec.params()
    emb = spec.vocab * spec.hidden * (1 if spec.tie_embeddings else 2)
    wbytes = (P["total"] - emb) * PREC_WBYTES[dtype] + emb * 2.0
    kv_tok = 2.0 * spec.layers * spec.kv_heads * spec.head_dim * {"bf16": 2.0, "fp8": 1.0}[kv_dtype]
    cap = 0.9 * gpu.vram_gib * n_gpus * GiB - 1.5 * GiB * n_gpus - wbytes
    maxc = max(0, int(cap // (kv_tok * ctx))) if cap > 0 else 0
    out = {"weights_gib": wbytes / GiB, "kv_bytes_per_token": kv_tok, "kv_gib_per_seq": kv_tok * ctx / GiB, "max_concurrent": maxc, "ctx": ctx}
    if maxc:
        B = maxc
        if spec.n_experts:   # experts touched by a batch of B tokens (uniform routing, optimistic)
            frac = 1 - (1 - spec.top_k / spec.n_experts) ** B
            exp_all = spec.layers * spec.n_experts * 3 * spec.hidden * spec.ffn
            read = (P["total"] - exp_all - emb) + exp_all * frac
            wread = read * PREC_WBYTES[dtype]
        else:
            wread = (P["total"] - emb) * PREC_WBYTES[dtype]
        t = (wread + B * kv_tok * ctx / 2) / (gpu.mem_bw_gbs * 1e9 * n_gpus * 0.7)
        out["decode_tokens_per_s_at_max"] = B / t
        out["decode_ms_per_step"] = t * 1e3
    return out
