"""Independent VRAM / duration / cost calculator for Qwen3-32B QLoRA on RTX PRO 6000 Blackwell.

Computed from the REAL model config (configs/models/qwen3_32b_config.json, fetched from the pinned Hugging Face
revision) with first-principles formulas, then cross-checked against vincent.training.staged_qlora.memory_grid.
Every number is an ESTIMATE. Hardware throughput (dense BF16 TFLOPS) and the $/GPU-hour rate are operator inputs:
the agent could not reach NVIDIA or Databricks pricing pages, so they are never asserted as facts.

    python scripts/gpu_budget.py --a10g --out docs/results/gpu_budget_a10g.json     # A10G, calibrated on the measured run
    python scripts/gpu_budget.py --tflops 500 --mfu 0.25 0.40 --usd-per-gpu-hour 4 8 --tokens 80e6 --out docs/results/gpu_budget.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

GIB = 1024 ** 3
VRAM_GIB = 96 * 1e9 / GIB          # "96 GB" board memory = 89.4 GiB; keep ~5% headroom below that
CUDA_CONTEXT_GIB = 1.5             # assumption: CUDA context + allocator fragmentation baseline


def shapes(cfg: dict) -> dict:
    h, L, i, v = cfg["hidden_size"], cfg["num_hidden_layers"], cfg["intermediate_size"], cfg["vocab_size"]
    q = cfg["num_attention_heads"] * cfg["head_dim"]
    kv = cfg["num_key_value_heads"] * cfg["head_dim"]
    linears = {"q_proj": (h, q), "k_proj": (h, kv), "v_proj": (h, kv), "o_proj": (q, h),
               "gate_proj": (h, i), "up_proj": (h, i), "down_proj": (i, h)}
    per_layer_linear = sum(a * b for a, b in linears.values())
    norms = L * (2 * h + 2 * cfg["head_dim"]) + h          # input/post-attn RMSNorm + q/k norm, final norm
    embed = v * h * (1 if cfg["tie_word_embeddings"] else 2)
    return {"h": h, "L": L, "i": i, "v": v, "linears": linears, "linear_params": L * per_layer_linear,
            "embed_params": embed, "norm_params": norms, "total_params": L * per_layer_linear + embed + norms,
            "kv_bytes_per_token_bf16": 2 * L * kv * 2}


OPT_BYTES = {"adamw": 4 + 4, "paged_adamw_8bit": 1 + 1}     # Adam m + v bytes per trainable param


def vram(cfg: dict, s: dict, *, rank: int, seq: int, micro: int, ckpt: bool, optimizer: str = "adamw",
         bf16_adapter_copy: bool = True, embed_bytes: int = 2) -> dict:
    """embed_bytes=4 models peft.prepare_model_for_kbit_training, which upcasts every non-4-bit parameter (embeddings,
    lm_head, norms) to fp32 -- what the A10G smoke notebooks do."""
    nf4 = s["linear_params"] * 0.5                                  # 4-bit weights
    dq = s["linear_params"] / 64 * (1 + 4 / 256)                    # double-quantised absmax: ~8 bits per 64-block + fp32 per 256 blocks
    bf16_rest = (s["embed_params"] + s["norm_params"]) * embed_bytes   # embeddings / lm_head / norms (bf16, or fp32 upcast)
    lora = s["L"] * sum(rank * (a + b) for a, b in s["linears"].values())
    adapters = lora * ((2 if bf16_adapter_copy else 0) + 4 + OPT_BYTES[optimizer])   # (bf16 copy) + fp32 master + Adam m, v
    grads = lora * 4
    tok = micro * seq
    if ckpt:   # keep one bf16 hidden state per layer; recompute one layer at a time (attention via SDPA, O(S) memory)
        act = s["L"] * tok * s["h"] * 2 + tok * (4 * s["h"] + 3 * s["i"]) * 2
    else:      # rough: ~ (34 h + 5 i) bytes/token/layer kept for backward
        act = s["L"] * tok * (34 * s["h"] + 5 * s["i"]) * 1.0
    logits = tok * s["v"] * 4 * 2                                   # fp32 logits + grad if loss is NOT chunked
    parts = {"base_nf4": nf4 + dq, "base_bf16_embed_norm": bf16_rest, "lora_adapters_optimizer": adapters + grads,
             "activations": act, "logits_unchunked": logits}
    gib = {k: round(b / GIB, 2) for k, b in parts.items()}
    total = sum(parts.values()) / GIB + CUDA_CONTEXT_GIB
    total_chunked = total - parts["logits_unchunked"] / GIB + tok * 4 * 8192 / GIB   # chunked CE (8k-vocab chunks)
    return {"rank": rank, "seq": seq, "micro_batch": micro, "grad_ckpt": ckpt, "optimizer": optimizer, "lora_params": lora, "gib": gib,
            "total_gib": round(total, 1), "total_gib_chunked_loss": round(total_chunked, 1),
            "fits_96gb": total_chunked < VRAM_GIB * 0.95}


def duration(s: dict, *, tokens: float, tflops: float, mfu: float, ckpt: bool, n_gpus: int = 1) -> dict:
    # forward 2N + backward-to-activations 2N (+ recompute forward 2N with checkpointing); adapter weight-grads negligible
    flops_per_token = (6 if ckpt else 4) * s["total_params"]
    tok_s = tflops * 1e12 * mfu / flops_per_token * n_gpus
    return {"flops_per_token": flops_per_token, "tokens_per_s": round(tok_s, 1), "hours": round(tokens / tok_s / 3600, 2)}


# ---------------------------------------------------------------------------------------------------------------- A10G
# MEASURED by the owner on a Databricks A10G (24 GB, sm86) with notebooks/vincent_gpu_smoke_a10.ipynb: Qwen3-0.6B NF4
# QLoRA, r64 all-linear, seq 1024, micro-batch 1, gradient checkpointing, torch fp32 AdamW, SDPA, HF unchunked loss.
A10G_MEASURED = {"model": "Qwen3-0.6B", "seq": 1024, "micro_batch": 1, "rank": 64, "grad_ckpt": True, "optimizer": "adamw",
                 "tokens_per_s": 1992.0, "peak_reserved_gib": 4.25, "source": "owner run of notebooks/vincent_gpu_smoke_a10.ipynb"}
A10G_VRAM_GIB = 24 * 1e9 / GIB * 0.98      # 22.3 GiB: "24 GB" board, ~2% reserved by driver/ECC (assumption)
A10G_STOP_FRACTION = 0.90                  # same stop rule as notebooks/vincent_gpu_smoke_qwen3_8b_a10.ipynb
A10G_PEAK_TFLOPS_ASSUMED = 70.0            # vincent/training/gpu/hw.py preset (spec recollection, not measured)


def spec_config(name: str) -> dict:
    """HF-style config dict from vincent.training.estimator.SPECS (same shapes as the published Qwen3 configs)."""
    from vincent.training.estimator import SPECS
    m = SPECS[name]
    return {"hidden_size": m.hidden, "num_hidden_layers": m.layers, "intermediate_size": m.ffn, "vocab_size": m.vocab,
            "num_attention_heads": m.heads, "num_key_value_heads": m.kv_heads, "head_dim": m.head_dim,
            "tie_word_embeddings": m.tie_embeddings}


def a10g_report() -> dict:
    meas = A10G_MEASURED
    s06 = shapes(spec_config("Qwen3-0.6B"))
    raw = vram({}, s06, rank=meas["rank"], seq=meas["seq"], micro=1, ckpt=True, bf16_adapter_copy=False, embed_bytes=4)
    raw_no_ctx = raw["total_gib"] - CUDA_CONTEXT_GIB           # torch "reserved" excludes the CUDA context
    overhead = round(meas["peak_reserved_gib"] - raw_no_ctx, 2)  # allocator blocks, fragmentation, transient buffers
    flops_tok = 6 * s06["total_params"]
    achieved = meas["tokens_per_s"] * flops_tok / 1e12
    calib = {"measured": meas,
             "derived": {"formula_gib_excl_context": round(raw_no_ctx, 2), "additive_overhead_gib": overhead,
                         "flops_per_token_6N": flops_tok, "achieved_tflops": round(achieved, 2),
                         "mfu_vs_assumed_peak": round(achieved / A10G_PEAK_TFLOPS_ASSUMED, 3),
                         "note": "overhead = measured reserved - formula; applied additively to larger models (it is "
                                 "dominated by fixed allocator/workspace cost). Achieved TFLOPS on a 0.6B model is a lower "
                                 "bound for 8B (larger GEMMs run closer to peak)."}}
    s8 = shapes(spec_config("Qwen3-8B"))
    limit = A10G_VRAM_GIB * A10G_STOP_FRACTION
    grid = []
    for opt in ("adamw", "paged_adamw_8bit"):
        for rank in (16, 32, 64):
            for seq in (512, 1024, 2048, 4096):
                for micro in (1, 2, 4):
                    v = vram({}, s8, rank=rank, seq=seq, micro=micro, ckpt=True, optimizer=opt, bf16_adapter_copy=False,
                             embed_bytes=4)
                    est = v["total_gib"] - CUDA_CONTEXT_GIB + max(0.0, overhead)    # torch-reserved view (no context)
                    est_chunked = v["total_gib_chunked_loss"] - CUDA_CONTEXT_GIB + max(0.0, overhead)
                    grid.append({"rank": rank, "seq": seq, "micro_batch": micro, "optimizer": opt,
                                 "est_reserved_gib_unchunked": round(est, 2), "est_reserved_gib_chunked": round(est_chunked, 2),
                                 "fits_unchunked": est <= limit, "fits_chunked": est_chunked <= limit})
    flops8 = 6 * s8["total_params"]
    tps_low = achieved * 1e12 / flops8
    tps_high = min(A10G_PEAK_TFLOPS_ASSUMED * 0.30, achieved * 2.5) * 1e12 / flops8
    rec = {"model": "Qwen/Qwen3-8B", "method": "qlora", "rank": 32, "lora_alpha": 64, "seq": 2048, "micro_batch": 1,
           "grad_ckpt": True, "packing": True, "attn_impl": "sdpa", "precision": "bf16 autocast, fp32 LoRA master",
           "optimizer": "paged_adamw_8bit", "chunked_loss": False}
    rec_row = next(g for g in grid if g["rank"] == 32 and g["seq"] == 2048 and g["micro_batch"] == 1 and g["optimizer"] == "paged_adamw_8bit")
    s32 = shapes(json.loads((Path(__file__).resolve().parents[1] / "configs/models/qwen3_32b_config.json").read_text()))
    v32 = vram({}, s32, rank=8, seq=512, micro=1, ckpt=True, optimizer="paged_adamw_8bit", bf16_adapter_copy=False,
               embed_bytes=2)        # most favourable case: embeddings kept bf16 (no kbit upcast)
    base32 = v32["gib"]["base_nf4"] + v32["gib"]["base_bf16_embed_norm"]
    min32 = v32["total_gib_chunked_loss"] - CUDA_CONTEXT_GIB + max(0.0, overhead)
    return {"label": "A10G: 'measured' = owner GPU run; everything under 'derived'/'estimates' is computed from it + formulas",
            "vram_limit_gib": round(limit, 2), "calibration": calib,
            "qwen3_8b": {"params": s8["total_params"], "grid": grid,
                         "recommended": {**rec, "est_reserved_gib": rec_row["est_reserved_gib_unchunked"],
                                         "est_tokens_per_s_range": [round(tps_low), round(tps_high)],
                                         "status": "ESTIMATE pending the owner's 8B A10G run "
                                                   "(notebooks/vincent_gpu_smoke_qwen3_8b_a10.ipynb)"}},
            "qwen3_32b": {"feasible": min32 <= limit, "min_config": "r8, seq 512, micro 1, ckpt, 8-bit optimizer, chunked loss",
                          "est_base_weights_gib": round(base32, 2), "est_min_reserved_gib": round(min32, 2),
                          "limit_gib": round(limit, 2),
                          "statement": "Qwen3-32B QLoRA is NOT feasible on a single A10G (24 GB): the NF4 base plus bf16 "
                                       "embeddings/lm_head alone take about %.1f GiB and the smallest training config about "
                                       "%.1f GiB vs a %.1f GiB budget. Use the RTX PRO 6000 (96 GB) config; CPU weight "
                                       "offload would make it run but at an impractical speed." % (base32, min32, limit)}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/models/qwen3_32b_config.json")
    ap.add_argument("--a10g", action="store_true", help="only the A10G report calibrated on the measured 0.6B run")
    ap.add_argument("--tflops", type=float, help="dense BF16 TFLOPS of the card (operator-verified)")
    ap.add_argument("--mfu", type=float, nargs="+", default=[0.25, 0.40])
    ap.add_argument("--usd-per-gpu-hour", type=float, nargs="+", help="operator-verified Databricks rate(s)")
    ap.add_argument("--tokens", type=float, default=80e6, help="SFT training tokens (examples x tokens x epochs)")
    ap.add_argument("--gpus", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.a10g:
        text = json.dumps(a10g_report(), indent=1)
        if a.out:
            Path(a.out).write_text(text + "\n")
        print(text)
        return
    if a.tflops is None or a.usd_per_gpu_hour is None:
        ap.error("--tflops and --usd-per-gpu-hour are required (operator inputs) unless --a10g")
    cfg = json.loads(Path(a.config).read_text())
    s = shapes(cfg)
    grid = [vram(cfg, s, rank=r, seq=q, micro=m, ckpt=c) for r in (16, 64) for q in (2048, 4096, 8192, 16384)
            for m in (1, 2) for c in (True, False)]
    try:   # cross-check against the repo estimator (independent implementation)
        from vincent.training.staged_qlora import memory_grid
        repo = {(row["lora_r"], row["seq_len"], row["micro_batch"], row["grad_ckpt"] == "full"): row
                for row in memory_grid(n_gpus=(1,), ranks=(16, 64), seqs=(2048, 4096, 8192, 16384), micro=(1, 2))}
        for g in grid:
            r = repo.get((g["rank"], g["seq"], g["micro_batch"], g["grad_ckpt"]))
            g["repo_estimator_total_gib"] = None if r is None else r["gib"].get("total")
    except Exception as e:  # pragma: no cover - cross-check is advisory
        grid[0]["repo_estimator_error"] = type(e).__name__
    runs = []
    for n in a.gpus:
        for mfu in a.mfu:
            d = duration(s, tokens=a.tokens, tflops=a.tflops, mfu=mfu, ckpt=True, n_gpus=n)
            runs.append({"n_gpus": n, "mfu": mfu, **d,
                         "usd": {str(rate): round(d["hours"] * n * rate, 2) for rate in a.usd_per_gpu_hour}})
    smoke = {"what": "GPU smoke (notebooks/11_gpu_smoke.py): env checks + Qwen3-0.6B QLoRA 30 steps + 32B load test",
             "est_hours": 0.75, "usd": {str(r): round(0.75 * r, 2) for r in a.usd_per_gpu_hour}}
    out = {"label": "ESTIMATE from real config; hardware TFLOPS and $/GPU-hour are operator inputs, not verified facts",
           "model": {"params_computed": s["total_params"], "params_hf_reported": 32762123264,
                     "kv_cache_kib_per_token_bf16": s["kv_bytes_per_token_bf16"] / 1024},
           "inputs": {"tflops": a.tflops, "mfu": a.mfu, "usd_per_gpu_hour": a.usd_per_gpu_hour, "sft_tokens": a.tokens},
           "vram": grid, "sft_duration_cost": runs, "smoke": smoke}
    text = json.dumps(out, indent=1)
    if a.out:
        Path(a.out).write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
