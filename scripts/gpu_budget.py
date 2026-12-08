"""Independent VRAM / duration / cost calculator for Qwen3-32B QLoRA on RTX PRO 6000 Blackwell.

Computed from the REAL model config (configs/models/qwen3_32b_config.json, fetched from the pinned Hugging Face
revision) with first-principles formulas, then cross-checked against vincent.training.staged_qlora.memory_grid.
Every number is an ESTIMATE. Hardware throughput (dense BF16 TFLOPS) and the $/GPU-hour rate are operator inputs:
the agent could not reach NVIDIA or Databricks pricing pages, so they are never asserted as facts.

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


def vram(cfg: dict, s: dict, *, rank: int, seq: int, micro: int, ckpt: bool) -> dict:
    nf4 = s["linear_params"] * 0.5                                  # 4-bit weights
    dq = s["linear_params"] / 64 * (1 + 4 / 256)                    # double-quantised absmax: ~8 bits per 64-block + fp32 per 256 blocks
    bf16_rest = (s["embed_params"] + s["norm_params"]) * 2          # embeddings / lm_head / norms stay bf16
    lora = s["L"] * sum(rank * (a + b) for a, b in s["linears"].values())
    adapters = lora * (2 + 4 + 4 + 4)                               # bf16 weight + fp32 master + Adam m, v (+fp32 grad below)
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
    return {"rank": rank, "seq": seq, "micro_batch": micro, "grad_ckpt": ckpt, "lora_params": lora, "gib": gib,
            "total_gib": round(total, 1), "total_gib_chunked_loss": round(total_chunked, 1),
            "fits_96gb": total_chunked < VRAM_GIB * 0.95}


def duration(s: dict, *, tokens: float, tflops: float, mfu: float, ckpt: bool, n_gpus: int = 1) -> dict:
    # forward 2N + backward-to-activations 2N (+ recompute forward 2N with checkpointing); adapter weight-grads negligible
    flops_per_token = (6 if ckpt else 4) * s["total_params"]
    tok_s = tflops * 1e12 * mfu / flops_per_token * n_gpus
    return {"flops_per_token": flops_per_token, "tokens_per_s": round(tok_s, 1), "hours": round(tokens / tok_s / 3600, 2)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/models/qwen3_32b_config.json")
    ap.add_argument("--tflops", type=float, required=True, help="dense BF16 TFLOPS of the card (operator-verified)")
    ap.add_argument("--mfu", type=float, nargs="+", default=[0.25, 0.40])
    ap.add_argument("--usd-per-gpu-hour", type=float, nargs="+", required=True, help="operator-verified Databricks rate(s)")
    ap.add_argument("--tokens", type=float, default=80e6, help="SFT training tokens (examples x tokens x epochs)")
    ap.add_argument("--gpus", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--out")
    a = ap.parse_args()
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
