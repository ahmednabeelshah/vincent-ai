"""Plan recommender: enumerate plans, drop non-fitting, pick the highest useful tokens/s. Estimates only."""
from __future__ import annotations

from dataclasses import asdict
from typing import Any, Dict, Iterator, List, Optional

from ..estimator import ModelSpec
from .hw import GPU
from .model import Plan, train_memory, train_time, valid

DTYPES = {"full": ["bf16", "fp8"], "lora": ["bf16", "fp8", "int8"], "qlora": ["nf4"]}
OPTS = {"full": ["adamw", "adamw8bit", "paged_adamw8bit"], "lora": ["adamw", "adamw8bit"], "qlora": ["adamw", "adamw8bit"]}


def enumerate_plans(method: str, gpu: GPU, n_gpus: int = 1, seq_len: int = 4096, global_tokens: int = 262144, allow_offload: bool = True,
                    lora_r: int = 64, packing: bool = True) -> Iterator[Plan]:
    zeros = [0] if n_gpus == 1 else ([3, 2] if method == "full" else [0, 3])
    for dt in DTYPES[method]:
        for ck in ("none", "selective", "full"):
            for opt in OPTS[method]:
                for mb in (1, 2, 4, 8, 16, 32):
                    for oa in ((False, True) if allow_offload else (False,)):
                        for ow in ((False, True) if allow_offload else (False,)):
                            for z in zeros:
                                accum = max(1, -(-global_tokens // (mb * seq_len * n_gpus)))
                                p = Plan(method, dt, ck, opt, seq_len, mb, accum, lora_r, "all_linear", True, False, oa, ow, z, n_gpus, packing)
                                if valid(p, gpu) is None:
                                    yield p


def recommend(spec: ModelSpec, gpu: GPU, method: str = "qlora", n_gpus: int = 1, seq_len: int = 4096, global_tokens: int = 262144,
              host_ram_gib: float = 256.0, allow_offload: bool = True, top: int = 3, **kw) -> Dict[str, Any]:
    """Fastest fitting plan (and `top` alternatives). `plan=None` if nothing fits. Offload plans are only chosen if they beat in-GPU plans."""
    best: List[Dict[str, Any]] = []
    for p in enumerate_plans(method, gpu, n_gpus, seq_len, global_tokens, allow_offload, **kw):
        m = train_memory(spec, p, gpu, host_ram_gib)
        if not m["fits"]:
            continue
        t = train_time(spec, p, gpu)
        best.append({"plan": asdict(p), "mem_gib": {k: round(v, 1) for k, v in m["gib"].items()}, "host_gib": round(m["host_gib"], 1),
                     "tokens_per_s": round(t["tokens_per_s"], 1), "step_s": round(t["step_s"], 2), "bound": t["bound"], "_k": t["tokens_per_s"]})
    best.sort(key=lambda r: -r["_k"])
    for r in best:
        r.pop("_k")
    return {"model": spec.name, "gpu": gpu.name, "method": method, "n_gpus": n_gpus, "seq_len": seq_len, "global_tokens": global_tokens,
            "plan": best[0] if best else None, "alternatives": best[1:top], "n_fitting": len(best)}
