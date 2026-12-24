"""Deterministic synthetic CPU inference experiment for the existing frontier queue.

This lightweight scheduler adapter uses only random synthetic weights. It tests the
same exact linear bridge reassociation as Stage-I FPOC and exact cross-bank output
reuse. It never reads a checkpoint, writes a checkpoint, accesses a network, or
invokes Databricks. Full V9B native evaluation remains on its isolated branch.
"""
from __future__ import annotations

import hashlib
import statistics
import time
from typing import Any

import torch
from torch.nn import functional as F


def _branch(generator: torch.Generator, width: int) -> dict[str, Any]:
    def w():
        return torch.randn((width, width), generator=generator) / (width ** 0.5)
    return {
        "in": w(), "gate": w(), "up": w(), "down": w(), "out": w(),
        "norm": torch.ones(width), "scale": 0.15,
    }


def _clone_operator(source: dict[str, Any], generator: torch.Generator) -> dict[str, Any]:
    return {
        "in": source["in"].clone(), "gate": source["gate"].clone(),
        "up": source["up"].clone(), "down": source["down"].clone(),
        "out": source["out"].clone(),
        "norm": torch.randn(source["norm"].shape, generator=generator) * 0.1 + 1.0,
        "scale": 0.15,
    }


def _signature(tensors: dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for name in ("gate", "up", "down"):
        value = tensors[name].detach().contiguous()
        h.update(name.encode("ascii"))
        h.update(str(value.dtype).encode("ascii"))
        h.update(repr(tuple(value.shape)).encode("ascii"))
        h.update(value.numpy().tobytes())
    return h.hexdigest()


def _finish(raw: torch.Tensor, branch: dict[str, Any]) -> torch.Tensor:
    return (raw * torch.rsqrt(raw.square().mean(dim=-1, keepdim=True) + 1e-6)
            * branch["norm"] * float(branch["scale"]))


def _reference_raw(x: torch.Tensor, b: dict[str, Any]) -> torch.Tensor:
    pre = F.linear(x, b["in"])
    g = F.linear(pre, b["gate"])
    u = F.linear(pre, b["up"])
    return F.linear(F.linear(F.silu(g) * u, b["down"]), b["out"])


def _fold_raw(x: torch.Tensor, mats: dict[str, torch.Tensor]) -> torch.Tensor:
    g = F.linear(x, mats["gate"])
    u = F.linear(x, mats["up"])
    return F.linear(F.silu(g) * u, mats["down"])


def _forward_reference(hidden, layers, routers, head_norm, lm_head):
    x = hidden
    for peers, router in zip(layers, routers):
        gates = F.softmax(F.linear(x, router), dim=-1)
        mixed = torch.zeros_like(x)
        for pi, (base, blocks, gains) in enumerate(peers):
            peer = _finish(_reference_raw(x, base), base)
            for block, gain in zip(blocks, gains):
                peer = peer + gain * _finish(_reference_raw(x, block), block)
            mixed = mixed + gates[..., pi:pi + 1] * peer
        x = x + mixed
    normalized = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1e-6) * head_norm
    return F.linear(normalized, lm_head)


def _compile(layers):
    started = time.perf_counter()
    compiled, canonical, counts = {}, {}, {}
    original_bytes = unique_bytes = duplicate_bytes = 0
    for li, peers in enumerate(layers):
        for pi, (base, blocks, _) in enumerate(peers):
            for bi, branch in enumerate([base, *blocks]):
                original_bytes += sum(branch[k].numel() * branch[k].element_size()
                                       for k in ("in", "gate", "up", "down", "out"))
                mats = {
                    "gate": branch["gate"] @ branch["in"],
                    "up": branch["up"] @ branch["in"],
                    "down": branch["out"] @ branch["down"],
                }
                sig = _signature(mats)
                if sig in canonical:
                    mats = canonical[sig]
                    duplicate_bytes += sum(v.numel() * v.element_size() for v in mats.values())
                else:
                    canonical[sig] = mats
                    unique_bytes += sum(v.numel() * v.element_size() for v in mats.values())
                counts[sig] = counts.get(sig, 0) + 1
                compiled[(li, pi, bi - 1)] = (mats, sig)
    duplicates = {sig for sig, n in counts.items() if n > 1}
    return compiled, duplicates, {
        "compile_seconds": time.perf_counter() - started,
        "original_operator_bytes": original_bytes,
        "compiled_unique_operator_bytes": unique_bytes,
        "duplicate_operator_bytes_avoided": duplicate_bytes,
        "duplicate_branch_groups": len(duplicates),
        "duplicate_branch_candidates": sum(n - 1 for n in counts.values() if n > 1),
    }


def _forward_folded(hidden, layers, routers, head_norm, lm_head, compiled, duplicate_signatures):
    x = hidden
    cse_hits = 0
    for li, (peers, router) in enumerate(zip(layers, routers)):
        gates = F.softmax(F.linear(x, router), dim=-1)
        mixed = torch.zeros_like(x)
        activation_cache = {}
        for pi, (base, blocks, gains) in enumerate(peers):
            peer = None
            for bi, (branch, gain) in enumerate([(base, 1.0), *zip(blocks, gains)]):
                mats, sig = compiled[(li, pi, bi - 1)]
                key = (id(x), sig)
                if sig in duplicate_signatures and key in activation_cache:
                    raw = activation_cache[key]
                    cse_hits += 1
                else:
                    raw = _fold_raw(x, mats)
                    if sig in duplicate_signatures:
                        activation_cache[key] = raw
                out = _finish(raw, branch)
                peer = out * gain if peer is None else peer + out * gain
            mixed = mixed + gates[..., pi:pi + 1] * peer
        x = x + mixed
    normalized = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1e-6) * head_norm
    return F.linear(normalized, lm_head), cse_hits


def run_cpu_inference_benchmark(
    *,
    hw: dict[str, Any] | None = None,
    seed: int = 160024,
    sequence_length: int = 24,
    repeats: int = 3,
) -> dict[str, Any]:
    """Benchmark a compact 3-layer/27-peer/56-block synthetic FPOC graph on CPU."""
    if sequence_length < 4 or sequence_length > 64 or repeats < 1 or repeats > 5:
        raise ValueError("sequence_length must be 4..64 and repeats must be 1..5")
    old_threads = torch.get_num_threads()
    threads = max(1, min(2, int((hw or {}).get("recommended_threads", 2))))
    torch.set_num_threads(threads)
    started_cpu = time.process_time()
    try:
        width, vocab, n_layers, n_peers, n_blocks = 128, 97, 3, 9, 56
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        layers, routers = [], []
        for li in range(n_layers):
            peers = []
            for pi in range(n_peers):
                base = _branch(gen, width)
                count = 2 + int((li * n_peers + pi) < 2)  # 27*2 + 2 = 56
                blocks, gains = [], []
                for bi in range(count):
                    if bi == 0 and pi in (0, 1):
                        block = _clone_operator(base, gen)
                    else:
                        block = _branch(gen, width)
                    blocks.append(block)
                    gains.append(torch.tensor(0.08 + 0.02 * bi))
                peers.append((base, blocks, gains))
            layers.append(peers)
            routers.append(torch.randn((n_peers, width), generator=gen) / (width ** 0.5))
        head_norm = torch.randn(width, generator=gen) * 0.1 + 1.0
        lm_head = torch.randn(vocab, width, generator=gen) / (width ** 0.5)
        hidden = torch.randn((1, sequence_length, width), generator=gen)
        compiled, duplicate_signatures, compile_metrics = _compile(layers)

        with torch.inference_mode():
            reference = _forward_reference(hidden, layers, routers, head_norm, lm_head)
            folded, _ = _forward_folded(hidden, layers, routers, head_norm, lm_head,
                                        compiled, duplicate_signatures)
            error = float((reference - folded).abs().max().item())
            parity = torch.allclose(reference, folded, atol=2e-4, rtol=2e-4)
            if not parity:
                raise AssertionError(f"FPOC synthetic parity failed: max_abs={error}")
            baseline_times, folded_times = [], []
            hits_total = 0
            for _ in range(repeats):
                t0 = time.perf_counter()
                reference = _forward_reference(hidden, layers, routers, head_norm, lm_head)
                baseline_times.append(time.perf_counter() - t0)
                t1 = time.perf_counter()
                folded, hits = _forward_folded(hidden, layers, routers, head_norm, lm_head,
                                                compiled, duplicate_signatures)
                folded_times.append(time.perf_counter() - t1)
                hits_total += hits

        baseline_s = statistics.median(baseline_times)
        folded_s = statistics.median(folded_times)
        error = float((reference - folded).abs().max().item())
        equal = int((reference.argmax(-1) == folded.argmax(-1)).sum().item())
        positions = int(reference.argmax(-1).numel())
        speedup = baseline_s / max(folded_s, 1e-12)
        saved_per_token = (baseline_s - folded_s) / sequence_length
        break_even = compile_metrics["compile_seconds"] / saved_per_token if saved_per_token > 0 else None
        exact = equal == positions and error <= 2e-4
        checks = {
            "synthetic_logit_parity": exact,
            "greedy_token_agreement": equal == positions,
            "folded_speedup_ge_1_25x": speedup >= 1.25,
            "break_even_le_256_tokens": break_even is not None and break_even <= 256,
            "cross_bank_cse_exercised": hits_total > 0,
        }
        return {
            "id": "cpu-inference-synthetic",
            "scope": "PUBLIC_SYNTHETIC_CPU_ONLY",
            "actual_model": False,
            "threads": threads,
            "seed": int(seed),
            "sequence_length": sequence_length,
            "layers": n_layers,
            "peers": n_layers * n_peers,
            "expansion_blocks": n_blocks,
            "branches_compiled": n_layers * n_peers + n_blocks,
            "baseline_median_ms": round(baseline_s * 1000.0, 4),
            "folded_median_ms": round(folded_s * 1000.0, 4),
            "speedup": round(speedup, 4),
            "max_abs_logit_error": error,
            "greedy_equal_positions": equal,
            "greedy_positions": positions,
            "cse_hits": hits_total,
            "compile_break_even_tokens": break_even,
            "lvpa_theoretical_total_kv_cache_reduction": 0.25,
            "checks": checks,
            **compile_metrics,
            "cpu_s": round(time.process_time() - started_cpu, 4),
        }
    finally:
        torch.set_num_threads(old_threads)
