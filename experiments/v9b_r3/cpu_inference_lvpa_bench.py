"""Synthetic LVPA context sweep against the same folded incremental runner.

Uses the exact same random V9B-shaped model, compiled FP32 bridge operators,
teacher-forced token sequence, CPU thread count and cache capacity. No checkpoint
or private corpus is opened. This isolates latent-value cache reassociation.
"""
from __future__ import annotations

import json
import resource
import statistics
import time

import numpy as np
import torch

from experiments.v9b_r3.cpu_inference_bench import build_bench_model
from experiments.v9b_r3 import cpu_inference_acceleration as A
from vincent.neural_fusion.bridge_fold import BridgeFolder


def one_pass(model, plan, compiler, tokens, *, lvpa: bool, decode_tokens: int):
    capacity = tokens.shape[1] + decode_tokens
    state = A._DecodeState(model, plan, 1, capacity, lvpa=lvpa)
    runner = A._Runner(model, plan, compiler, lvpa=lvpa)
    last = torch.tensor([tokens.shape[1] - 1], dtype=torch.long)
    started = time.perf_counter()
    with torch.inference_mode():
        logits = runner.forward(tokens, state, torch.tensor([0]), None, last, True)
    prefill_s = time.perf_counter() - started
    logits_rows = [logits[0].detach().cpu().numpy()]
    decode_latencies = []
    # Teacher forcing uses the same continuation tokens for both cache layouts.
    continuation = torch.arange(1, decode_tokens + 1, dtype=torch.long) % model.vocab_size
    for step, token_id in enumerate(continuation.tolist()):
        pos = torch.tensor([tokens.shape[1] + step], dtype=torch.long)
        token = torch.tensor([[token_id]], dtype=torch.long)
        t0 = time.perf_counter()
        with torch.inference_mode():
            logits = runner.forward(token, state, None, pos, None, False)
        decode_latencies.append(time.perf_counter() - t0)
        logits_rows.append(logits[0].detach().cpu().numpy())
    return {
        "prefill_seconds": prefill_s,
        "decode_seconds": decode_latencies,
        "cache_bytes": state.nbytes(),
        "logits": np.stack(logits_rows),
    }


def summarize(times):
    flat = [v for row in times for v in row]
    return {
        "median_token_seconds": float(statistics.median(flat)),
        "p95_token_seconds": float(np.percentile(flat, 95)),
        "tokens_per_second": float(1.0 / statistics.median(flat)),
        "decode_samples": len(flat),
    }


def main():
    torch.set_num_threads(2)
    model, _ = build_bench_model(scale=1.0, seed=261216, vocab_size=777, max_seq_len=512)
    model.eval().requires_grad_(False)
    plan = A.decode_plan(model)
    folder = BridgeFolder(model, install=False)
    compile_info = folder.prepare()
    rows = []
    try:
        for context in (32, 64, 128, 256, 480):
            gen = torch.Generator().manual_seed(9000 + context)
            prompt = torch.randint(1, model.vocab_size, (1, context), generator=gen)
            decode_tokens = min(16, 512 - context)
            if decode_tokens < 1:
                raise AssertionError("context sweep must leave decode room")
            # One warm-up pass per path; then three matched measurements.
            warm_base = one_pass(model, plan, folder, prompt, lvpa=False, decode_tokens=decode_tokens)
            warm_lvpa = one_pass(model, plan, folder, prompt, lvpa=True, decode_tokens=decode_tokens)
            if warm_base["logits"].shape != warm_lvpa["logits"].shape:
                raise AssertionError("warm-up logit shape mismatch")
            base_rows, lvpa_rows = [], []
            base_prefill, lvpa_prefill = [], []
            base_cache = lvpa_cache = 0
            base_logits = lvpa_logits = None
            for _ in range(3):
                base = one_pass(model, plan, folder, prompt, lvpa=False, decode_tokens=decode_tokens)
                opt = one_pass(model, plan, folder, prompt, lvpa=True, decode_tokens=decode_tokens)
                base_rows.append(base["decode_seconds"])
                lvpa_rows.append(opt["decode_seconds"])
                base_prefill.append(base["prefill_seconds"])
                lvpa_prefill.append(opt["prefill_seconds"])
                base_cache, lvpa_cache = base["cache_bytes"], opt["cache_bytes"]
                base_logits, lvpa_logits = base["logits"], opt["logits"]
            diff = np.abs(base_logits - lvpa_logits)
            greedy_equal = int(np.sum(base_logits.argmax(axis=-1) == lvpa_logits.argmax(axis=-1)))
            positions = int(base_logits.shape[0])
            if greedy_equal != positions:
                raise AssertionError(
                    f"LVPA greedy parity failed at context={context}: {greedy_equal}/{positions}"
                )
            base_stat = summarize(base_rows)
            lvpa_stat = summarize(lvpa_rows)
            rows.append({
                "context_tokens": context,
                "decode_tokens": decode_tokens,
                "unfolded_value_cache_bytes": base_cache,
                "latent_value_cache_bytes": lvpa_cache,
                "cache_bytes_saved": base_cache - lvpa_cache,
                "cache_reduction_fraction": (base_cache - lvpa_cache) / base_cache if base_cache else 0.0,
                "unfolded": {
                    **base_stat,
                    "prefill_median_seconds": float(statistics.median(base_prefill)),
                },
                "lvpa": {
                    **lvpa_stat,
                    "prefill_median_seconds": float(statistics.median(lvpa_prefill)),
                },
                "latency_ratio_unfolded_over_lvpa": (
                    base_stat["median_token_seconds"] / lvpa_stat["median_token_seconds"]
                ),
                "prefill_ratio_unfolded_over_lvpa": (
                    statistics.median(base_prefill) / statistics.median(lvpa_prefill)
                    if statistics.median(lvpa_prefill) else None
                ),
                "max_abs_logit_error": float(diff.max()),
                "greedy_positions_equal": greedy_equal,
                "positions": positions,
            })
    finally:
        folder.close()
    print("LVPA_CONTEXT_SWEEP_PASS")
    print(json.dumps({
        "fixture": "synthetic_random_v9b_shape",
        "weights": "random synthetic; same compiled FP32 peer operators",
        "threads": torch.get_num_threads(),
        "warmups_per_path": 1,
        "measured_repeats": 3,
        "compile": compile_info,
        "contexts": rows,
        "peak_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6,
    }, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
