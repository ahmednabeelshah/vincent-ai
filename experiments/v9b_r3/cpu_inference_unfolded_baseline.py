"""Fair unfolded-vs-folded incremental CPU benchmark on synthetic V9B-shaped weights.

The unfolded baseline dequantizes every frozen INT8 peer matrix once to FP32,
keeps both bridges and all nonlinear boundaries, then uses the same incremental
runner as the folded candidate. This deliberately removes repeated runtime
dequantization from the comparison without applying bridge folding.
"""
from __future__ import annotations

import json
import resource
import statistics
import sys
import time
from pathlib import Path

# Allow direct execution from any working directory in a clean checkout.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import torch

from experiments.v9b_r3.cpu_inference_bench import build_bench_model
from experiments.v9b_r3 import cpu_inference_acceleration as A
from vincent.neural_fusion.bridge_fold import BridgeFolder
from vincent.neural_fusion.vincent_native.architecture import HeterogeneousPeerBranch


def dequantize_frozen_weights_once(model):
    started = time.perf_counter()
    total_bytes = 0
    for module in model.modules():
        if not isinstance(module, HeterogeneousPeerBranch) or not module.use_int8:
            continue
        quantized_names = [name[:-2] for name in module._buffers if name.endswith("_q")]
        for name in quantized_names:
            q = module._buffers.pop(name + "_q")
            scale = module._buffers.pop(name + "_scale")
            weight = q.to(torch.float32)
            if q.ndim == 2:
                weight.mul_(scale.to(torch.float32).view(-1, 1))
            else:
                weight.mul_(scale.to(torch.float32))
            module.register_buffer(name, weight.contiguous())
            total_bytes += weight.numel() * weight.element_size()
        module.use_int8 = False
    return total_bytes, time.perf_counter() - started


def decode_sample(model, plan, seq, operator_compiler=None, repeats=4):
    runner = A._Runner(model, plan, operator_compiler)
    all_latencies, final_logits = [], None
    for rep in range(repeats):
        state = A._DecodeState(model, plan, 1, seq.shape[1] + 1)
        with torch.inference_mode():
            runner.forward(seq[:, :64], state, torch.tensor([0]), None, torch.tensor([63]), True)
            sample_latencies, rows = [], []
            for pos in range(64, 96):
                started = time.perf_counter()
                logits = runner.forward(seq[:, pos:pos + 1], state, None, torch.tensor([pos]), None, False)
                sample_latencies.append(time.perf_counter() - started)
                rows.append(logits[0].detach().cpu().numpy())
            if rep > 0:  # warm-up pass is excluded
                all_latencies.extend(sample_latencies)
            final_logits = np.stack(rows)
    return {
        "median_token_seconds": float(statistics.median(all_latencies)),
        "p95_token_seconds": float(np.percentile(all_latencies, 95)),
        "tokens_measured": len(all_latencies),
    }, final_logits


def main():
    torch.set_num_threads(2)
    model, _ = build_bench_model(scale=1.0, seed=5)
    model.eval().requires_grad_(False)
    seq = torch.randint(1, model.vocab_size, (1, 96), generator=torch.Generator().manual_seed(5))
    plan = A.decode_plan(model)

    unfolded_bytes, dequant_seconds = dequantize_frozen_weights_once(model)
    unfolded, ref_logits = decode_sample(model, plan, seq, operator_compiler=None)

    folder = BridgeFolder(model, install=False)
    fold_info = folder.prepare()
    try:
        folded, fold_logits = decode_sample(model, plan, seq, operator_compiler=folder)
    finally:
        folder.close()

    diff = np.abs(fold_logits - ref_logits)
    parity = {
        "max_abs_logit_error": float(diff.max()),
        "greedy_positions_equal": int(np.sum(fold_logits.argmax(-1) == ref_logits.argmax(-1))),
        "positions": int(ref_logits.shape[0]),
    }
    if parity["greedy_positions_equal"] != parity["positions"] or parity["max_abs_logit_error"] > 1e-4:
        raise AssertionError(f"unfolded/folded incremental parity failed: {parity}")

    delta = unfolded["median_token_seconds"] - folded["median_token_seconds"]
    result = {
        "fixture": "synthetic_random_v9b_shape",
        "weights": "dequantized FP32 once for both candidates",
        "threads": torch.get_num_threads(),
        "decode_context": 64,
        "decode_tokens": 32,
        "warmup_repeats": 1,
        "measured_repeats": 3,
        "unfolded": {**unfolded, "peer_weight_bytes": unfolded_bytes,
                     "dequantize_once_seconds": dequant_seconds},
        "folded": {**folded, **fold_info},
        "speedup_folded_over_unfolded": (
            unfolded["median_token_seconds"] / folded["median_token_seconds"]
            if folded["median_token_seconds"] > 0 else None
        ),
        "compile_break_even_tokens": (
            fold_info["fold_compile_seconds"] / delta if delta > 0 else None
        ),
        "parity": parity,
        "peak_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6,
    }
    print("FAIR_UNFOLDED_BASELINE_PASS")
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
