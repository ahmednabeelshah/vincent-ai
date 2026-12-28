"""Measure actual CUDA work; unavailable comparisons remain null."""
import json
import math
import os
import time
from pathlib import Path


def gradient_cosine(reference, candidate):
    import torch
    if not reference or reference.keys() != candidate.keys():
        raise ValueError("Gradient coverage mismatch")
    dot = a2 = b2 = 0.0
    for name, a in reference.items():
        b = candidate[name]
        if a.shape != b.shape:
            raise ValueError("Gradient shape mismatch")
        a, b = a.detach().double().cpu(), b.detach().double().cpu()
        dot += (a * b).sum().item()
        a2 += a.square().sum().item()
        b2 += b.square().sum().item()
    if not a2 or not b2 or not all(map(math.isfinite, (dot, a2, b2))):
        return None
    return max(-1.0, min(1.0, dot / math.sqrt(a2 * b2)))


def measure_step(work, input_tokens, supervised_tokens):
    import torch
    if input_tokens <= 0 or supervised_tokens <= 0:
        raise ValueError("Token counts must be positive")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    loss = float(work())
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    if not math.isfinite(loss) or seconds <= 0:
        raise FloatingPointError("Invalid measurement")
    return dict(step_seconds=seconds, loss=loss,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                input_tokens=input_tokens, supervised_tokens=supervised_tokens,
                tokens_per_second=input_tokens / seconds,
                supervised_tokens_per_second=supervised_tokens / seconds)


def write_receipt(path, receipt):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    with tmp.open("x") as handle:
        json.dump(receipt, handle, indent=2, allow_nan=False)
    os.replace(tmp, path)
