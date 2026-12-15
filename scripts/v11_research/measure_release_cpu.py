"""Measure bounded CPU algorithm comparisons without making capability claims."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
import torch.nn.functional as F

from tests.test_v11_distillation import _toy_model_and_tokenizer
from vincent.neural_fusion.v11_distillation import _safe_masked_ce
from vincent.neural_fusion.v11_inference import CompressedLatentKVCache, V11InferenceEngine


def compare(before, after, *, repeats=15):
    for _ in range(3):
        before()
        after()
    samples = [[], []]
    functions = (before, after)
    for i in range(repeats):
        for j in (i % 2, 1 - i % 2):
            start = perf_counter()
            functions[j]()
            samples[j].append((perf_counter() - start) * 1000)
    first, second = map(median, samples)
    return {"baseline_median_ms": round(first, 5), "candidate_median_ms": round(second, 5),
            "median_speedup": round(first / second, 3), "paired_repeats": repeats}


def measure():
    torch.set_num_threads(2)
    torch.manual_seed(19)
    x = torch.randn((2, 256, 8192), requires_grad=True)
    labels = torch.full((2, 256), -100)
    labels[:, -32:] = torch.randint(x.shape[-1], (2, 32))

    def dense_ce():
        ce = F.cross_entropy(x[:, :-1].reshape(-1, x.shape[-1]), labels[:, 1:].reshape(-1), ignore_index=-100)
        return ce, torch.autograd.grad(ce, x)[0]

    def gathered_ce():
        ce = _safe_masked_ce(x, labels)
        return ce, torch.autograd.grad(ce, x)[0]

    before, after = dense_ce(), gathered_ce()
    torch.testing.assert_close(before, after)
    ce = compare(dense_ce, gathered_ce)
    ce["baseline_ce_logit_elements"] = 2 * 255 * 8192
    ce["candidate_ce_logit_elements"] = 2 * 32 * 8192

    model, tokenizer = _toy_model_and_tokenizer()
    engine = V11InferenceEngine(model, tokenizer)
    ids = torch.randint(model.vocab_size, (1, 96))

    def forward(last_only, int8=False):
        cache = CompressedLatentKVCache(len(model.layers), model.d_model, model.kv_latent_dim, quantize_int8=int8)
        return engine.forward_cached(ids, cache, last_only=last_only), cache.memory_report()

    full, storage = forward(False)
    last, _ = forward(True)
    quant, compressed = forward(True, int8=True)
    torch.testing.assert_close(full[:, -1:], last, atol=1e-5, rtol=1e-5)
    projection = compare(lambda: forward(False), lambda: forward(True))
    projection.update(baseline_logit_elements=full.numel(), candidate_logit_elements=last.numel())
    return {"schema": "vincent-v11-cpu-performance-fixture-v1", "torch": str(torch.__version__), "threads": 2, "seed": 19,
            "training_ce_forward_backward": ce, "prefill": projection,
            "latent_kv": {"fp32_bytes": storage["actual_cache_bytes"], "int8_bytes": compressed["actual_cache_bytes"],
                          "int8_max_absolute_logit_delta": float((last - quant).abs().max())}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = json.dumps(measure(), indent=2, allow_nan=False)
    args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)
