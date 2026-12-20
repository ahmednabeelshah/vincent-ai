#!/usr/bin/env python3
"""One bounded real-weight Qwen480 layer cache probe; no generation or scheduler."""
import argparse
import hashlib
import json
import os
import tempfile
import threading
import time
from pathlib import Path

import torch

from q480 import MODEL_REPO, PINNED_REVISION, EXPECTED_SHARDS, EXPECTED_TENSORS, EXPECTED_TOTAL_SIZE
from q480.engine import Cfg, StreamingModel, peak_rss_mb, rope_cos_sin
from q480.range_cache import RangeCache, admit_shared_ram_mib
from q480.rangeio import RangeClient, TensorStore

REQUEST = {
  "id": "001-real-layer-cache",
  "repo": "Qwen/Qwen3-Coder-480B-A35B-Instruct",
  "revision": "9d90cf8fca1bf7b7acca42d3fc9ae694a2194069",
  "layer": 31,
  "max_source_bytes": 4294967296,
  "disk_cache_bytes": 1610612736,
  "workers": 8,
  "window": 2,
  "seeds": [
    20261220,
    20261221
  ],
  "attn": "sdpa",
  "mode": "cold_A_warm_B_cold_B",
  "controller_activation": False
}
RAM_REQUEST = {
  "id": "002-real-layer-shared-ram",
  "repo": "Qwen/Qwen3-Coder-480B-A35B-Instruct",
  "revision": "9d90cf8fca1bf7b7acca42d3fc9ae694a2194069",
  "layer": 31,
  "max_source_bytes": 4294967296,
  "disk_cache_bytes": 0,
  "workers": 8,
  "window": 2,
  "seeds": [
    20261220,
    20261221
  ],
  "attn": "sdpa",
  "mode": "cold_A_warm_B_cold_B",
  "controller_activation": False,
  "shared_ram_cache_mib": 512,
  "admission": "shared-only"
}
# These are experiment-level limits, not a service quota or recurring workload.
GIB = 1 << 30


class ReadBudget:
    def __init__(self, limit):
        self.limit = limit
        self.used = 0
        self.lock = threading.Lock()

    def reserve(self, n):
        with self.lock:
            if n <= 0 or self.used + n > self.limit:
                raise IOError("bounded read budget exceeded")
            self.used += n


class BoundedClient(RangeClient):
    """Charge every attempted range, including whole small-file fallbacks.

    No transport retries. HEAD metadata is not a model-weight body. The range
    client checks total size, response range and length before returning bytes.
    """
    def __init__(self, budget):
        super().__init__("https://huggingface.co", MODEL_REPO, PINNED_REVISION, timeout=75, max_retries=1)
        self.budget = budget

    def get_range(self, fname, start, length):
        info = self.resolve(fname)
        size = info["size"]
        if size is None or size <= 0 or start < 0 or length <= 0 or start + length > size:
            raise IOError("unverified or invalid source span")
        # Small files may be returned as whole bodies; large files must be 206.
        self.budget.reserve((size if size <= (64 << 20) else length) + 1)
        return super().get_range(fname, start, length)


class LayerOnlyStore(TensorStore):
    """Disable speculative reads outside the measured layer, not any selected expert."""
    def __init__(self, client, weight_map, layer, **kwargs):
        super().__init__(client, weight_map, **kwargs)
        self.prefix = f"model.layers.{layer}."

    def prefetch(self, names):
        super().prefetch(n for n in names if n.startswith(self.prefix))

    def tensor_span(self, name):
        if not name.startswith(self.prefix):
            raise IOError("probe cannot retrieve other layers")
        return super().tensor_span(name)


def tensor_digest(t):
    return hashlib.sha256(bytes(t.detach().cpu().contiguous().view(torch.uint8).flatten().tolist())).hexdigest()


def read_json(client, name):
    n = client.resolve(name)["size"]
    if n is None or not 0 < n <= (32 << 20):
        raise IOError("unexpected metadata size")
    data = client.get_range(name, 0, n)
    return json.loads(data), hashlib.sha256(data).hexdigest()


def hook(layer, **kw):
    return {"expert_ids": kw["sel"].tolist(), "router_weight_sha256": tensor_digest(kw["rw"]),
            "router_logits_sha256": tensor_digest(kw["logits"])}


def measure(label, engine, layer, hidden, transport, cache=None):
    kv = {}
    cos, sin = rope_cos_sin(engine.cfg, torch.arange(1), hidden.dtype)
    before = transport.acct.snapshot()
    cb = cache.snapshot() if cache is not None else None
    tick = time.perf_counter()
    result, row = engine.layer_forward(layer, hidden, kv, cos, sin, hook=hook)
    wall = time.perf_counter() - tick
    after = transport.acct.snapshot()
    ca = cache.snapshot() if cache is not None else None
    selected = row["compare"]["expert_ids"][0]
    names = engine.attn_names(layer) + [n for e in selected for n in engine.expert_names(layer, e)]
    used_weights = {n: engine.store.ledger[n] for n in names}
    return {"label": label, "elapsed_seconds": wall, "network_bytes": after["bytes"] - before["bytes"],
            "network_requests": after["requests"] - before["requests"],
            "cache_hits": None if ca is None else ca["hits"] - cb["hits"],
            "cache_saved_bytes": None if ca is None else ca["saved_bytes"] - cb["saved_bytes"],
            "ram_hits": None if ca is None else ca["ram_hits"] - cb["ram_hits"],
            "ram_read_ns": None if ca is None else ca["ram_read_ns"] - cb["ram_read_ns"],
            "ram_write_ns": None if ca is None else ca["ram_write_ns"] - cb["ram_write_ns"],
            "disk_bytes_written": None if ca is None else ca["bytes_written"] - cb["bytes_written"],
            "output_sha256": tensor_digest(result), "kv_k_sha256": tensor_digest(kv["k"]),
            "kv_v_sha256": tensor_digest(kv["v"]), "router": row["compare"],
            "weights": used_weights}, result, kv


def run(request, report):
    if request not in (REQUEST, RAM_REQUEST):
        raise ValueError("request differs from reviewed probes")
    torch.set_num_threads(4)
    budget = ReadBudget(request["max_source_bytes"])
    client = BoundedClient(budget)
    report["request"] = request
    report["source_budget"] = budget.limit
    report["steps"] = []
    try:
        cfgd, config_sha = read_json(client, "config.json")
        idx, index_sha = read_json(client, "model.safetensors.index.json")
        wm = idx["weight_map"]
        if len(wm) != EXPECTED_TENSORS or len(set(wm.values())) != EXPECTED_SHARDS or idx["metadata"]["total_size"] != EXPECTED_TOTAL_SIZE:
            raise IOError("model index does not match pinned inventory")
        cfg = Cfg(cfgd)
        if cfg.layers != 62 or cfg.experts != 160 or cfg.topk != 8:
            raise IOError("unexpected model topology")
        report["metadata"] = {"config_sha256": config_sha, "index_sha256": index_sha,
                              "total_weight_bytes": EXPECTED_TOTAL_SIZE, "layers": cfg.layers,
                              "experts_per_layer": cfg.experts, "experts_per_token": cfg.topk}
        layer = request["layer"]
        a, b = [torch.randn((1, 1, cfg.hidden), generator=torch.Generator().manual_seed(s)).to(torch.bfloat16)
                for s in request["seeds"]]
        opts = dict(cache_bytes=2 * GIB, workers=request["workers"])
        with tempfile.TemporaryDirectory(prefix="q480-bounded-") as work:
            cache = RangeCache(client, work, request["disk_cache_bytes"],
                               admission=request.get("admission", "all"),
                               ram_budget=admit_shared_ram_mib(request.get("shared_ram_cache_mib", 0)))
            cached = LayerOnlyStore(cache, wm, layer, **opts)
            direct = LayerOnlyStore(client, wm, layer, **opts)
            try:
                fast = StreamingModel(cfg, cached, window=request["window"], attn=request["attn"])
                ref = StreamingModel(cfg, direct, window=request["window"], attn=request["attn"])
                with torch.inference_mode():
                    cold_a, _, _ = measure("cache_cold_A", fast, layer, a, client, cache)
                    report["steps"].append(cold_a)
                    warm_b, out_b, kv_b = measure("cache_warm_B", fast, layer, b, client, cache)
                    report["steps"].append(warm_b)
                    cold_b, ref_b, ref_kv = measure("uncached_B", ref, layer, b, client)
                    report["steps"].append(cold_b)
                if request == RAM_REQUEST:
                    metrics = cache.snapshot()
                    if not metrics["ram_hits"] or metrics["bytes_written"] != 0 or metrics["ram_used"] > metrics["ram_budget"]:
                        raise IOError("RAM-only cache contract failed")
                equal = (torch.equal(out_b, ref_b) and torch.equal(kv_b["k"], ref_kv["k"])
                         and torch.equal(kv_b["v"], ref_kv["v"])
                         and warm_b["router"] == cold_b["router"] and warm_b["weights"] == cold_b["weights"])
                report["bit_identical_B"] = bool(equal)
                report["cache_metrics"] = cache.snapshot()
                report["warm_B_network_savings_bytes"] = cold_b["network_bytes"] - warm_b["network_bytes"]
                report["warm_B_wall_ratio_uncached_over_cached"] = cold_b["elapsed_seconds"] / warm_b["elapsed_seconds"]
                if not equal:
                    raise IOError("cached real layer parity mismatch")
                report["status"] = "PASS"
            finally:
                cached.pool.shutdown(wait=True, cancel_futures=True)
                direct.pool.shutdown(wait=True, cancel_futures=True)
                cache.close()
    finally:
        report["charged_source_bytes"] = budget.used
        report["successful_network"] = client.acct.snapshot()
        report["peak_rss_mb"] = peak_rss_mb()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        budget = ReadBudget(8)
        budget.reserve(6)
        try:
            budget.reserve(3)
        except IOError:
            assert budget.used == 6
        else:
            raise AssertionError("budget ceiling failed")
        print("read budget contract passed")
        return
    if not args.request or not args.out:
        parser.error("request and out required")
    report = {"status": "FAILED", "github_run_id": os.environ.get("GITHUB_RUN_ID"),
              "head_sha": os.environ.get("GITHUB_SHA"), "cost_usd": 0,
              "kind": "real_model_layer31_synthetic_hidden_input",
              "complete_480b_forward": False, "controller_admission": "BLOCKED_NO_FULL_MODEL_CADENCE_EVIDENCE"}
    try:
        request = json.loads(args.request.read_text())
        if args.request.stem != request.get("id"):
            raise ValueError("request filename and reviewed id disagree")
        run(request, report)
    except Exception as exc:
        # Do not leak signed download locations or credentials in public receipts.
        report["error_type"] = type(exc).__name__
        report["status"] = "FAILED"
        raise SystemExit(1) from None
    finally:
        args.out.write_text(json.dumps(report, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
