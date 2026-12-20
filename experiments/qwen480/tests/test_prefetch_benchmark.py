"""Bounded, offline serial-vs-prefetch benchmark using a real local HTTP Range server.

No Qwen480 weights, internet model downloads, deployment, or performance claims
outside this synthetic tiny checkpoint. Benchmarks are observational, not pass
conditions: latency noise must never masquerade as measured acceleration.
"""
import copy
import json
import os
import statistics
import tempfile
import time
from pathlib import Path

import pytest
import torch

from q480.engine import Cfg, StreamingModel
from q480.rangeio import RangeClient, TensorStore
from q480.speculative import decode_block
from q480.tinyfix import TINY, build_tiny, serve

TOKENS = [17, 23, 41, 7, 52, 11, 65, 14]
PREFIX = [4, 9, 12]


@pytest.mark.parametrize("attn", ["eager", "sdpa"])
def test_local_http_prefetch_latency_and_exactness(attn, capsys):
    # Two short trials are enough to report observed latency without claiming
    # statistical significance. The benchmark intentionally uses a tiny model.
    with tempfile.TemporaryDirectory() as directory, torch.inference_mode():
        build_tiny(directory, seed=44, shard="20KB")
        with open(os.path.join(directory, "model.safetensors.index.json")) as f:
            weight_map = json.load(f)["weight_map"]
        server, base, _ = serve(directory)
        observations = []
        try:
            for trial in range(2):
                out = {}
                for mode in ("serial", "block"):
                    client = RangeClient(base, "tiny/test", "a" * 40,
                                         timeout=20, max_retries=1)
                    store = TensorStore(client, weight_map, cache_bytes=0, workers=4)
                    engine = StreamingModel(Cfg(TINY), store, window=2, attn=attn)
                    kv = [{} for _ in range(TINY["num_hidden_layers"])]
                    try:
                        engine.forward(PREFIX, kv, 0)
                        before = copy.deepcopy(kv)
                        t0 = time.perf_counter()
                        if mode == "serial":
                            logits = []
                            for offset, token in enumerate(TOKENS):
                                logits.append(engine.forward(
                                    [token], kv, len(PREFIX) + offset
                                )[0])
                            result_kv = kv
                        else:
                            logits, result_kv = decode_block(
                                engine, TOKENS, kv, len(PREFIX)
                            )
                            for a, z in zip(kv, before):
                                assert torch.equal(a["k"], z["k"])
                                assert torch.equal(a["v"], z["v"])
                        elapsed = time.perf_counter() - t0
                        assert not store.pending, "prefetch futures must be resolved"
                        out[mode] = {
                            "elapsed_seconds": elapsed,
                            "network_bytes": client.acct.snapshot()["bytes"],
                            "logits": torch.cat(logits, dim=1),
                            "kvs": result_kv,
                        }
                    finally:
                        store.pool.shutdown(wait=True)
                assert torch.equal(out["serial"]["logits"], out["block"]["logits"])
                for a, z in zip(out["serial"]["kvs"], out["block"]["kvs"]):
                    assert torch.equal(a["k"], z["k"])
                    assert torch.equal(a["v"], z["v"])
                observations.append({
                    "trial": trial,
                    "serial_seconds": round(out["serial"]["elapsed_seconds"], 6),
                    "block_prefetch_seconds": round(out["block"]["elapsed_seconds"], 6),
                    "serial_network_bytes_including_prefix": out["serial"]["network_bytes"],
                    "block_network_bytes_including_prefix": out["block"]["network_bytes"],
                })
        finally:
            server.shutdown()
            server.server_close()
        serial = [x["serial_seconds"] for x in observations]
        block = [x["block_prefetch_seconds"] for x in observations]
        receipt = {
            "kind": "synthetic_local_http_serial_vs_prefetch_observation",
            "model": "locally_generated_tiny_qwen3_moe_bf16",
            "attention": attn,
            "trials": observations,
            "median_serial_seconds": statistics.median(serial),
            "median_block_prefetch_seconds": statistics.median(block),
            "exact_logits_kv_parity": True,
            "remote_weight_bytes": 0,
            "real_qwen480_speedup_verified": False,
            "note": "Nonisolated two-trial wall-clock observation; block-vs-serial also changes weight reuse. Neither isolated prefetch speedup nor real-model extrapolation.",
        }
        # Printed receipt appears in the Actions parity log; no tracked output
        # or incidental native/prod modifications.
        print("QWEN480_SYNTHETIC_LATENCY_RECEIPT=" + json.dumps(receipt, sort_keys=True))
        assert all(x["serial_seconds"] >= 0 and x["block_prefetch_seconds"] >= 0
                   for x in observations)
