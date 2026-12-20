"""Offline synthetic tests for isolated prefetch, adaptive generation and reproducibility."""
import copy
import json
import os
import statistics
import tempfile
import time

import pytest
import torch

from q480.engine import Cfg, StreamingModel
from q480.rangeio import RangeClient, TensorStore
from q480.repro import ActivationDigestTrace, tensor_sha256, runtime_metadata
from q480.speculative import (
    AdaptiveBlockSizer, PrefixKVCache, decode_block, generate_greedy_adaptive, prompt_lookup,
)
from q480.tinyfix import TINY, build_tiny, serve
from q480.lossless import encode_blocks, decode_block as decode_compressed_block, decode_all as decode_compressed_all


TOKENS = [17, 23, 41, 7, 52, 11, 65, 14]
PREFIX = [4, 9, 12]


class MemoryStore:
    """Read-only in-memory fixture store; no model files or remote traffic."""
    def __init__(self, tensors):
        self.tensors = tensors

    def get(self, name):
        return self.tensors[name]

    def get_many(self, names):
        return [self.get(name) for name in names]

    def get_rows(self, name, rows):
        return torch.cat([self.tensors[name][r:r + 1] for r in rows], dim=0)

    def prefetch(self, names):
        return None

    def drop(self, names):
        return None


def serial_greedy(model, prompt, count):
    kvs = [{} for _ in range(model.cfg.layers)]
    if len(prompt) > 1:
        model.forward(prompt[:-1], kvs, 0)
    pending = prompt[-1]
    output = []
    for i in range(count):
        logits, _ = model.forward([pending], kvs, len(prompt) - 1 + i)
        pending = int(logits.argmax(dim=-1).item())
        output.append(pending)
    return output


@pytest.mark.parametrize("attn", ["eager", "sdpa"])
def test_prefetch_on_off_same_block_workload_with_exact_parity(attn, capsys):
    """Isolate only speculative look-ahead scheduling; model workload is identical."""
    with tempfile.TemporaryDirectory() as directory, torch.inference_mode():
        build_tiny(directory, seed=44, shard="20KB")
        with open(os.path.join(directory, "model.safetensors.index.json")) as f:
            weight_map = json.load(f)["weight_map"]
        server, base, handler = serve(directory)
        observations = []
        parity = True

        def execute(prefetch_enabled):
            client = RangeClient(base, "tiny/test", "a" * 40, timeout=20, max_retries=1)
            store = TensorStore(client, weight_map, cache_bytes=0, workers=4)
            engine = StreamingModel(Cfg(TINY), store, window=2, attn=attn)
            kv = [{} for _ in range(TINY["num_hidden_layers"])]
            try:
                # Parse every shard header and build identical prefix KV outside
                # the timed section; this avoids metadata cold-start bias.
                for shard in sorted(set(weight_map.values())):
                    store.header(shard)
                engine.forward(PREFIX, kv, 0)
                prefix_copy = copy.deepcopy(kv)
                before = client.acct.snapshot()
                handler.delay_s = 0.002
                t0 = time.perf_counter()
                logits, result_kv = decode_block(
                    engine, TOKENS, kv, len(PREFIX),
                    prefetch_lookahead=prefetch_enabled,
                )
                elapsed = time.perf_counter() - t0
                handler.delay_s = 0.0
                after = client.acct.snapshot()
                assert not store.pending, "all prefetch futures must resolve"
                for a, z in zip(kv, prefix_copy):
                    assert torch.equal(a["k"], z["k"])
                    assert torch.equal(a["v"], z["v"])
                return {
                    "logits": torch.cat(logits, dim=1),
                    "kvs": result_kv,
                    "seconds": elapsed,
                    "network_bytes": after["bytes"] - before["bytes"],
                    "requests": after["requests"] - before["requests"],
                }
            finally:
                handler.delay_s = 0.0
                store.pool.shutdown(wait=True)

        try:
            # Alternate order to reduce systematic first/second-run bias.
            for trial in range(3):
                order = [False, True] if trial % 2 == 0 else [True, False]
                result = {}
                for enabled in order:
                    result[enabled] = execute(enabled)
                assert torch.equal(result[False]["logits"], result[True]["logits"])
                for a, b in zip(result[False]["kvs"], result[True]["kvs"]):
                    assert torch.equal(a["k"], b["k"])
                    assert torch.equal(a["v"], b["v"])
                observations.append({
                    "trial": trial,
                    "lookahead_disabled_seconds": round(result[False]["seconds"], 6),
                    "lookahead_enabled_seconds": round(result[True]["seconds"], 6),
                    "lookahead_disabled_network_bytes": result[False]["network_bytes"],
                    "lookahead_enabled_network_bytes": result[True]["network_bytes"],
                    "lookahead_disabled_requests": result[False]["requests"],
                    "lookahead_enabled_requests": result[True]["requests"],
                })
        finally:
            handler.delay_s = 0.0
            server.shutdown()
            server.server_close()

        off = statistics.median(x["lookahead_disabled_seconds"] for x in observations)
        on = statistics.median(x["lookahead_enabled_seconds"] for x in observations)
        receipt = {
            "kind": "synthetic_isolated_block_lookahead_prefetch_benchmark",
            "model": "locally_generated_tiny_qwen3_moe_bf16",
            "attention": attn,
            "workers": 4,
            "expert_window": 2,
            "injected_http_range_delay_ms": 2,
            "trials": observations,
            "median_lookahead_disabled_seconds": off,
            "median_lookahead_enabled_seconds": on,
            "observed_prefetch_speedup_ratio": (off / on if on > 0 else None),
            "exact_logits_kv_parity": True,
            "caller_prefix_unchanged": True,
            "pending_futures_after_decode": 0,
            "remote_weight_bytes": 0,
            "real_qwen480_speedup_verified": False,
            "note": "Same block decoder and tokens; only speculative look-ahead calls differ. On-demand TensorStore fetch is retained in both modes. Injected local-server delay is a synthetic stressor, not an external network benchmark.",
        }
        print("QWEN480_ISOLATED_PREFETCH_RECEIPT=" + json.dumps(receipt, sort_keys=True))
        assert all(x["lookahead_enabled_seconds"] >= 0 for x in observations)


def test_adaptive_generation_matches_serial_greedy_and_grows():
    with tempfile.TemporaryDirectory() as directory, torch.inference_mode():
        official = build_tiny(directory, seed=902, shard="2MB")
        cfg = Cfg(TINY)
        cfg.eos = None
        weights = official.state_dict()
        prompt = [4, 9, 12]
        expected = serial_greedy(StreamingModel(cfg, MemoryStore(weights)), prompt, 9)
        sizer = AdaptiveBlockSizer(initial=1, minimum=1, maximum=4)

        def exact_oracle_draft(history, limit):
            generated_so_far = len(history) - len(prompt)
            # The pending token predicts the first guess; every guess is verified.
            start = generated_so_far
            return expected[start:start + limit]

        result = generate_greedy_adaptive(
            StreamingModel(cfg, MemoryStore(weights)), prompt, 9,
            sizer=sizer, draft_fn=exact_oracle_draft, prefetch_lookahead=False,
        )
        assert result["tokens"] == expected
        assert result["sizer"]["full_acceptance_blocks"] >= 2
        assert result["sizer"]["current"] == 4
        assert len(result["history"]) == len(prompt) + len(expected)

        rejecting_sizer = AdaptiveBlockSizer(initial=1, minimum=1, maximum=4)

        def wrong_oracle_draft(history, limit):
            start = len(history) - len(prompt)
            return [((expected[start + i] + 1) % cfg.vocab) for i in range(limit)]

        rejected = generate_greedy_adaptive(
            StreamingModel(cfg, MemoryStore(weights)), prompt, 9,
            sizer=rejecting_sizer, draft_fn=wrong_oracle_draft,
            prefetch_lookahead=False,
        )
        assert rejected["tokens"] == expected
        assert rejected["sizer"]["rejected_blocks"] > 0
        # The final token is pending and intentionally excluded from the KV.
        for layer_kv in result["kvs"]:
            assert layer_kv["k"].shape[-2] == len(prompt) + len(expected) - 1
            assert layer_kv["v"].shape[-2] == len(prompt) + len(expected) - 1



def test_prefix_kv_cache_identity_budget_and_copy_isolation():
    with tempfile.TemporaryDirectory() as directory, torch.inference_mode():
        official = build_tiny(directory, seed=707, shard="2MB")
        cfg = Cfg(TINY)
        cfg.eos = None
        identity = {
            "model_revision": "tiny-fixture-v1",
            "config_sha256": "a" * 64,
            "tokenizer_sha256": "b" * 64,
            "attention": "eager",
            "prompt_ids": [4, 9, 12],
        }
        cache = PrefixKVCache(max_bytes=1 << 20)

        def run():
            return generate_greedy_adaptive(
                StreamingModel(cfg, MemoryStore(official.state_dict())),
                identity["prompt_ids"], 2,
                sizer=AdaptiveBlockSizer(initial=1, maximum=2),
                draft_fn=lambda history, limit: [],
                prefix_cache=cache, cache_identity=identity,
                prefetch_lookahead=False,
            )

        first = run()
        expected = list(first["tokens"])
        first["kvs"][0]["k"].zero_()
        second = run()
        assert second["tokens"] == expected
        assert cache.snapshot()["hits"] == 1
        assert cache.snapshot()["entries"] == 1
        changed = {**identity, "attention": "sdpa"}
        assert cache.get(changed) is None
        assert cache.snapshot()["misses"] == 2
        with pytest.raises(ValueError, match="prompt does not match"):
            generate_greedy_adaptive(
                StreamingModel(cfg, MemoryStore(official.state_dict())),
                [4, 9, 13], 1, prefix_cache=cache, cache_identity=identity,
            )

def test_prompt_lookup_prefers_longest_nonoverlapping_suffix():
    assert prompt_lookup([4, 5, 6, 9, 4, 5, 6], limit=4, max_suffix=3) == [9, 4, 5, 6]
    assert prompt_lookup([1, 2, 3, 7, 1, 2], limit=4, max_suffix=2) == [3, 7, 1, 2]
    assert prompt_lookup([1, 2, 3, 4], limit=4, max_suffix=3) == []
    with pytest.raises(ValueError):
        prompt_lookup([1, 2], limit=8)


@pytest.mark.parametrize("attn", ["eager", "sdpa"])
def test_activation_digests_and_cpu_metadata_are_repeatable(attn):
    with tempfile.TemporaryDirectory() as directory, torch.inference_mode():
        official = build_tiny(directory, seed=303, shard="2MB")
        cfg = Cfg(TINY)
        cfg.eos = None
        outputs, receipts, caches = [], [], []
        for _ in range(2):
            model = StreamingModel(cfg, MemoryStore(official.state_dict()), attn=attn)
            kv = [{} for _ in range(cfg.layers)]
            trace = ActivationDigestTrace()
            logits, _ = model.forward([4, 9, 12, 17], kv, 0, trace=trace)
            outputs.append(logits)
            caches.append(kv)
            receipts.append(trace.receipt())
        assert torch.equal(outputs[0], outputs[1])
        for a, b in zip(caches[0], caches[1]):
            assert torch.equal(a["k"], b["k"])
            assert torch.equal(a["v"], b["v"])
        assert receipts[0]["activations"] == receipts[1]["activations"]
        names = {item["name"] for item in receipts[0]["activations"]}
        assert {"attention.hidden_input", "attention.v_projection",
                "attention.v_cache", "attention.context", "layer.output"} <= names
        runtime = receipts[0]["runtime"]
        assert runtime["torch_num_threads"] >= 1
        assert "deterministic_algorithms" in runtime


@pytest.mark.parametrize("attn", ["eager", "sdpa"])
def test_cpu_thread_sweep_repeatability_and_exactness(attn, capsys):
    """Measure tiny CPU execution at 1/2/4 threads and record cross-setting parity."""
    with tempfile.TemporaryDirectory() as directory, torch.inference_mode():
        official = build_tiny(directory, seed=818, shard="2MB")
        weights = official.state_dict()
        previous = torch.get_num_threads()
        observations = []
        signatures = []
        try:
            for count in (1, 2, 4):
                torch.set_num_threads(count)
                samples = []
                for repeat in range(2):
                    cfg = Cfg(TINY)
                    cfg.eos = None
                    model = StreamingModel(cfg, MemoryStore(weights), attn=attn)
                    kvs = [{} for _ in range(cfg.layers)]
                    trace = ActivationDigestTrace()
                    start = time.perf_counter()
                    logits, _ = model.forward([4, 9, 12, 17], kvs, 0, trace=trace)
                    elapsed = time.perf_counter() - start
                    signature = [tensor_sha256(logits)]
                    for layer_kv in kvs:
                        signature.extend([tensor_sha256(layer_kv["k"]),
                                          tensor_sha256(layer_kv["v"])])
                    samples.append({"seconds": round(elapsed, 6), "signature": signature})
                    assert samples[0]["signature"] == signature
                signatures.append(samples[0]["signature"])
                observations.append({
                    "torch_num_threads": count,
                    "median_seconds": statistics.median(x["seconds"] for x in samples),
                    "repeat_exact": True,
                    "runtime": trace.receipt()["runtime"],
                })
        finally:
            torch.set_num_threads(previous)
        cross_thread_exact = all(x == signatures[0] for x in signatures[1:])
        receipt = {
            "kind": "synthetic_cpu_thread_sweep",
            "attention": attn,
            "thread_counts": [1, 2, 4],
            "observations": observations,
            "repeat_exact_within_each_configuration": True,
            "cross_thread_exact": cross_thread_exact,
            "remote_weight_bytes": 0,
            "real_qwen480_cpu_scaling_verified": False,
            "note": "Tiny in-memory model only. Cross-thread digest equality is reported, not assumed; measured differences forbid claiming bitwise equivalence across thread settings.",
        }
        print("QWEN480_CPU_THREAD_RECEIPT=" + json.dumps(receipt, sort_keys=True))


def test_independent_lossless_blocks_roundtrip_and_detect_corruption():
    with torch.inference_mode():
        torch.manual_seed(414)
        data = torch.randn(4096, dtype=torch.bfloat16).view(torch.uint8).numpy().tobytes()
        payload, manifest = encode_blocks(data, block_size=4096, level=6)
        restored = decode_compressed_all(payload, manifest)
        assert restored == data
        assert decode_compressed_block(payload, manifest, 0) == data[:4096]
        corrupt = bytearray(payload)
        corrupt[manifest["blocks"][0]["compressed_offset"]] ^= 0x01
        with pytest.raises(IOError, match="compressed block digest"):
            decode_compressed_block(corrupt, manifest, 0)
        report = {
            "kind": "synthetic_random_bf16_lossless_block_compression",
            "original_bytes": len(data),
            "compressed_bytes": len(payload),
            "compressed_to_original_ratio": len(payload) / len(data),
            "blocks": manifest["block_count"],
            "roundtrip_exact": True,
            "corruption_detected": True,
            "real_qwen480_weights_transformed": False,
        }
        print("QWEN480_LOSSLESS_BLOCK_RECEIPT=" + json.dumps(report, sort_keys=True))
