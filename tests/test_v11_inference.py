"""Adversarial & integration tests for Vincent AI V11 KV-cache & quantized inference."""
from __future__ import annotations

import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch

from vincent.neural_fusion.v11_context_memory import PersistentSemanticMemory
from vincent.neural_fusion.v11_inference import (
    CompressedLatentKVCache,
    V11InferenceConfig,
    V11InferenceEngine,
    quantize_model_trunk_int8,
)
from vincent.neural_fusion.vincent_native.architecture import build_vincent_native_model
from vincent.neural_fusion.vincent_native.tokenizer import VincentNeutralTokenizer


def _toy_model_and_tok():
    tok = VincentNeutralTokenizer.train(
        ["Calculate net PnL after taker fees and margin requirement for BTCUSDT."], num_merges=32
    )
    g = torch.Generator().manual_seed(44)
    peers = [
        SimpleNamespace(
            repo=f"peer/p{i}",
            revision=f"{i:040x}",
            kind="matrix_proj",
            quant_format="F32",
            tensors={"weight": torch.randn(12, 16, generator=g) * 0.15},
            source_hashes={"w": "a" * 64},
            rights={"resolution_category": "FIXTURE"},
        )
        for i in range(4)
    ]
    model, _ = build_vincent_native_model(
        peers, vocab_size=tok.vocab_size, d_model=16, num_heads=2, kv_latent_dim=8, num_layers=2, max_seq_len=128
    )
    return model, tok


def test_compressed_latent_kv_cache_exact_parity_and_int8_savings():
    model, tok = _toy_model_and_tok()
    engine_fp32 = V11InferenceEngine(model, tok, config=V11InferenceConfig(quantize_kv_int8=False))
    prompt = "Calculate net PnL after taker fees."
    ids = tok.encode(tok.render_chat([{"role": "user", "content": prompt}], add_generation_prompt=True))
    x = torch.tensor([ids], dtype=torch.long)

    with torch.no_grad():
        full_logits = model(x)["logits"]
        cache = CompressedLatentKVCache(len(model.layers), model.d_model, model.kv_latent_dim, quantize_int8=False)
        split = max(1, len(ids) - 3)
        parts = [engine_fp32.forward_cached(x[:, :split], cache)]
        for t in range(split, len(ids)):
            parts.append(engine_fp32.forward_cached(x[:, t : t + 1], cache))
        cached_logits = torch.cat(parts, dim=1)
        err_fp32 = float((full_logits - cached_logits).abs().max().item())
    assert err_fp32 < 1e-4, f"FP32 KV-cache parity error too high: {err_fp32}"
    rep_fp32 = cache.memory_report()
    assert rep_fp32["kv_compression_ratio"] == 4.0

    cache_q8 = CompressedLatentKVCache(len(model.layers), model.d_model, model.kv_latent_dim, quantize_int8=True)
    with torch.no_grad():
        parts_q8 = [engine_fp32.forward_cached(x[:, :split], cache_q8)]
        for t in range(split, len(ids)):
            parts_q8.append(engine_fp32.forward_cached(x[:, t : t + 1], cache_q8))
        logits_q8 = torch.cat(parts_q8, dim=1)
        err_q8 = float((full_logits - logits_q8).abs().max().item())
    assert err_q8 < 0.05
    rep_q8 = cache_q8.memory_report()
    assert rep_q8["actual_cache_bytes"] < rep_fp32["actual_cache_bytes"]
    assert rep_q8["kv_compression_ratio"] > rep_fp32["kv_compression_ratio"]

    cache_win = CompressedLatentKVCache(
        len(model.layers), model.d_model, model.kv_latent_dim, quantize_int8=True, max_cache_tokens=10, num_sink_tokens=2
    )
    with torch.no_grad():
        engine_fp32.forward_cached(x, cache_win)
    assert cache_win.cached_tokens <= 10


def test_trunk_int8_quantization_preserves_parent_and_reduces_bytes():
    model, tok = _toy_model_and_tok()
    orig_snapshot = {k: v.detach().clone() for k, v in model.state_dict().items()}
    q_model, q_rep = quantize_model_trunk_int8(model, quantize_lm_head=False, min_elements=32)

    assert q_rep["layers_quantized"] >= 8
    assert q_rep["compression_ratio"] > 2.0
    assert q_rep["max_weight_rel_l2_error"] < 0.02
    for k, v in model.state_dict().items():
        assert torch.equal(orig_snapshot[k], v)

    x = torch.randint(0, tok.vocab_size, (1, 12))
    with torch.no_grad():
        y_orig = model(x)["logits"]
        y_q = q_model(x)["logits"]
    assert torch.isfinite(y_q).all()
    assert float((y_orig - y_q).abs().max().item()) < 0.25


def test_streaming_generation_sparse_routing_and_memory_integration():
    model, tok = _toy_model_and_tok()
    with tempfile.TemporaryDirectory() as tmp:
        with PersistentSemanticMemory(Path(tmp) / "m.sqlite", embed_dim=32) as mem:
            mem.add("Taker fee is 0.1% on perpetual contracts.", split_tag="general")
            eng = V11InferenceEngine(
                model,
                tok,
                config=V11InferenceConfig(
                    quantize_kv_int8=True,
                    sparse_top_k=1,
                    prefill_chunk_size=8,
                    repetition_penalty=1.15,
                    top_p=0.9,
                ),
                memory=mem,
            )
            res = eng.generate("What is the taker fee?", max_new_tokens=10, temperature=0.0, use_memory=True)
            assert res["generated_tokens"] >= 1
            assert res["retrieved_memory_count"] == 1
            assert res["kv_cache"]["quantize_int8"] is True
            assert res["tokens_per_second"] > 0.0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
