"""Adversarial & integration tests for Vincent AI V11 extended context & semantic memory."""
from __future__ import annotations

import contextlib
import sqlite3
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch

from vincent.neural_fusion.v11_context_memory import (
    PersistentSemanticMemory,
    StreamingContextWindow,
    apply_v11_yarn_rope,
    native_model_embedding,
)
from vincent.neural_fusion.vincent_native.architecture import build_vincent_native_model
from vincent.neural_fusion.vincent_native.tokenizer import VincentNeutralTokenizer


@contextlib.contextmanager
def _raises(exc_type, match: str = ""):
    try:
        yield
    except exc_type as exc:
        if match and match.lower() not in str(exc).lower():
            raise AssertionError(f"Expected {match!r} in {str(exc)!r}")
        return
    raise AssertionError(f"Expected {exc_type.__name__} to be raised")


def _toy_model():
    tok = VincentNeutralTokenizer.train(["Trading fee rate risk cap stop loss context window"], num_merges=32)
    g = torch.Generator().manual_seed(33)
    peers = [
        SimpleNamespace(
            repo=f"peer/p{i}",
            revision=f"{i:040x}",
            kind="matrix_proj",
            quant_format="F32",
            tensors={"weight": torch.randn(10, 12, generator=g) * 0.15},
            source_hashes={"w": "a" * 64},
            rights={"resolution_category": "FIXTURE"},
        )
        for i in range(4)
    ]
    model, _ = build_vincent_native_model(
        peers, vocab_size=tok.vocab_size, d_model=16, num_heads=2, kv_latent_dim=8, num_layers=2, max_seq_len=64
    )
    return model, tok


def test_yarn_rope_scaling_extends_context_and_preserves_finiteness():
    model, tok = _toy_model()
    rep = apply_v11_yarn_rope(model, target_max_seq_len=256, original_max_seq_len=64)
    assert rep["scale_factor"] == 4.0 and model.max_seq_len == 256
    assert model.config["rope_yarn_original_length"] == 64
    assert model.config["rope_yarn_beta_fast"] == 32.0
    assert model.config["rope_yarn_beta_slow"] == 1.0

    x = torch.randint(0, tok.vocab_size, (1, 160))
    out = model(x)["logits"]
    assert out.shape == (1, 160, tok.vocab_size) and torch.isfinite(out).all()

    emb = native_model_embedding(model, tok, "Risk cap 2 percent per trade")
    assert emb.shape == (16,) and abs(float((emb ** 2).sum()) - 1.0) < 1e-4


def test_streaming_context_window_preserves_sinks_and_bounds_length():
    win = StreamingContextWindow(window_size=32, num_sink_tokens=4)
    seq = list(range(100))
    compacted, stats = win.compact_ids(seq)
    assert len(compacted) == 32 and stats["evicted_tokens"] == 68
    assert compacted[:4] == [0, 1, 2, 3] and compacted[-28:] == list(range(72, 100))
    chunks = win.iter_prefill_chunks(seq, chunk_size=10)
    assert [len(c) for c in chunks] == [10, 10, 10, 2]


def test_persistent_memory_conflict_versioning_split_isolation_eviction_and_tamper():
    _, tok = _toy_model()
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "vincent_mem.sqlite"
        with PersistentSemanticMemory(db, embed_dim=64, max_entries=4) as mem:
            r1 = mem.add("BTC max leverage is 5x.", entity="BTC", fact_key="max_leverage", split_tag="general")
            assert r1["status"] == "inserted" and r1["version"] == 1
            r_dup = mem.add("BTC max leverage is 5x.", entity="BTC", fact_key="max_leverage", split_tag="general")
            assert r_dup["status"] == "deduplicated"
            r2 = mem.add("BTC max leverage is 3x.", entity="BTC", fact_key="max_leverage", split_tag="general")
            assert r2["status"] == "updated_conflict" and r2["version"] == 2 and r2["conflicts_superseded"] == 1

            mem.add("HELDOUT_SECRET_TOKEN=99991111 BTC leverage", split_tag="heldout")
            hits = mem.query("What is BTC max leverage?", top_k=5, exclude_splits=("heldout",))
            assert len(hits) == 1 and "3x" in hits[0]["content"]
            assert all("HELDOUT_SECRET_TOKEN" not in h["content"] for h in hits)

            for i in range(6):
                mem.add(f"Risk policy item number {i} for perpetual futures.", split_tag="general", importance=0.5)
            aug, sel = mem.build_memory_augmented_prompt("BTC max leverage?", tok, max_memory_tokens=80)
            assert "Verified Context Memory:" in aug and len(sel) >= 1

        conn = sqlite3.connect(str(db))
        conn.execute("UPDATE memories SET content = 'TAMPERED PAYLOAD' WHERE rowid = (SELECT MIN(rowid) FROM memories)")
        conn.commit()
        conn.close()

        with PersistentSemanticMemory(db, embed_dim=64) as mem2:
            with _raises(ValueError, "tampered"):
                mem2.query("anything")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
