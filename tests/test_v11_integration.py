"""End-to-end integration test exercising all 7 Vincent AI V11 workstreams together."""
from __future__ import annotations

import tempfile
from pathlib import Path

from tests.test_v11_distillation import _make_word_teacher, _toy_model_and_tokenizer
from vincent.neural_fusion.v11_distillation import V11DistillationConfig
from vincent.neural_fusion.v11_pipeline import run_v11_end_to_end
from vincent.neural_fusion.v11_trainer import V11TrainerConfig


def test_v11_complete_end_to_end_pipeline():
    parent, tok = _toy_model_and_tokenizer(seed=88)
    rows = [
        ("tr1", "train", "Long trade gross 14 fee 2.", "Net 12"),
        ("tr2", "train", "Long trade gross 22 fee 3.", "Net 19"),
        ("tr3", "train", "Long trade gross 30 fee 4.", "Net 26"),
        ("rp1", "replay", "Verify perpetual risk limit.", "Risk 2%"),
        ("ho1", "heldout", "Fresh unseen trade gross 50 fee 5.", "Net 45"),
    ]
    t1 = _make_word_teacher("peer_a", "org/a", "a" * 40, rows, style="sentencepiece", hidden_dim=12, seed=1)
    t2 = _make_word_teacher("peer_b", "org/b", "b" * 40, rows, style="byte_bpe", hidden_dim=16, seed=2)

    cfg = V11TrainerConfig(
        distillation=V11DistillationConfig(steps=4, batch_size=2, max_seq_len=128, ngram_leak_n=5),
        device_policy="cpu",
    )

    with tempfile.TemporaryDirectory() as tmp:
        receipt = run_v11_end_to_end(
            parent,
            tok,
            [t1, t2],
            Path(tmp) / "v11_run",
            trainer_config=cfg,
            target_context_len=256,
            benchmark_seed=20261215,
        )
        assert receipt["source_backbone"] is None
        assert receipt["external_api_calls"] == 0
        assert receipt["fusion_audit"]["teacher_count"] == 2
        assert receipt["training"]["global_step"] == 4
        assert receipt["training"]["skipped_nonfinite_steps"] == 0
        assert receipt["context_extension"]["target_max_seq_len"] == 256
        assert receipt["memory_integrity"]["integrity_ok"] is True
        assert receipt["trunk_quantization"]["compression_ratio"] > 2.0
        assert receipt["benchmark_comparison"]["gates"]["contamination_clean"] is True
        assert receipt["benchmark_comparison"]["gates"]["peer_retention_passed"] is True
        assert (Path(tmp) / "v11_run" / "v11_pipeline_receipt.json").is_file()


if __name__ == "__main__":
    test_v11_complete_end_to_end_pipeline()
    print("PASS test_v11_complete_end_to_end_pipeline")
