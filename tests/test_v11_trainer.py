"""Adversarial & integration tests for Vincent AI V11 CPU-first / GPU-ready unified trainer."""
from __future__ import annotations

import contextlib
import tempfile
from pathlib import Path

import torch

from tests.test_v11_distillation import _make_word_teacher, _toy_model_and_tokenizer
from vincent.neural_fusion.v11_distillation import V11DistillationConfig, fuse_multi_teacher_targets
from vincent.neural_fusion.v11_trainer import (
    V11TrainerConfig,
    V11UnifiedTrainer,
    detect_hardware_profile,
    estimate_v11_training_memory,
)


@contextlib.contextmanager
def _raises(exc_type, match: str = ""):
    try:
        yield
    except exc_type as exc:
        if match and match.lower() not in str(exc).lower():
            raise AssertionError(f"Expected {match!r} in {str(exc)!r}")
        return
    raise AssertionError(f"Expected {exc_type.__name__} to be raised")


def test_hardware_detection_memory_guard_and_dry_run():
    model, tok = _toy_model_and_tokenizer(seed=71)
    hw = detect_hardware_profile()
    assert hw.cpu_count >= 1
    mem = estimate_v11_training_memory(model, batch_size=2, seq_len=128)
    assert mem["fits_cpu_16gb"] is True and mem["estimated_total_bytes"] > 0

    with _raises(MemoryError, "exceeds cap"):
        V11UnifiedTrainer(model, tok, V11TrainerConfig(max_memory_gb=1e-9))

    rows = [
        ("t1", "train", "Gross 15 fee 2 compute net.", "Net is 13"),
        ("t2", "train", "Gross 25 fee 3 compute net.", "Net is 22"),
        ("h1", "heldout", "Fresh unseen prompt forty.", "Net is 36"),
    ]
    art = _make_word_teacher("ta", "org/a", "a" * 40, rows, hidden_dim=12)
    dcfg = V11DistillationConfig(steps=4, batch_size=2, max_seq_len=128, ngram_leak_n=5)
    exs, _ = fuse_multi_teacher_targets(tok, [art], config=dcfg)
    tr = V11UnifiedTrainer(model, tok, V11TrainerConfig(distillation=dcfg, dry_run=True), teacher_dims={"ta": 12})
    _, dry_rep = tr.fit(exs[:2], heldout_examples=exs[2:])
    assert dry_rep["status"] == "DRY_RUN_PREFLIGHT_OK" and dry_rep["steps_applied"] == 0


def test_atomic_resumable_checkpoint_and_tamper_detection():
    model, tok = _toy_model_and_tokenizer(seed=72)
    rows = [
        ("t1", "train", "Alpha margin calculation 10.", "Margin 10"),
        ("t2", "train", "Beta margin calculation 20.", "Margin 20"),
        ("r1", "replay", "Collateral check 50 USDT.", "Buffer 50"),
    ]
    art = _make_word_teacher("ta", "org/a", "a" * 40, rows, hidden_dim=12)
    dcfg_part1 = V11DistillationConfig(steps=3, batch_size=2, max_seq_len=128, ngram_leak_n=5)
    exs, _ = fuse_multi_teacher_targets(tok, [art], config=dcfg_part1)
    train_ex, replay_ex = exs[:2], exs[2:]

    with tempfile.TemporaryDirectory() as tmp:
        ckpt = Path(tmp) / "resume.pt"
        t1 = V11UnifiedTrainer(
            model,
            tok,
            V11TrainerConfig(distillation=dcfg_part1, checkpoint_every=2),
            teacher_dims={"ta": 12},
        )
        m1, rep1 = t1.fit(train_ex, replay_examples=replay_ex, resume_path=ckpt)
        assert rep1["global_step"] == 3 and ckpt.is_file()

        dcfg_part2 = V11DistillationConfig(steps=5, batch_size=2, max_seq_len=128, ngram_leak_n=5)
        t2 = V11UnifiedTrainer(model, tok, V11TrainerConfig(distillation=dcfg_part2), teacher_dims={"ta": 12})
        loaded_step = t2.load_resume_checkpoint(ckpt)
        assert loaded_step == 3
        m2, rep2 = t2.fit(train_ex, replay_examples=replay_ex, resume_path=ckpt)
        assert rep2["global_step"] == 5 and rep2["steps_applied_in_call"] == 2
        assert all(torch.isfinite(p).all() for p in m2.parameters())

        raw = bytearray(ckpt.read_bytes())
        raw[-1] ^= 0xFF
        ckpt.write_bytes(bytes(raw))
        t3 = V11UnifiedTrainer(model, tok, V11TrainerConfig(distillation=dcfg_part2), teacher_dims={"ta": 12})
        with _raises(ValueError, "sha-256 mismatch"):
            t3.load_resume_checkpoint(ckpt)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
