"""Adversarial tests: memory accounting, frozen parameters, GPU capability and checkpoint safety."""
from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from tests.test_v11_distillation import _toy_model_and_tokenizer
from vincent.neural_fusion import v11_trainer as vt
from vincent.neural_fusion.v11_trainer import estimate_v11_training_memory


def test_frozen_parameters_are_counted_in_memory():
    model, _ = _toy_model_and_tokenizer(seed=91)
    base = estimate_v11_training_memory(model, batch_size=1, seq_len=8)
    for p in model.parameters():
        p.requires_grad_(False)
    frozen = estimate_v11_training_memory(model, batch_size=1, seq_len=8)
    assert frozen["trainable_parameters"] == 0 and frozen["frozen_parameters"] == base["trainable_parameters"] + base["frozen_parameters"]
    assert frozen["param_bytes"] == base["param_bytes"] > 0            # frozen weights still occupy memory
    assert frozen["optimizer_and_grad_bytes"] == 0
    assert frozen["estimated_total_bytes"] > 0


def test_bf16_autocast_does_not_halve_fp32_master_weights():
    model, _ = _toy_model_and_tokenizer(seed=92)
    f32 = estimate_v11_training_memory(model, batch_size=2, seq_len=32, use_bf16=False)
    b16 = estimate_v11_training_memory(model, batch_size=2, seq_len=32, use_bf16=True)
    assert b16["param_bytes"] == f32["param_bytes"]
    assert b16["activation_bytes"] * 2 == f32["activation_bytes"]


def test_extra_modules_and_logits_are_accounted():
    model, _ = _toy_model_and_tokenizer(seed=93)
    plain = estimate_v11_training_memory(model, batch_size=2, seq_len=32)
    proj = nn.Linear(64, 64)
    extra = estimate_v11_training_memory(model, batch_size=2, seq_len=32, extra_modules=(proj, None))
    assert extra["trainable_parameters"] == plain["trainable_parameters"] + sum(p.numel() for p in proj.parameters())
    assert plain["logits_bytes"] > 0
    assert estimate_v11_training_memory(model, batch_size=2, seq_len=64)["logits_bytes"] == 2 * plain["logits_bytes"]
    assert estimate_v11_training_memory(model, batch_size=2, seq_len=32, has_replay=False)["logits_bytes"] < plain["logits_bytes"]


def test_estimate_scales_monotonically_with_batch_and_sequence():
    model, _ = _toy_model_and_tokenizer(seed=94)
    a = estimate_v11_training_memory(model, batch_size=1, seq_len=16)["estimated_total_bytes"]
    b = estimate_v11_training_memory(model, batch_size=4, seq_len=64)["estimated_total_bytes"]
    assert b > a


def test_pre_ampere_gpu_never_reports_bf16(monkeypatch):
    class P:  # Turing T4: sm_75
        total_memory = 16 * 1024**3
        major, minor = 7, 5
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda i=0: "Tesla T4")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i=0: P)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *a, **k: True)  # emulated bf16 claims support
    hw = vt.detect_hardware_profile()
    assert hw.cuda_available and hw.bf16_supported is False and hw.gpu_compute_capability == (7, 5)


def test_ampere_a10g_reports_bf16(monkeypatch):
    class P:
        total_memory = 24 * 1024**3
        major, minor = 8, 6
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda i=0: "NVIDIA A10G")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i=0: P)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *a, **k: True)
    assert vt.detect_hardware_profile().bf16_supported is True


def test_resume_rejects_tampered_checkpoint_and_uses_weights_only(monkeypatch):
    model, tok = _toy_model_and_tokenizer(seed=95)
    tr = vt.V11UnifiedTrainer(model, tok, vt.V11TrainerConfig(use_reasoning_aux_heads=False))
    with tempfile.TemporaryDirectory() as d:
        ck = Path(d) / "r.pt"
        tr.save_resume_checkpoint(ck)
        seen = {}
        real = torch.load
        def spy(*a, **k):
            seen.update(k)
            return real(*a, **k)
        monkeypatch.setattr(torch, "load", spy)
        assert tr.load_resume_checkpoint(ck) == 0
        assert seen.get("weights_only") is True
        raw = bytearray(ck.read_bytes())
        raw[len(raw) // 2] ^= 0xFF
        ck.write_bytes(bytes(raw))
        with pytest.raises(ValueError, match="mismatch"):
            tr.load_resume_checkpoint(ck)
