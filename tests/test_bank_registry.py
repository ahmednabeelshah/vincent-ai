"""Unit tests for persistent DeepSeek-1214 replacement and Qwen4 28th-bank registry."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn

from vincent.model_ingestion.bank_registry import (
    DEEPSEEK_1214_REPLACEMENT_SPEC,
    QWEN4_BANK28_SPEC,
    AdaptiveBankAdapter,
    IntegratedBankSpec,
    PermanentBankRegistry,
)


def _tiny_adapter(spec: IntegratedBankSpec, d_vin: int = 8, in_dim: int = 16, inter: int = 6) -> AdaptiveBankAdapter:
    torch.manual_seed(0)
    expert = {
        "gate_proj.weight": torch.randn(inter, in_dim) * 0.1,
        "up_proj.weight": torch.randn(inter, in_dim) * 0.1,
        "down_proj.weight": torch.randn(in_dim, inter) * 0.1,
    }
    return AdaptiveBankAdapter(
        spec=spec,
        proj_in=torch.randn(in_dim, d_vin) * 0.1,
        x_mean=torch.zeros(1, d_vin),
        y_mean=torch.zeros(1, in_dim),
        y_std=torch.ones(1, in_dim),
        bridge_out=torch.randn(d_vin, in_dim) * 0.1,
        gate_alpha=0.05,
        router_bias=-2.5,
        expert_weights=expert,
    )


class _DummyLayer(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.moe_norm = nn.LayerNorm(d)


class _DummyModel(nn.Module):
    def __init__(self, d: int = 8):
        super().__init__()
        self.layers = nn.ModuleList([_DummyLayer(d)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers[0].moe_norm(x)


class BankRegistryTests(unittest.TestCase):
    def test_canonical_specs_match_v9b_mapping(self):
        self.assertEqual(DEEPSEEK_1214_REPLACEMENT_SPEC.layer, 0)
        self.assertEqual(DEEPSEEK_1214_REPLACEMENT_SPEC.peer_idx, 6)
        self.assertEqual(DEEPSEEK_1214_REPLACEMENT_SPEC.replaces_repo, "deepseek-ai/DeepSeek-V4.1-Flash-1017")
        self.assertEqual(QWEN4_BANK28_SPEC.role, "append_bank_28")
        self.assertEqual(QWEN4_BANK28_SPEC.peer_idx, 8)

    def test_manifest_save_restore_and_exact_parity(self):
        ds = _tiny_adapter(DEEPSEEK_1214_REPLACEMENT_SPEC)
        qw = _tiny_adapter(QWEN4_BANK28_SPEC)
        ew = {
            ds.spec.bank_id: ds._expert_weights,
            qw.spec.bank_id: qw._expert_weights,
        }
        reg = PermanentBankRegistry({ds.spec.bank_id: ds, qw.spec.bank_id: qw})
        with tempfile.TemporaryDirectory() as tmp:
            mp = reg.save_manifest(tmp, parent_manifest_sha256="bea9fece", promoted=False)
            self.assertTrue(mp.is_file())
            restored = PermanentBankRegistry.restore_from_manifest(mp, expert_weights_by_bank=ew)
            self.assertEqual(set(restored.adapters), {ds.spec.bank_id, qw.spec.bank_id})
            x = torch.randn(1, 4, 8)
            m1, m2 = _DummyModel(8), _DummyModel(8)
            m2.load_state_dict(m1.state_dict())
            orig_state = {k: v.clone() for k, v in m1.state_dict().items()}
            reg.attach(m1)
            restored.attach(m2)
            with torch.no_grad():
                y1, y2 = m1(x), m2(x)
            self.assertTrue(torch.allclose(y1, y2, atol=1e-6))
            reg.detach()
            restored.detach()
            # Parent weights remain strictly unchanged.
            for k, v in m1.state_dict().items():
                self.assertTrue(torch.equal(v, orig_state[k]))

    def test_tampered_overlay_fails_closed(self):
        ds = _tiny_adapter(DEEPSEEK_1214_REPLACEMENT_SPEC)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ds.safetensors"
            ds.save_overlay(path)
            with self.assertRaises(ValueError):
                AdaptiveBankAdapter.load_overlay(
                    path,
                    spec=DEEPSEEK_1214_REPLACEMENT_SPEC,
                    expected_sha256="0" * 64,
                )

    def test_adaptive_router_starts_conservative(self):
        ad = _tiny_adapter(QWEN4_BANK28_SPEC)
        x = torch.randn(2, 5, 8)
        g = ad.compute_routing_gate(x)
        self.assertLess(float(g.mean().item()), 0.15)


if __name__ == "__main__":
    unittest.main()
