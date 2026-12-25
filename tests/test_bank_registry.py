"""Unit tests for true nn.Module DeepSeek-1214 replacement and Qwen4 28th bank."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn

from vincent.model_ingestion.bank_registry import (
    DEEPSEEK_1214_REPLACEMENT_SPEC,
    QWEN4_BANK28_SPEC,
    IntegratedBankSpec,
    IntegratedPeerBank,
    PermanentBankRegistry,
)


def _tiny_bank(spec: IntegratedBankSpec, d_vin: int = 8, in_dim: int = 16, inter: int = 6) -> IntegratedPeerBank:
    torch.manual_seed(0)
    return IntegratedPeerBank(
        spec=spec,
        proj_in=torch.randn(in_dim, d_vin) * 0.1,
        x_mean=torch.zeros(1, d_vin),
        y_mean=torch.zeros(1, in_dim),
        y_std=torch.ones(1, in_dim),
        bridge_out=torch.randn(d_vin, in_dim) * 0.1,
        gate_proj=torch.randn(inter, in_dim) * 0.1,
        up_proj=torch.randn(inter, in_dim) * 0.1,
        down_proj=torch.randn(in_dim, inter) * 0.1,
        gate_alpha=0.05,
        router_bias=-2.5,
    )


class _DummyPeer(nn.Module):
    def __init__(self, repo: str):
        super().__init__()
        self.repo = repo
        self.revision = "orig"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class _DummyLayer(nn.Module):
    def __init__(self, repos: list[str], d: int = 8):
        super().__init__()
        self.peers = nn.ModuleList([_DummyPeer(r) for r in repos])
        self.router = nn.Linear(d, len(repos), bias=False)
        self.moe_norm = nn.LayerNorm(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.moe_norm(x)
        weights = torch.softmax(self.router(h), dim=-1)
        out = torch.zeros_like(h)
        for i, peer in enumerate(self.peers):
            out = out + weights[..., i : i + 1] * peer(h)
        return out


class _DummyModel(nn.Module):
    def __init__(self):
        super().__init__()
        repos_l0 = [
            "MiniMaxAI/MiniMax-M3",
            "Qwen/Qwen3-Coder-480B-A35B-Instruct",
            "deepseek-ai/DeepSeek-V3.2",
            "moonshotai/Kimi-K3",
            "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16",
            "zai-org/GLM-5",
            "deepseek-ai/DeepSeek-V4.1-Flash-1017",
            "mistralai/Mistral-Large-4-1T-A52B",
            "MiniMaxAI/MiniMax-M2.5",
        ]
        self.layers = nn.ModuleList([_DummyLayer(repos_l0, d=8)])
        self.peer_ids = list(repos_l0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers[0](x)


class BankRegistryV2Tests(unittest.TestCase):
    def test_specs_match_real_v9b_peer_indices(self):
        self.assertEqual(DEEPSEEK_1214_REPLACEMENT_SPEC.layer, 0)
        self.assertEqual(DEEPSEEK_1214_REPLACEMENT_SPEC.peer_idx, 6)
        self.assertEqual(DEEPSEEK_1214_REPLACEMENT_SPEC.replaces_repo, "deepseek-ai/DeepSeek-V4.1-Flash-1017")
        self.assertEqual(QWEN4_BANK28_SPEC.layer, 0)
        self.assertEqual(QWEN4_BANK28_SPEC.peer_idx, 9)
        self.assertEqual(QWEN4_BANK28_SPEC.role, "append_bank_28")

    def test_true_module_replacement_append_auto_restore_and_rollback(self):
        ds = _tiny_bank(DEEPSEEK_1214_REPLACEMENT_SPEC)
        qw = _tiny_bank(QWEN4_BANK28_SPEC)
        reg = PermanentBankRegistry({ds.spec.bank_id: ds, qw.spec.bank_id: qw})

        m1 = _DummyModel()
        m2 = _DummyModel()
        m2.load_state_dict(m1.state_dict())
        x = torch.randn(1, 4, 8)
        with torch.no_grad():
            y_parent = m1(x).clone()

        with tempfile.TemporaryDirectory() as tmp:
            mp = reg.save_checkpoint_bundle(tmp, parent_manifest_sha256="bea9fece", promoted=False)
            # Zero manual expert tensors passed on restore!
            restored = PermanentBankRegistry.restore_checkpoint_bundle(mp)
            info1 = reg.apply_to_model(m1)
            info2 = restored.apply_to_model(m2)

            self.assertEqual(info1["forward_hooks_registered"], 0)
            self.assertEqual(len(m1.layers[0].moe_norm._forward_hooks), 0)
            self.assertEqual(len(m1.layers[0].peers), 10)
            self.assertEqual(m1.layers[0].router.out_features, 10)
            self.assertEqual(m1.layers[0].peers[6].repo, "deepseek-ai/DeepSeek-V4.1-Flash-1214")
            self.assertEqual(m1.layers[0].peers[9].repo, "Qwen/Qwen4-35B-A3B")
            self.assertEqual(info2["replaced_count"], 1)
            self.assertEqual(info2["appended_count"], 1)

            with torch.no_grad():
                self.assertTrue(torch.allclose(m1(x), m2(x), atol=1e-6))

            # Rollback returns exact 9 peers (27-bank layout) and exact parent output.
            rb = reg.rollback_model(m1)
            self.assertTrue(rb["rolled_back"])
            self.assertEqual(len(m1.layers[0].peers), 9)
            self.assertEqual(m1.layers[0].router.out_features, 9)
            self.assertEqual(m1.layers[0].peers[6].repo, "deepseek-ai/DeepSeek-V4.1-Flash-1017")
            with torch.no_grad():
                self.assertTrue(torch.allclose(m1(x), y_parent, atol=1e-6))

    def test_tampered_bundle_fails_closed(self):
        ds = _tiny_bank(DEEPSEEK_1214_REPLACEMENT_SPEC)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "ds.safetensors"
            ds.save_bundle_file(p)
            with self.assertRaises(ValueError):
                IntegratedPeerBank.load_bundle_file(p, spec=DEEPSEEK_1214_REPLACEMENT_SPEC, expected_sha256="0" * 64)


if __name__ == "__main__":
    unittest.main()
