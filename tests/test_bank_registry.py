"""Unit tests for hardened PermanentBankRegistry and IntegratedPeerBank."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn

from vincent.neural_fusion.vincent_native.architecture import (
    HeterogeneousPeerMoELayer,
    apply_training_exploration_floor,
)
from vincent.model_ingestion.bank_registry import (
    DEEPSEEK_1214_REPLACEMENT_SPEC,
    PINNED_PARENT_MANIFEST_SHA256,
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
        self.peer_ids = tuple(repos)
        self.num_peers = len(repos)
        self.router = nn.Linear(d, len(repos), bias=False)
        self.moe_norm = nn.LayerNorm(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.moe_norm(x)
        weights = torch.softmax(self.router(h), dim=-1)
        out = torch.zeros_like(h)
        for i, (_repo, peer) in enumerate(zip(self.peer_ids, self.peers)):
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
        self.peer_ids = tuple(repos_l0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers[0](x)


class BankRegistryHardenedTests(unittest.TestCase):
    def test_true_module_replacement_append_auto_restore_and_rollback(self):
        ds = _tiny_bank(DEEPSEEK_1214_REPLACEMENT_SPEC)
        qw = _tiny_bank(QWEN4_BANK28_SPEC)
        reg = PermanentBankRegistry({ds.spec.bank_id: ds, qw.spec.bank_id: qw})

        m1, m2 = _DummyModel(), _DummyModel()
        m2.load_state_dict(m1.state_dict())
        x = torch.randn(1, 4, 8)
        original_layer_peer_ids = m1.layers[0].peer_ids
        with torch.no_grad():
            y_parent = m1(x).clone()

        with tempfile.TemporaryDirectory() as tmp:
            mp = reg.save_checkpoint_bundle(
                tmp,
                parent_manifest_sha256=PINNED_PARENT_MANIFEST_SHA256,
                promoted=False,
            )
            restored = PermanentBankRegistry.restore_checkpoint_bundle(mp)
            info1 = reg.apply_to_model(m1, require_pinned_parent=True)
            info2 = restored.apply_to_model(m2, require_pinned_parent=True)

            self.assertEqual(info1["forward_hooks_registered"], 0)
            self.assertEqual(len(m1.layers[0].moe_norm._forward_hooks), 0)
            self.assertEqual(len(m1.layers[0].peers), 10)
            self.assertEqual(m1.layers[0].num_peers, 10)
            self.assertEqual(m1.layers[0].router.out_features, 10)
            self.assertEqual(m1.layers[0].peers[6].repo, "deepseek-ai/DeepSeek-V4.1-Flash-1214")
            self.assertEqual(m1.layers[0].peers[9].repo, "Qwen/Qwen4-35B-A3B")
            self.assertEqual(m1.layers[0].peer_ids[6], "deepseek-ai/DeepSeek-V4.1-Flash-1214")
            self.assertEqual(m1.layers[0].peer_ids[9], "Qwen/Qwen4-35B-A3B")
            self.assertEqual(len(m1.layers[0].peer_ids), len(m1.layers[0].peers))
            self.assertIsInstance(m1.layers[0].peer_ids, tuple)
            self.assertIsInstance(m1.peer_ids, tuple)
            self.assertEqual(info2["replaced_count"], 1)
            self.assertEqual(info2["appended_count"], 1)
            self.assertEqual(m1.layers[0].training_exploration_peer_idx, 9)
            self.assertEqual(m1.layers[0].training_exploration_eps, 0.05)
            self.assertTrue(info1["training_exploration"]["0"]["training_only"])

            with torch.no_grad():
                self.assertTrue(torch.allclose(m1(x), m2(x), atol=1e-6))

            rb = reg.rollback_model(m1)
            self.assertTrue(rb["rolled_back"])
            self.assertEqual(len(m1.layers[0].peers), 9)
            self.assertEqual(m1.layers[0].num_peers, 9)
            self.assertEqual(m1.layers[0].router.out_features, 9)
            self.assertEqual(m1.layers[0].peers[6].repo, "deepseek-ai/DeepSeek-V4.1-Flash-1017")
            self.assertEqual(m1.layers[0].peer_ids, original_layer_peer_ids)
            self.assertEqual(len(m1.layers[0].peer_ids), len(m1.layers[0].peers))
            self.assertIsInstance(m1.peer_ids, tuple)
            self.assertFalse(hasattr(m1.layers[0], "training_exploration_peer_idx"))
            self.assertFalse(hasattr(m1.layers[0], "training_exploration_eps"))
            with torch.no_grad():
                self.assertTrue(torch.allclose(m1(x), y_parent, atol=1e-6))

    def test_qwen_training_route_floor_is_differentiable_and_normalized(self):
        logits = torch.tensor([[3.0, 1.0, -4.0], [1.0, 2.0, -3.0]], requires_grad=True)
        probs = torch.softmax(logits, dim=-1)
        gates = torch.zeros_like(probs)
        gates.scatter_(-1, probs.argmax(dim=-1, keepdim=True), 1.0)

        explored = apply_training_exploration_floor(gates, probs, target_idx=2, epsilon=0.05)
        self.assertTrue(torch.all(explored[..., 2] >= 0.05))
        self.assertTrue(torch.allclose(explored.sum(dim=-1), torch.ones(2), atol=1e-6))
        explored[..., 2].sum().backward()
        self.assertIsNotNone(logits.grad)
        self.assertGreater(float(logits.grad[..., 2].abs().sum()), 0.0)

        self.assertTrue(torch.equal(apply_training_exploration_floor(gates, probs, 2, 0.0), gates))
        only_target = torch.tensor([[0.0, 0.0, 1.0]])
        target_probs = torch.tensor([[0.2, 0.3, 0.5]])
        self.assertTrue(torch.equal(
            apply_training_exploration_floor(only_target, target_probs, 2, 0.05),
            only_target,
        ))

    def test_native_layer_explores_qwen_only_in_training(self):
        class ScaledPeer(nn.Module):
            def __init__(self, scale: float):
                super().__init__()
                self.scale = scale

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.scale * x

        layer = HeterogeneousPeerMoELayer.__new__(HeterogeneousPeerMoELayer)
        nn.Module.__init__(layer)
        layer.d_model = 3
        layer.attn_norm = nn.Identity()
        layer.attn = nn.Identity()
        layer.moe_norm = nn.Identity()
        layer.peer_ids = ("base-a", "base-b", "qwen4")
        layer.peers = nn.ModuleList([ScaledPeer(0.0), ScaledPeer(0.0), ScaledPeer(1.0)])
        layer.num_peers = 3
        layer.top_k = 1
        layer.router = nn.Linear(3, 3, bias=False)
        with torch.no_grad():
            layer.router.weight[0].fill_(1.0)
            layer.router.weight[1].zero_()
            layer.router.weight[2].fill_(-1.0)
        layer.set_training_exploration(peer_idx=2, epsilon=0.05)
        x = torch.ones(1, 2, 3)

        layer.train()
        train_out, _, train_weights = layer(x)
        self.assertGreater(train_weights["qwen4"], 0.05)
        train_out.sum().backward()
        self.assertGreater(float(layer.router.weight.grad[2].abs().sum()), 0.0)

        layer.eval()
        with torch.no_grad():
            _, _, eval_weights = layer(x)
        self.assertEqual(eval_weights["qwen4"], 0.0)


    def test_transactional_auto_rollback_on_mid_apply_failure(self):
        ds = _tiny_bank(DEEPSEEK_1214_REPLACEMENT_SPEC)
        qw = _tiny_bank(QWEN4_BANK28_SPEC)
        reg = PermanentBankRegistry(
            {ds.spec.bank_id: ds, qw.spec.bank_id: qw},
            parent_manifest_sha256=PINNED_PARENT_MANIFEST_SHA256,
        )
        m = _DummyModel()
        # Corrupt peer[8] so replacement succeeds first, then append fails on wrong index.
        m.layers[0].peers.append(_DummyPeer("extra/peer"))
        m.layers[0].num_peers = 10
        with self.assertRaises(ValueError):
            reg.apply_to_model(m)
        # Replacement MUST have been rolled back automatically!
        self.assertEqual(m.layers[0].peers[6].repo, "deepseek-ai/DeepSeek-V4.1-Flash-1017")
        self.assertEqual(len(m.layers[0].peers), 10)
        self.assertEqual(m.layers[0].num_peers, 10)

    def test_rejects_unpinned_parent_hash_and_tampered_bundle(self):
        ds = _tiny_bank(DEEPSEEK_1214_REPLACEMENT_SPEC)
        reg = PermanentBankRegistry({ds.spec.bank_id: ds})
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                reg.save_checkpoint_bundle(tmp, parent_manifest_sha256="a" * 64, require_pinned_parent=True)
            mp = reg.save_checkpoint_bundle(tmp, parent_manifest_sha256=PINNED_PARENT_MANIFEST_SHA256)
            data = json.loads(mp.read_text(encoding="utf-8"))
            data["banks"][ds.spec.bank_id]["overlay_sha256"] = "0" * 64
            mp.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaises(ValueError):
                PermanentBankRegistry.restore_checkpoint_bundle(mp)

    def test_rejects_path_traversal_and_symlink_manifest(self):
        ds = _tiny_bank(DEEPSEEK_1214_REPLACEMENT_SPEC)
        reg = PermanentBankRegistry({ds.spec.bank_id: ds})
        with tempfile.TemporaryDirectory() as tmp:
            mp = reg.save_checkpoint_bundle(tmp, parent_manifest_sha256=PINNED_PARENT_MANIFEST_SHA256)
            data = json.loads(mp.read_text(encoding="utf-8"))
            data["banks"][ds.spec.bank_id]["overlay_path"] = "../evil.safetensors"
            mp.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaises(ValueError):
                PermanentBankRegistry.restore_checkpoint_bundle(mp)

            sym = Path(tmp) / "sym_manifest.json"
            os.symlink(mp, sym)
            with self.assertRaises(ValueError):
                PermanentBankRegistry.restore_checkpoint_bundle(sym)

    def test_rejects_unpinned_revision_and_noncanonical_mapping(self):
        bad_rev = IntegratedBankSpec(
            bank_id=DEEPSEEK_1214_REPLACEMENT_SPEC.bank_id,
            role=DEEPSEEK_1214_REPLACEMENT_SPEC.role,
            source_model=DEEPSEEK_1214_REPLACEMENT_SPEC.source_model,
            layer=0,
            peer_idx=6,
            replaces_repo=DEEPSEEK_1214_REPLACEMENT_SPEC.replaces_repo,
            pinned_revision="unpinned-branch",
        )
        with self.assertRaises(ValueError):
            _tiny_bank(bad_rev)

        bad_idx = IntegratedBankSpec(
            bank_id=QWEN4_BANK28_SPEC.bank_id,
            role=QWEN4_BANK28_SPEC.role,
            source_model=QWEN4_BANK28_SPEC.source_model,
            layer=0,
            peer_idx=8,  # wrong: peer[8] is MiniMax-M2.5
        )
        with self.assertRaises(ValueError):
            _tiny_bank(bad_idx)


if __name__ == "__main__":
    unittest.main()
