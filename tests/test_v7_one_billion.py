"""Comprehensive unit & integration tests for Vincent AI V7 (1B Jointly Trainable Native Intelligence)."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from vincent.neural_fusion.expanded_fusion import PeerBlockBank
from vincent.neural_fusion.v7_one_billion import (
    DEFAULT_V7_EXPANSION_CONFIG,
    TARGET_MIN_PARAMETERS,
    VincentV7OneBillionLM,
    load_v7_checkpoint_mmap,
    save_v7_checkpoint_streaming,
)
from vincent.neural_fusion.vincent_native.architecture import (
    CHECKPOINT_SCHEMA,
    HeterogeneousPeerBranch,
    VincentNativeLM,
)
from vincent.neural_fusion.vincent_native.tokenizer import VincentNeutralTokenizer
from vincent.optimization_engine.databricks_storage import EXPECTED_TOTAL_COEFFICIENTS
from vincent.optimization_engine.v7_backup_recovery import (
    FAILURE_RECOVERY_MATRIX,
    build_v7_databricks_1b_spec,
    test_corruption_detection_and_rollback,
)
from vincent.optimization_engine.v7_kernels import verify_v7_kernel_parity
from vincent.optimization_engine.v7_streaming_trainer import StreamingAdafactor1BTrainer


def _make_mini_parent_model() -> tuple[VincentNativeLM, VincentNeutralTokenizer]:
    """Build a small INT8-quantized VincentNativeLM with expanded PeerBlockBank for fast tests."""
    torch.manual_seed(1234)
    tok = VincentNeutralTokenizer([])
    cfg = {
        "schema": CHECKPOINT_SCHEMA,
        "architecture": "VincentNativeLM",
        "source_backbone": None,
        "external_model_routing": False,
        "vocab_size": tok.vocab_size,
        "d_model": 32,
        "num_heads": 4,
        "kv_latent_dim": 16,
        "num_layers": 2,
        "max_seq_len": 64,
        "use_int8_peer_weights": True,
        "top_k": None,
        "peer_count": 2,
        "layer_peer_specs": [
            [{"repo": "peer/a", "slot_id": "peer/a", "revision": "r1", "kind": "swiglu_expert", "in_dim": 48, "mid_dim": 64, "out_dim": 48}],
            [{"repo": "peer/b", "slot_id": "peer/b", "revision": "r1", "kind": "matrix_proj", "in_dim": 48, "mid_dim": 48, "out_dim": 48}],
        ],
        "peer_ids": ["peer/a", "peer/b"],
    }
    model = VincentNativeLM(cfg)
    for _, peer in model.iter_peers():
        if peer.kind == "swiglu_expert":
            peer.load_peer_tensors(
                {
                    "gate_proj.weight": torch.randn(64, 48) * 0.1,
                    "up_proj.weight": torch.randn(64, 48) * 0.1,
                    "down_proj.weight": torch.randn(48, 64) * 0.1,
                },
                seed=7,
            )
        else:
            peer.load_peer_tensors({"weight": torch.randn(48, 48) * 0.1}, seed=11)

    extra_spec = {"repo": "peer/a", "slot_id": "peer/a", "revision": "r1", "kind": "swiglu_expert", "block_id": "b0", "in_dim": 48, "mid_dim": 64, "out_dim": 48}
    extra_blk = HeterogeneousPeerBranch(extra_spec, 32, use_int8=True)
    extra_blk.load_peer_tensors(
        {
            "gate_proj.weight": torch.randn(64, 48) * 0.1,
            "up_proj.weight": torch.randn(64, 48) * 0.1,
            "down_proj.weight": torch.randn(48, 64) * 0.1,
        },
        seed=13,
    )
    model.layers[0].peers[0] = PeerBlockBank(model.layers[0].peers[0], [extra_blk])
    model.config["peer_expansion"] = {"peer/a": [extra_spec]}
    return model, tok


class TestVincentV7OneBillion(unittest.TestCase):
    def test_default_v7_expansion_exceeds_one_billion_parameters(self) -> None:
        cfg = DEFAULT_V7_EXPANSION_CONFIG
        d_model = 128
        d_exp = cfg["d_exp"]
        d_ff = cfg["d_ff"]
        n_exp = cfg["num_experts"]
        kv = cfg["kv_latent_dim"]
        head_dim = d_exp // cfg["num_heads"]

        per_block = (
            d_model
            + d_model * d_exp
            + d_exp
            + (d_exp * d_exp + d_exp * kv + kv + kv * d_exp + kv * d_exp + d_exp * d_exp + head_dim + head_dim)
            + d_exp
            + d_exp * n_exp
            + n_exp * (3 * d_exp * d_ff)
            + d_exp
            + d_exp * d_model
            + 1
        )
        v7_added = cfg["num_v7_blocks"] * per_block
        total_1b = EXPECTED_TOTAL_COEFFICIENTS + v7_added
        self.assertGreaterEqual(v7_added, 382_573_557)
        self.assertGreaterEqual(total_1b, TARGET_MIN_PARAMETERS)
        self.assertEqual(total_1b, 1_011_750_927)

    def test_c_simd_kernel_numerical_parity(self) -> None:
        res = verify_v7_kernel_parity()
        self.assertTrue(res["parity_ok"], msg=f"Kernel parity failed: {res}")
        self.assertLessEqual(res["max_abs_err_2d"], 1e-5)
        self.assertLessEqual(res["max_abs_err_1d"], 1e-5)

    def test_exact_dequantization_and_function_preserving_expansion_parity(self) -> None:
        parent, _tok = _make_mini_parent_model()
        parent.eval()
        probe = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=torch.long)
        with torch.inference_mode():
            ref_logits = parent(probe)["logits"].detach().clone()

        mini_v7_cfg = {
            "num_v7_blocks": 2,
            "d_exp": 64,
            "d_ff": 96,
            "num_experts": 2,
            "num_heads": 4,
            "kv_latent_dim": 16,
            "seed": 42,
            "active_gate_init": 1e-3,
        }
        v7 = VincentV7OneBillionLM(parent, v7_config=mini_v7_cfg, convert_parent_buffers=True)
        v7.eval()
        with torch.inference_mode():
            v7_logits = v7(probe)["logits"].detach().clone()

        max_err = float((ref_logits - v7_logits).abs().max().item())
        self.assertLessEqual(max_err, 1e-6)

        audit = v7.audit_parameters()
        self.assertEqual(audit["frozen_persistent_buffer_count"], 0)
        self.assertTrue(audit["all_semantic_trainable"])
        self.assertGreater(v7.conversion_report["converted_int8_tensors"], 0)

    def test_full_network_100_percent_gradient_and_parameter_updates(self) -> None:
        parent, _tok = _make_mini_parent_model()
        mini_v7_cfg = {
            "num_v7_blocks": 2,
            "d_exp": 64,
            "d_ff": 96,
            "num_experts": 2,
            "num_heads": 4,
            "kv_latent_dim": 16,
            "seed": 42,
            "active_gate_init": 1e-3,
        }
        v7 = VincentV7OneBillionLM(
            parent, v7_config=mini_v7_cfg, convert_parent_buffers=True, activation_checkpointing=True
        )
        v7.activate_residual_gates(1e-3)

        trainer = StreamingAdafactor1BTrainer(v7, lr=1e-3, use_c_kernels=True, seed=99)
        panels = {
            "train": [[1, 2, 3, 4, 5, 6, 7, 8, 9, 10], [2, 3, 4, 5, 6, 7, 8, 9, 10, 11]],
            "retention": [[3, 4, 5, 6, 7, 8, 9, 10]],
        }
        rec = trainer.train_cycle(panels, max_steps=2, batch_size=2, max_seq_len=16)
        self.assertEqual(rec["completed_steps_this_cycle"], 2)
        last = rec["step_receipts"][-1]
        self.assertEqual(last["status"], "OK")
        self.assertEqual(last["gradient_coverage_ratio"], 1.0)
        self.assertEqual(last["param_update_coverage_ratio"], 1.0)
        self.assertGreater(last["param_l2_delta"], 0.0)
        for p in v7.parameters():
            self.assertIsNone(p.grad)

    def test_streaming_checkpoint_save_mmap_restore_and_corruption_rollback(self) -> None:
        parent, tok = _make_mini_parent_model()
        mini_v7_cfg = {
            "num_v7_blocks": 1,
            "d_exp": 64,
            "d_ff": 96,
            "num_experts": 2,
            "num_heads": 4,
            "kv_latent_dim": 16,
            "seed": 7,
            "active_gate_init": 1e-3,
        }
        v7 = VincentV7OneBillionLM(parent, v7_config=mini_v7_cfg, convert_parent_buffers=True)
        v7.activate_residual_gates(1e-3)
        trainer = StreamingAdafactor1BTrainer(v7, lr=1e-3, use_c_kernels=True)
        trainer.run_single_full_network_step([[1, 2, 3, 4, 5, 6, 7, 8]], max_seq_len=16)

        probe = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long)
        v7.eval()
        with torch.inference_mode():
            logits_before = v7(probe)["logits"].detach().clone()

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ckpt_dir = root / "v7_ckpt"
            opt_dir = root / "v7_opt"
            save_v7_checkpoint_streaming(v7, tok, ckpt_dir, storage_dtype="fp32", max_shard_bytes=64 * 1024)
            trainer.save_optimizer_state(opt_dir)

            dr = test_corruption_detection_and_rollback(ckpt_dir)
            self.assertTrue(dr["disaster_recovery_self_test_passed"])

            restored, _tok2, _man = load_v7_checkpoint_mmap(ckpt_dir)
            restored.eval()
            with torch.inference_mode():
                logits_after = restored(probe)["logits"].detach().clone()
            self.assertTrue(torch.equal(logits_before, logits_after))

            trainer2 = StreamingAdafactor1BTrainer(restored, lr=1e-3, use_c_kernels=True)
            res_ok = trainer2.load_optimizer_state(opt_dir)
            self.assertTrue(res_ok["restored"])
            self.assertEqual(trainer2.global_step, 1)

            (opt_dir / "optimizer_state.safetensors").write_bytes(b"corrupted")
            res_rec = trainer2.load_optimizer_state(opt_dir)
            self.assertFalse(res_rec["restored"])
            self.assertTrue(res_rec["recovered_clean_init"])

    def test_failure_recovery_matrix_and_databricks_spec(self) -> None:
        self.assertEqual(len(FAILURE_RECOVERY_MATRIX), 13)
        spec = build_v7_databricks_1b_spec()
        self.assertTrue(spec["compute"]["cpu_only"])
        self.assertFalse(spec["compute"]["gpu_allowed"])
        self.assertFalse(spec["compute"]["paid_fallback"])
        self.assertEqual(spec["compute"]["cost_inr"], 0)
        self.assertEqual(spec["architecture"]["target_min_parameters"], TARGET_MIN_PARAMETERS)


if __name__ == "__main__":
    unittest.main()
