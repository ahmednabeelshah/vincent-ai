"""Stage A & Stage E regression, parity, adaptive-halting, caching, overlay & native compatibility tests."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import torch

from vincent.recursive_adaptive import (
    CompactScreeningLM,
    RecursiveAdaptiveConfig,
    RecursiveVincentAdapter,
    build_benchmark_datasets,
    export_claude_integration_contract,
    load_adapter_overlay,
    oracle_solve,
    ponder_geometric_kl,
    save_adapter_overlay,
    verify_baseline_fallback_and_init_parity,
)


class TestRecursiveAdaptiveContracts(unittest.TestCase):
    def test_config_validation_and_digest_determinism(self) -> None:
        c1 = RecursiveAdaptiveConfig(enabled=True, mode="adaptive_halting", max_steps=4)
        c2 = RecursiveAdaptiveConfig.from_dict(c1.to_dict())
        self.assertEqual(c1.digest(), c2.digest())
        with self.assertRaises(ValueError):
            RecursiveAdaptiveConfig(max_steps=99)
        with self.assertRaises(ValueError):
            RecursiveAdaptiveConfig(min_steps=4, max_steps=2)
        with self.assertRaises(ValueError):
            RecursiveAdaptiveConfig(mode="unknown_mode")

    def test_disabled_exact_passthrough_and_step0_antithetic_parity(self) -> None:
        base = CompactScreeningLM(d_model=32, num_heads=4, num_layers=2, ffn_dim=64, max_seq_len=64, seed=42)
        cfg = RecursiveAdaptiveConfig(
            enabled=True, mode="adaptive_halting", max_steps=4,
            bottleneck_rank=12, use_input_injection=True, use_antithetic_zero_init=True,
        )
        rep = verify_baseline_fallback_and_init_parity(base, cfg)
        self.assertTrue(rep["disabled_bitwise_exact"])
        self.assertEqual(rep["disabled_max_abs_logit_diff"], 0.0)
        self.assertTrue(rep["enabled_step0_preserved"])
        self.assertEqual(rep["enabled_step0_max_abs_logit_diff"], 0.0)
        self.assertTrue(rep["inner_grad_flow_active_at_step0"])
        self.assertGreater(rep["adapter_nonzero_grad_tensors_at_step0"], 2)

        contract = export_claude_integration_contract(base, cfg)
        self.assertTrue(contract.baseline_fallback_bitwise_exact)
        self.assertTrue(contract.preserves_native_banks)
        self.assertTrue(contract.preserves_original_checkpoints)
        self.assertFalse(contract.adds_autonomous_scheduler)

    def test_adaptive_halting_bounds_and_verifier_veto(self) -> None:
        base = CompactScreeningLM(d_model=32, num_heads=4, num_layers=2, ffn_dim=64, max_seq_len=64, seed=7)
        cfg = RecursiveAdaptiveConfig(
            enabled=True, mode="adaptive_halting", max_steps=4, min_steps=1,
            halt_policy="learned_act", halt_prob_threshold=0.5,
        )
        ad = RecursiveVincentAdapter(base, cfg).eval()
        with torch.no_grad():
            ad.controller.halting_head.net[-1].bias.fill_(4.0)

        x = torch.tensor([[1, 2, 3, 4], [1, 5, 6, 7]], dtype=torch.long)
        out_fast = ad(x)
        self.assertEqual(out_fast["recursive_telemetry"]["steps_executed"], 1)
        self.assertEqual(out_fast["recursive_telemetry"]["mean_effective_steps"], 1.0)

        out_veto = ad(x, verifier_fn=lambda lg: torch.tensor([False, True]))
        self.assertEqual(out_veto["recursive_telemetry"]["steps_executed"], 4)
        self.assertEqual(out_veto["recursive_telemetry"]["min_sample_steps"], 1.0)
        self.assertEqual(out_veto["recursive_telemetry"]["max_sample_steps"], 4.0)

    def test_exact_prefix_cache_and_invalidation(self) -> None:
        base = CompactScreeningLM(d_model=32, num_heads=4, num_layers=2, ffn_dim=64, max_seq_len=64, seed=9)
        cfg = RecursiveAdaptiveConfig(enabled=True, mode="trm_latent", max_steps=3, cache_frozen_prefix=True)
        ad = RecursiveVincentAdapter(base, cfg).eval()
        x = torch.tensor([[1, 4, 8, 12, 16]], dtype=torch.long)
        o1 = ad(x)
        self.assertFalse(o1["recursive_telemetry"]["prefix_cache_hit"])
        o2 = ad(x)
        self.assertTrue(o2["recursive_telemetry"]["prefix_cache_hit"])
        self.assertTrue(torch.equal(o1["logits"], o2["logits"]))
        ad.notify_weights_updated()
        o3 = ad(x)
        self.assertFalse(o3["recursive_telemetry"]["prefix_cache_hit"])

    def test_overlay_checkpoint_preserves_immutable_parent(self) -> None:
        base = CompactScreeningLM(d_model=32, num_heads=4, num_layers=2, ffn_dim=64, max_seq_len=64, seed=13)
        cfg = RecursiveAdaptiveConfig(enabled=True, mode="adaptive_halting", max_steps=3, bottleneck_rank=12)
        ad = RecursiveVincentAdapter(base, cfg)
        x = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long)
        y = torch.tensor([[-100, -100, 3, 4, 5, 6]], dtype=torch.long)
        ad.train()
        opt = torch.optim.AdamW([p for n, p in ad.named_parameters() if not n.startswith("base_model.") and p.requires_grad], lr=1e-2)
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            ad(x, labels=y)["loss"].backward()
            opt.step()
            ad.notify_weights_updated()
        ad.eval()
        expected = ad(x)["logits"].detach()

        with tempfile.TemporaryDirectory() as td:
            ov_path = str(Path(td) / "overlay.pt")
            sha = save_adapter_overlay(ad, ov_path)
            self.assertEqual(len(sha), 64)
            reloaded = load_adapter_overlay(base, ov_path).eval()
            got = reloaded(x)["logits"].detach()
            self.assertTrue(torch.equal(expected, got))

    def test_dataset_disjointness_and_oracle_integrity(self) -> None:
        ds = build_benchmark_datasets(seed=261219, n_train=60, n_dev=15, n_test=25, n_ood=12, n_retention_train=20, n_retention_test=10)
        all_sids = []
        for split, items in ds.items():
            self.assertGreater(len(items), 0)
            for it in items:
                self.assertEqual(oracle_solve(it.prompt), it.answer)
                all_sids.append(it.semantic_id)
        self.assertEqual(len(all_sids), len(set(all_sids)), "Cross-split semantic leakage detected")

    def test_ponder_kl_finite_and_nonnegative(self) -> None:
        hps = [torch.full((4,), 0.3), torch.full((4,), 0.4), torch.full((4,), 0.5)]
        exp_s, kl = ponder_geometric_kl(hps, prior_p=0.35)
        self.assertTrue(bool(torch.isfinite(exp_s)) and bool(torch.isfinite(kl)))
        self.assertGreaterEqual(float(exp_s), 1.0)
        self.assertGreaterEqual(float(kl), -1e-6)

    def test_stage_e_native_27bank_56block_compatibility_if_present(self) -> None:
        """Stage E: verify compatibility with real 27-bank / 56-block VincentNativeLM when repo engine is present."""
        try:
            from experiments.v9b_engine.workload import fixture
        except ImportError:
            self.skipTest("Full native workload fixture not installed in standalone sandbox")
        native_model, info = fixture(0.03, seed=261219)
        self.assertEqual(info["peers"], 27)
        self.assertEqual(info["blocks"], 56)
        cfg = RecursiveAdaptiveConfig(
            enabled=True, mode="adaptive_halting", max_steps=3, min_steps=1,
            bottleneck_rank=24, use_input_injection=True, use_antithetic_zero_init=True,
        )
        rep = verify_baseline_fallback_and_init_parity(native_model, cfg)
        self.assertTrue(rep["disabled_bitwise_exact"])
        self.assertTrue(rep["enabled_step0_preserved"])
        self.assertTrue(rep["inner_grad_flow_active_at_step0"])
        self.assertLess(rep["parameter_overhead"]["overhead_pct_of_617m"], 0.01)


if __name__ == "__main__":
    unittest.main()
