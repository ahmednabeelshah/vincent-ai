"""Contract and mathematical-invariant tests for the native learning bottleneck investigation."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

import torch

from experiments.native_learning_bottleneck.experiment import (
    _wrap_adaptive_bank,
    _wrap_body_dist_l0_l1,
    _wrap_body_single_l1,
    _wrap_cooperation_ref,
    _wrap_head_only,
    _wrap_mlp_bridge_r3,
    _wrap_split_body_head,
)
from experiments.native_learning_bottleneck.fixture import (
    DOMAINS,
    RETENTION_DOMAIN,
    assert_parent_untouched,
    clone_frozen_parent,
    count_trainable,
    create_native_model,
    evaluate_all_domains_scratch,
    group_keys,
    make_group_disjoint_splits,
    make_panel,
    paired_t_ci95,
    snapshot_state,
    split_retention_anchors,
    trainable_params,
)
from experiments.native_learning_bottleneck.modules import (
    AdaptivePeerBlockBank,
    combine_gradients,
    compute_retention_nullspace_projector,
    compute_retention_sensitivity_mask,
    fold_model_and_verify,
)


class NativeLearningBottleneckContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        cls.parent = create_native_model(17)
        cls.parent.requires_grad_(False)
        cls.parent.eval()
        cls.parent_state = snapshot_state(cls.parent)
        cls.tr, cls.dv, cls.te = make_group_disjoint_splits()
        cls.rx, cls.ry, _ = make_panel(cls.tr, RETENTION_DOMAIN)
        cls.proj, cls.proj_info = compute_retention_nullspace_projector(cls.parent, cls.rx)
        cls.specs = [clone_frozen_parent(cls.parent) for _ in DOMAINS]

    def test_vercel_deployment_disabled(self) -> None:
        cfg = json.loads(Path("vercel.json").read_text())
        self.assertIs(cfg["git"]["deploymentEnabled"], False)

    def test_group_disjoint_splits_and_anchors(self) -> None:
        gt = set(group_keys(self.tr).tolist())
        gd = set(group_keys(self.dv).tolist())
        ge = set(group_keys(self.te).tolist())
        self.assertFalse(gt & gd)
        self.assertFalse(gt & ge)
        self.assertFalse(gd & ge)
        self.assertEqual(len(gt) + len(gd) + len(ge), 136)

        ce_c, kl_c = split_retention_anchors(self.tr)
        self.assertFalse(set(group_keys(ce_c).tolist()) & set(group_keys(kl_c).tolist()))
        self.assertEqual(ce_c.numel() + kl_c.numel(), self.tr.numel())

    def test_exact_parameter_budgets_and_init_parity(self) -> None:
        x, _, _ = make_panel(self.te[:8], 0)
        with torch.no_grad():
            base_logits = self.parent(x)["logits"]

        for builder in (
            lambda: _wrap_body_single_l1(self.parent, 11, 1),
            lambda: _wrap_body_dist_l0_l1(self.parent, 2),
            lambda: _wrap_head_only(self.parent, 6, 3),
            lambda: _wrap_split_body_head(self.parent, 4),
            lambda: _wrap_split_body_head(self.parent, 4, ret_proj=self.proj),
            lambda: _wrap_mlp_bridge_r3(self.parent, 5),
        ):
            m, allowed, rmask = builder()
            self.assertEqual(count_trainable(m), 528)
            self.assertEqual(len(rmask), len(trainable_params(m)))
            with torch.no_grad():
                self.assertTrue(torch.equal(base_logits, m(x)["logits"]))
            _, fold_info = fold_model_and_verify(m, self.parent_state, x, allowed_changed_keys=allowed)
            self.assertTrue(fold_info["untouched_parent_tensors_byte_exact"])
            self.assertFalse(fold_info["leftover_adapter_modules"])
            self.assertEqual(fold_info["max_abs_logit_error"], 0.0)

        # Verify Study A readout_mask aligns strictly with final_norm + lm_head parameters.
        m_split, _, rmask_split = _wrap_split_body_head(self.parent, 4, ret_proj=self.proj)
        names = [n for n, p in m_split.named_parameters() if p.requires_grad]
        expected_mask = [n.startswith(("final_norm", "lm_head")) for n in names]
        self.assertEqual(rmask_split, expected_mask)

        # Study C exact 192-param match
        m_nat, allowed_nat, _ = _wrap_body_single_l1(self.parent, 4, 6)
        self.assertEqual(count_trainable(m_nat), 192)
        fold_model_and_verify(m_nat, self.parent_state, x, allowed_changed_keys=allowed_nat)
        for mode in AdaptivePeerBlockBank.VALID_MODES:
            m_adapt, _ = _wrap_adaptive_bank(self.parent, self.specs, mode)
            self.assertEqual(count_trainable(m_adapt), 192)
            out = m_adapt(x)["logits"]
            self.assertTrue(torch.isfinite(out).all())

        # Verify cooperation reference runs and reports its unmatched parameter count
        m_coop, _ = _wrap_cooperation_ref(self.parent, 7)
        self.assertGreater(count_trainable(m_coop), 192)
        self.assertTrue(torch.isfinite(m_coop(x)["logits"]).all())

    def test_nullspace_projector_eliminates_retention_subspace(self) -> None:
        self.assertGreaterEqual(self.proj_info["removed_rank"], 1.0)
        self.assertLessEqual(self.proj_info["removed_rank"], self.parent.d_model * 0.5)
        # Symmetry and idempotency: P^T = P and P^2 = P
        self.assertLess((self.proj - self.proj.T).abs().max().item(), 1e-5)
        self.assertLess((self.proj @ self.proj - self.proj).abs().max().item(), 1e-5)

        m, allowed, _ = _wrap_split_body_head(self.parent, 9, ret_proj=self.proj)
        with torch.no_grad():
            m.lm_head.B.fill_(0.05)
            h = self.parent(self.rx)["hidden"][:, -1, :].float()
            _, _, vh = torch.linalg.svd(h, full_matrices=False)
            k = int(self.proj_info["removed_rank"])
            vk = vh[:k, :]
            delta_on_vk = (m.lm_head.B @ m.lm_head.A @ m.lm_head.input_projector) @ vk.T
            self.assertLess(delta_on_vk.abs().max().item(), 1e-5)
        x, _, _ = make_panel(self.te[:8], 0)
        fold_model_and_verify(m, self.parent_state, x, allowed_changed_keys=allowed)

    def test_sparse_top1_executes_single_active_block_at_eval(self) -> None:
        m, _ = _wrap_adaptive_bank(self.parent, self.specs, "contextual_sparse_top1")
        x, _, _ = make_panel(self.te[:12], 1)
        m.eval()
        with torch.no_grad():
            _ = m(x)
        banks = [mod for mod in m.modules() if isinstance(mod, AdaptivePeerBlockBank)]
        self.assertEqual(len(banks), 2)
        for bank in banks:
            self.assertEqual(bank.last_active_blocks, 1.0)
            # Check hard one-hot gates
            g = bank.last_gates
            self.assertIsNotNone(g)
            self.assertTrue(torch.equal(g.sum(dim=-1), torch.ones(g.shape[:-1])))

        # Training pass yields finite gradients into weight_controller
        m.train()
        loss = m(x)["logits"].pow(2).mean()
        loss.backward()
        for bank in banks:
            self.assertIsNotNone(bank.weight_controller.grad)
            self.assertTrue(torch.isfinite(bank.weight_controller.grad).all())

    def test_dual_cone_and_sensitivity_mask_invariants(self) -> None:
        # Conflicting task & retention gradients with 10x retention norm imbalance
        tg = [torch.tensor([1.0, 0.0, 0.0])]
        rg = [torch.tensor([-8.0, 6.0, 0.0])]
        params = [torch.nn.Parameter(torch.zeros(3))]

        # SGCA asymmetric PCGrad keeps full stiff retention gradient, opposing task direction!
        g_sgca, s_sgca = combine_gradients("sgca_asym_pcgrad", tg, rg, params=params)
        self.assertLess(s_sgca["signal_retained_ratio"], 0.0)
        self.assertLess(float(torch.dot(g_sgca[0], tg[0]).item()), 0.0)

        # Norm-matched dual cone stays non-negative with BOTH task and retention gradients!
        g_dc, s_dc = combine_gradients("norm_matched_dual_cone", tg, rg, params=params)
        self.assertGreaterEqual(float(torch.dot(g_dc[0], tg[0]).item()), -1e-5)
        self.assertGreaterEqual(float(torch.dot(g_dc[0], rg[0]).item()), -1e-5)
        self.assertGreater(s_dc["signal_retained_ratio"], 0.0)

        # Sensitivity mask reduces updates on high-Fisher retention coordinates
        m, _, _ = _wrap_body_dist_l0_l1(self.parent, 11)
        mask = compute_retention_sensitivity_mask(m, trainable_params(m), self.rx[:32], self.ry[:32], strength=4.0)
        self.assertEqual(mask.numel(), 528)
        self.assertTrue((mask > 0.0).all() and (mask <= 1.0).all())
        self.assertLess(mask.min().item(), mask.max().item())

    def test_scratch_eval_and_parent_immutability(self) -> None:
        ev = evaluate_all_domains_scratch(self.parent, self.te[:16])
        self.assertIn("macro_reasoning", ev)
        self.assertIn("retention_reasoning", ev)
        ci = paired_t_ci95([0.04, 0.05, 0.03, 0.06, 0.02])
        self.assertGreater(ci["lower"], 0.0)
        self.assertEqual(ci["positive_seeds"], 5)
        assert_parent_untouched(self.parent_state, self.parent.state_dict())


if __name__ == "__main__":
    unittest.main()
