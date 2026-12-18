import unittest
import torch

from vincent.factory import ArchitectureCompiler, ComponentSpec, ProgressiveExpansionEngine, ZeroInitResidualBlock, model_state_digest


class TestAntitheticResidualExpansion(unittest.TestCase):
    def test_antithetic_residual_expansion_preserves_logits_and_keeps_parent_immutable(self) -> None:
        compiler = ArchitectureCompiler()
        spec = compiler.registry.get_template("vincent-factory-synthetic-tiny")
        parent, _ = compiler.compile(spec, seed=261218)
        parent_sha_before = model_state_digest(parent)

        expander = ProgressiveExpansionEngine(compiler=compiler)
        child, opt, receipt = expander.expand_model(
            parent,
            expansion_kind="antithetic_residual",
            spec={"rank": 8, "init_std": 0.08, "seed": 261218, "name": "anti_exp_0"},
            lr=3e-3,
        )
        self.assertTrue(receipt.function_preserved)
        self.assertEqual(receipt.max_abs_logit_diff, 0.0)
        self.assertTrue(receipt.parent_immutable_verified)
        self.assertEqual(model_state_digest(parent), parent_sha_before)
        self.assertGreater(receipt.added_parameters, 0)

        # Verify step-0 inner gradient flow on the attached AntitheticResidualBranch
        ext = child.extensions["anti_exp_0"]
        chk = ext.verify_step0_and_gradients()
        self.assertTrue(chk["exact_step0_preserved"])
        self.assertTrue(chk["down_grad_nonzero"])
        self.assertTrue(chk["up_grad_nonzero"])
        self.assertTrue(chk["ref_frozen"])

        # Verify rollback restores exact immutable parent digest
        rb = expander.rollback_to_parent(parent, receipt)
        self.assertTrue(rb["rolled_back"])
        self.assertEqual(rb["restored_parent_digest"], parent_sha_before)

    def test_trainable_parameter_matched_zero_init_control_has_inner_gradient_dead_zone(self) -> None:
        from vincent.factory import AntitheticResidualBranch

        baseline = ZeroInitResidualBlock(48, rank=8)
        candidate = AntitheticResidualBranch(48, rank=8)
        self.assertEqual(
            sum(p.numel() for p in baseline.parameters() if p.requires_grad),
            sum(p.numel() for p in candidate.parameters() if p.requires_grad),
        )
        x = torch.randn(2, 6, 48, generator=torch.Generator().manual_seed(261218))
        result = baseline(x)
        if isinstance(result, tuple):
            result = result[0]
        self.assertTrue(torch.equal(result, x))
        result.square().mean().backward()
        self.assertEqual(float(baseline.down.weight.grad.abs().sum()), 0.0)
        self.assertTrue(candidate.verify_step0_and_gradients()["down_grad_nonzero"])

    def test_native_fixture_expansion_copies_inherited_hooks_and_preserves_parent(self) -> None:
        compiler = ArchitectureCompiler()
        native_spec = compiler.registry.get_template("vincent-native-617m-canonical")
        parent, _ = compiler.compile(native_spec, seed=261218, native_scale=0.03)
        self.assertEqual(len(parent.peer_ids), 27)
        compiler.attach_to_native(parent, ComponentSpec(
            name="factory_prior", kind="antithetic_residual", kwargs={"rank": 8}
        ))
        parent_digest = model_state_digest(parent)
        expander = ProgressiveExpansionEngine(compiler=compiler)
        child, opt, receipt = expander.expand_model(
            parent, expansion_kind="antithetic_residual",
            spec={"rank": 8, "name": "factory_new", "seed": 261219},
        )
        self.assertEqual(receipt.max_abs_logit_diff, 0.0)
        self.assertTrue(receipt.parent_immutable_verified)
        self.assertIsNot(child.factory_prior, parent.factory_prior)
        # Exercise the inherited and new hooks through the actual native head.
        h = torch.randn(2, 6, child.d_model, generator=torch.Generator().manual_seed(12))
        child.lm_head(h).square().mean().backward()
        for extension in (child.factory_prior, child.factory_new):
            self.assertGreater(float(extension.down.weight.grad.abs().sum()), 0.0)
            self.assertGreater(float(extension.up.weight.grad.abs().sum()), 0.0)
            self.assertIsNone(extension.ref_down.weight.grad)
            self.assertIsNone(extension.ref_up.weight.grad)
        self.assertIsNone(parent.factory_prior.down.weight.grad)
        self.assertIsNone(parent.factory_prior.up.weight.grad)
        opt.step()
        self.assertEqual(model_state_digest(parent), parent_digest)
        self.assertEqual(expander.rollback_to_parent(parent, receipt)["restored_parent_digest"], parent_digest)


if __name__ == "__main__":
    unittest.main()
