import unittest
import torch

from vincent.factory import ArchitectureCompiler, ProgressiveExpansionEngine, ResourceBudget, model_state_digest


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


if __name__ == "__main__":
    unittest.main()
