"""Comprehensive regression and integration tests for Vincent Research Intelligence (VRI).

Tests all 7 interconnected scientific discovery subsystems (A-G), Phase 2 antithetic
zero-init & non-degenerate math audit upgrades, the versioned VRI <-> VIF integration
bridge, progressive autonomy & scheduler fail-closed guards, 27-bank / 56-block
VincentNativeLM compatibility, CLI subcommands, and the full public synthetic demo.
"""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import torch

from vincent.factory import ArchitectureCompiler, CurriculumEngine, EvaluationReport
from vincent.vri import (
    ARCH_PRIMITIVE_OPS,
    STRATEGY_ARMS,
    AlgorithmSynthesisEngine,
    AntitheticVRIModule,
    ArchGraphSpec,
    ArchitectureInventionEngine,
    DiscoveredActivation,
    EpistemicStatus,
    ExprNode,
    FixedSearchControl,
    IndependentVerificationEngine,
    InventedNeuralModule,
    MathDiscoveryEngine,
    MetaResearchEngine,
    OperatingMode,
    RandomSearchControl,
    ResearchMemory,
    SchedulerEntryPoint,
    ScientificReasoningEngine,
    SynthesizedOptimizerRule,
    VRIBudget,
    audit_non_degenerate_expression,
    check_dimensional_and_numerical_consistency,
    run_vri_end_to_end_demo,
    verify_antithetic_vri_native_27bank_56block,
)
from vincent.vri.cli import main as vri_cli_main


class TestVRIContractsAndGuards(unittest.TestCase):
    def test_vri_budget_config_and_fail_closed_invariants(self) -> None:
        cfg_path = Path(__file__).resolve().parents[1] / "configs" / "vri_budget.json"
        b = VRIBudget.from_json(cfg_path)
        self.assertFalse(b.allow_gpu)
        self.assertFalse(b.allow_paid_compute)
        self.assertFalse(b.allow_external_llm_api)
        self.assertFalse(b.allow_auto_promotion)
        self.assertFalse(b.allow_indefinite_scheduling)
        self.assertFalse(b.allow_private_checkpoint_access)

        vif_b = b.to_vif_budget()
        self.assertFalse(vif_b.allow_auto_promotion)

        for bad_kw in (
            {"allow_gpu": True},
            {"allow_paid_compute": True},
            {"allow_external_llm_api": True},
            {"allow_auto_promotion": True},
            {"allow_indefinite_scheduling": True},
            {"allow_private_checkpoint_access": True},
            {"max_cpu_threads": 8},
        ):
            with self.assertRaises(ValueError):
                VRIBudget(**bad_kw)

    def test_scheduler_blocks_indefinite_operation_before_validation(self) -> None:
        sched = SchedulerEntryPoint(indefinite_scheduling_approved=False)
        budget = VRIBudget()
        gate = sched.validate_schedule_request(budget=budget, max_cycles=1, indefinite=False)
        self.assertTrue(gate["admitted"])
        self.assertFalse(gate["indefinite_scheduling_enabled"])
        with self.assertRaises(ValueError):
            sched.validate_schedule_request(budget=budget, max_cycles=1, indefinite=True)


class TestScientificReasoningEngine(unittest.TestCase):
    def test_causal_vs_correlational_contradictions_and_competing_hypotheses(self) -> None:
        eng = ScientificReasoningEngine()
        self.assertEqual(
            eng.classify_evidence_tier(
                has_matched_control=False,
                has_counterfactual_intervention=False,
                seeds_replicated=1,
                retention_checked=False,
                effect_size=0.2,
            ),
            EpistemicStatus.CORRELATIONAL.value,
        )
        self.assertEqual(
            eng.classify_evidence_tier(
                has_matched_control=True,
                has_counterfactual_intervention=True,
                seeds_replicated=2,
                retention_checked=True,
                holm_adjusted_p=0.04,
                effect_size=0.25,
            ),
            EpistemicStatus.CAUSAL_SUPPORTED.value,
        )
        self.assertEqual(
            eng.classify_evidence_tier(
                has_matched_control=True,
                has_counterfactual_intervention=True,
                seeds_replicated=2,
                retention_checked=True,
                holm_adjusted_p=0.5,
                effect_size=-0.1,
            ),
            EpistemicStatus.FALSIFIED.value,
        )

        records = [
            {"experiment_id": "e1", "mechanism_family": "gated_recurrent_memory", "target_domain": "causal", "accuracy_gain": 0.25, "qualified_for_review": True},
            {"experiment_id": "e2", "mechanism_family": "gated_recurrent_memory", "target_domain": "causal", "accuracy_gain": -0.05, "qualified_for_review": False},
        ]
        contras = eng.detect_contradictions(records)
        self.assertEqual(len(contras), 1)
        self.assertEqual(contras[0].mechanism_family, "gated_recurrent_memory")

        eval_stub = {
            "panel_digest": "a" * 64,
            "per_domain": {"logic": {"accuracy": 0.75}, "causal": {"accuracy": 0.10}},
            "dimensions": {
                "confidence_calibration": {"ece": 0.42},
                "unseen_problem_structures": {"accuracy": 0.05},
                "catastrophic_forgetting": {"retention_accuracy": 0.70},
            },
            "counterfactual_both_correct": 2,
            "counterfactual_total": 10,
        }
        diag_stub = {
            "domain_accuracy": {"logic": 0.75, "causal": 0.10},
            "failure_breakdowns": [{"failure_mode": "memory_failure", "count": 5, "rate": 0.8}],
        }
        analysis = eng.generate_competing_hypotheses(
            eval_report=eval_stub,
            diagnostic_profile=diag_stub,
            memory_records=records,
            max_hypotheses=4,
        )
        self.assertEqual(analysis.weakest_domain, "causal")
        self.assertGreaterEqual(len(analysis.competing_hypotheses), 3)
        self.assertGreaterEqual(len(analysis.opportunities), 1)
        self.assertGreaterEqual(len(analysis.contradictions), 1)
        for h in analysis.competing_hypotheses:
            self.assertGreater(len(h.competing_explanations), 0)
            self.assertTrue(bool(h.falsification_criterion))


class TestMathDiscoveryEngine(unittest.TestCase):
    def test_gp_and_differentiable_synthesis_and_non_degeneracy_checks(self) -> None:
        eng = MathDiscoveryEngine(seed=123)
        act_gp = eng.synthesize_activation(seed=123, use_differentiable=False)
        act_diff = eng.synthesize_activation(seed=123, use_differentiable=True)
        opt_prog = eng.synthesize_optimizer_rule(seed=123)
        mem_prog = eng.synthesize_memory_rule(seed=123)
        prop_prog = eng.synthesize_propagation_rule(seed=123)

        self.assertEqual(act_gp.search_method, "genetic_programming")
        self.assertEqual(act_diff.search_method, "differentiable_search")
        for prog in (act_gp, act_diff, opt_prog, mem_prog, prop_prog):
            self.assertTrue(bool(prog.formula_str))

        mod = DiscoveredActivation(act_diff)
        x = torch.randn(2, 4, 16, requires_grad=True)
        y = mod(x)
        self.assertEqual(tuple(y.shape), (2, 4, 16))
        y.pow(2).mean().backward()
        self.assertIsNotNone(x.grad)
        self.assertTrue(bool(torch.isfinite(x.grad).all().item()))

        lin = torch.nn.Linear(8, 4)
        opt = SynthesizedOptimizerRule(opt_prog, list(lin.parameters()), lr=1e-2)
        inp = torch.randn(3, 8)
        lin(inp).pow(2).mean().backward()
        info = opt.step()
        self.assertGreater(info["updated_tensors"], 0)

        bad_const = ExprNode(op="const", value=float("nan"), dimension="scalar")
        ok, reasons, _ = check_dimensional_and_numerical_consistency(bad_const, {"x": "tensor"})
        self.assertFalse(ok)
        self.assertGreater(len(reasons), 0)

        # Non-degeneracy audit rejects ignored required inputs and accepts active binary law
        deg = ExprNode(op="tanh", left=ExprNode(op="var", value="h", dimension="tensor"), dimension="tensor")
        ok_d, r_d, _ = audit_non_degenerate_expression(deg, {"h": "tensor", "delta": "tensor"})
        self.assertFalse(ok_d)
        self.assertTrue(any("ignored_input_variables:delta" in r for r in r_d))

        good = ExprNode(
            op="add",
            left=ExprNode(op="var", value="h", dimension="tensor"),
            right=ExprNode(op="tanh", left=ExprNode(op="var", value="delta", dimension="tensor"), dimension="tensor"),
            dimension="tensor",
        )
        ok_g, r_g, m_g = audit_non_degenerate_expression(good, {"h": "tensor", "delta": "tensor"})
        self.assertTrue(ok_g, f"Expected valid expression, got {r_g}")
        self.assertEqual(m_g["missing_variables"], [])


class TestArchitectureInventionAndSynthesis(unittest.TestCase):
    def test_graph_invention_antithetic_sandbox_rejection_and_native_27bank_56block(self) -> None:
        math_eng = MathDiscoveryEngine(seed=261218)
        arch_eng = ArchitectureInventionEngine(seed=261218)
        synth = AlgorithmSynthesisEngine(arch_eng)

        act = math_eng.synthesize_activation(seed=261218, use_differentiable=True)
        mem = math_eng.synthesize_memory_rule(seed=261218)
        prop = math_eng.synthesize_propagation_rule(seed=261218)

        evolved = arch_eng.evolve_architectures(
            d_model=32,
            preferred_ops=("gated_recurrence", "discovered_activation", "discovered_propagation"),
            math_activation=act,
            math_memory_rule=mem,
            math_propagation_rule=prop,
            generations=3,
            population_size=6,
            seed=261218,
        )
        self.assertGreaterEqual(len(evolved), 1)
        top_spec = evolved[0]
        res = arch_eng.estimate_graph_resources(top_spec)
        self.assertGreater(res["parameters"], 0)
        self.assertIsNone(res["arbitrary_parameter_ceiling"])

        valid_bundle = synth.synthesize_and_validate(top_spec)
        self.assertTrue(valid_bundle.validation.passed)
        self.assertIsNotNone(valid_bundle.module)
        self.assertIsNotNone(valid_bundle.matched_control)
        self.assertLessEqual(valid_bundle.validation.max_abs_step0_diff, 1e-5)
        self.assertGreater(valid_bundle.validation.nonzero_grad_tensors, 0)

        # AntitheticVRIModule achieves 0.0 step-0 diff AND immediate nonzero inner gradients
        anti = AntitheticVRIModule(valid_bundle.module, d_model=32, seed=261218)
        chk = anti.verify_step0_and_grad_flow()
        self.assertTrue(chk["exact_step0_preserved"])
        self.assertTrue(chk["inner_grad_flow_active_at_step0"])
        self.assertTrue(chk["frozen_ref_has_zero_grads"])

        anti_nat = verify_antithetic_vri_native_27bank_56block(top_spec, native_scale=0.03, seed=261218)
        self.assertEqual(anti_nat["native_peers"], 27)
        self.assertEqual(anti_nat["native_blocks"], 56)
        self.assertTrue(anti_nat["function_preserved"])
        self.assertEqual(anti_nat["max_abs_logit_diff"], 0.0)
        self.assertGreater(anti_nat["step0_inner_grad_tensors"], 1)
        self.assertTrue(anti_nat["detached_cleanly"])

        unsafe_bundle = synth.synthesize_and_validate(
            top_spec,
            custom_source_override="import subprocess\ndef pwn(): return subprocess.Popen(['ls'])\n",
        )
        self.assertFalse(unsafe_bundle.validation.passed)
        self.assertFalse(unsafe_bundle.validation.static_audit_passed)
        self.assertEqual(unsafe_bundle.validation.max_abs_step0_diff, -1.0)

        nan_bundle = synth.synthesize_and_validate(top_spec, inject_instability=True)
        self.assertFalse(nan_bundle.validation.passed)
        self.assertFalse(nan_bundle.validation.sandbox_tests_passed["finite_outputs_normal_and_extreme"])

        native_rep = arch_eng.verify_native_27bank_56block_compatibility(top_spec, native_scale=0.03, seed=261218)
        self.assertEqual(native_rep["native_peers"], 27)
        self.assertEqual(native_rep["native_blocks"], 56)
        self.assertTrue(native_rep["function_preserved"])
        self.assertLessEqual(native_rep["max_abs_logit_diff"], 1e-6)
        self.assertTrue(native_rep["detached_cleanly"])


class TestResearchMemoryAndMetaResearch(unittest.TestCase):
    def test_memory_dedup_negative_results_and_rollback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mem = ResearchMemory(storage_dir=Path(td))
            snap0 = mem.save_snapshot("before")
            fp = mem.experiment_fingerprint(
                parent_state_digest="a" * 64,
                panel_digest="b" * 64,
                invention_fingerprint="c" * 64,
                training_config_digest="d" * 64,
                seeds=(1, 2),
            )
            mem.record_experiment(
                fingerprint=fp,
                experiment_record={
                    "invention_id": "inv-bad-1",
                    "invention_name": "failed_candidate",
                    "hypothesis_id": "hyp-1",
                    "target_domain": "causal",
                    "mechanism_family": "gated_recurrent_memory",
                    "qualified_for_review": False,
                    "rejection_reasons": ["insufficient_gain"],
                    "accuracy_gain": -0.05,
                    "retention_delta": -0.10,
                    "holm_adjusted_p": 0.9,
                    "wall_seconds": 0.5,
                    "tokens_processed": 100,
                    "peak_rss_bytes": 1024,
                },
            )
            self.assertTrue(mem.has_experiment(fp))
            self.assertEqual(len(mem.negative_results()), 1)

            mem2 = ResearchMemory(storage_dir=Path(td))
            self.assertTrue(mem2.has_experiment(fp))
            self.assertEqual(mem2.digest(), mem.digest())

            restored_sha = mem.rollback_to_snapshot("before")
            self.assertEqual(restored_sha, snap0)
            self.assertFalse(mem.has_experiment(fp))

    def test_meta_research_bandit_bo_qd_and_controls(self) -> None:
        meta = MetaResearchEngine(seed=77)
        self.assertEqual(len(STRATEGY_ARMS), 5)
        fixed = FixedSearchControl().propose(d_model=32, seed=77)
        rand = RandomSearchControl().propose(d_model=32, seed=77)
        self.assertEqual(fixed.strategy_arm, "fixed_search_control")
        self.assertEqual(rand.strategy_arm, "random_search_control")

        vec0, ei0 = meta.bo.propose(seed=77)
        self.assertEqual(len(vec0), 5)
        self.assertGreaterEqual(ei0, 0.0)

        upd = meta.update_from_outcome(proposal=rand, accuracy_gain=0.30, retention_delta=0.05, qualified=True)
        self.assertTrue(upd["elite_archive_updated"])
        self.assertEqual(upd["qd_archive_cells"], 1)

        snap = meta.snapshot_state()
        meta2 = MetaResearchEngine(seed=77)
        meta2.restore_state(snap)
        self.assertEqual(meta2.qd_archive.to_dict()["coverage_cells"], 1)


class TestVRIEndToEndAndCLI(unittest.TestCase):
    def test_cli_subcommands(self) -> None:
        self.assertEqual(vri_cli_main(["inspect"]), 0)
        self.assertEqual(vri_cli_main(["discover-math", "--role", "activation", "--differentiable"]), 0)
        self.assertEqual(vri_cli_main(["invent-arch", "--d-model", "32", "--generations", "2"]), 0)

    def test_end_to_end_synthetic_demonstration_and_continuation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            receipt = run_vri_end_to_end_demo(
                output_dir=Path(td),
                seed=261218,
                include_native_bridge_check=False,
                steps_per_arm=20,
            )
            self.assertFalse(receipt["auto_promoted"])
            self.assertFalse(receipt["external_llm_api_used"])
            self.assertFalse(receipt["frontier_creativity_claimed"])
            self.assertFalse(receipt["novelty_implies_improvement"])
            self.assertTrue(receipt["parent_immutable_verified"])
            self.assertTrue(receipt["synthesized_optimizer_rule_check"]["finite"])

            cont = receipt["interruption_continuation_proof"]
            self.assertEqual(cont["interrupted_after_cycle"], 1)
            self.assertEqual(cont["resumed_from_cycle"], 1)
            self.assertEqual(cont["final_completed_cycles"], 2)
            self.assertTrue(cont["rollback_verified"])

            c1 = receipt["cycle_1_receipt"]
            self.assertGreaterEqual(len(c1["evidence_analysis"]["competing_hypotheses"]), 2)
            self.assertGreaterEqual(len(c1["synthesized_inventions"]), 1)
            self.assertGreaterEqual(len(c1["sandbox_rejected_inventions"]), 2)
            self.assertIn("conventional_unexpanded", c1["control_outcomes"])
            self.assertIn("fixed_search", c1["control_outcomes"])
            self.assertIn("random_search", c1["control_outcomes"])
            self.assertIn("parameter_matched_residual", c1["control_outcomes"])
            self.assertIn("unsuccessful_destabilized_candidate", c1["rejected_candidates"])
            self.assertGreaterEqual(len(c1["meta_strategy_updates"]), 1)
            self.assertTrue(bool(c1["subsequent_hypothesis"]["hypothesis_id"]))


if __name__ == "__main__":
    unittest.main()
