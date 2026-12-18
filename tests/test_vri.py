"""Comprehensive regression and integration tests for Vincent Research Intelligence (VRI)."""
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
            {"allow_gpu": True}, {"allow_paid_compute": True}, {"allow_external_llm_api": True},
            {"allow_auto_promotion": True}, {"allow_indefinite_scheduling": True},
            {"allow_private_checkpoint_access": True}, {"max_cpu_threads": 8},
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
            eng.classify_evidence_tier(has_matched_control=False, has_counterfactual_intervention=False, seeds_replicated=1, retention_checked=False, effect_size=0.2),
            EpistemicStatus.CORRELATIONAL.value,
        )
        self.assertEqual(
            eng.classify_evidence_tier(has_matched_control=True, has_counterfactual_intervention=True, seeds_replicated=2, retention_checked=True, holm_adjusted_p=0.04, effect_size=0.25),
            EpistemicStatus.CAUSAL_SUPPORTED.value,
        )
        self.assertEqual(
            eng.classify_evidence_tier(has_matched_control=True, has_counterfactual_intervention=True, seeds_replicated=2, retention_checked=True, holm_adjusted_p=0.5, effect_size=-0.1),
            EpistemicStatus.FALSIFIED.value,
        )

        records = [
            {"experiment_id": "e1", "mechanism_family": "gated_recurrent_memory", "target_domain": "causal", "accuracy_gain": 0.25, "qualified_for_review": True},
            {"experiment_id": "e2", "mechanism_family": "gated_recurrent_memory", "target_domain": "causal", "accuracy_gain": -0.05, "qualified_for_review": False},
        ]
        contras = eng.detect_contradictions(records)
        self.assertEqual(len(contras), 1)
        eval_stub = {
            "panel_digest": "a" * 64,
            "per_domain": {"logic": {"accuracy": 0.75}, "causal": {"accuracy": 0.10}},
            "dimensions": {
                "confidence_calibration": {"ece": 0.42},
                "unseen_problem_structures": {"accuracy": 0.05},
                "catastrophic_forgetting": {"retention_accuracy": 0.70},
            },
            "counterfactual_both_correct": 2, "counterfactual_total": 10,
        }
        diag_stub = {"domain_accuracy": {"logic": 0.75, "causal": 0.10}, "failure_breakdowns": [{"failure_mode": "memory_failure", "count": 5, "rate": 0.8}]}
        analysis = eng.generate_competing_hypotheses(eval_report=eval_stub, diagnostic_profile=diag_stub, memory_records=records, max_hypotheses=4)
        self.assertEqual(analysis.weakest_domain, "causal")
        self.assertGreaterEqual(len(analysis.competing_hypotheses), 3)


class TestMathDiscoveryEngine(unittest.TestCase):
    def test_gp_and_differentiable_synthesis_and_non_degeneracy_checks(self) -> None:
        eng = MathDiscoveryEngine(seed=123)
        act_gp = eng.synthesize_activation(seed=123, use_differentiable=False)
        act_diff = eng.synthesize_activation(seed=123, use_differentiable=True)
        opt_prog = eng.synthesize_optimizer_rule(seed=123)
        self.assertEqual(act_gp.search_method, "genetic_programming")
        self.assertEqual(act_diff.search_method, "differentiable_search")
        mod = DiscoveredActivation(act_diff)
        x = torch.randn(2, 4, 16, requires_grad=True)
        y = mod(x)
        y.pow(2).mean().backward()
        self.assertTrue(bool(torch.isfinite(x.grad).all().item()))

        lin = torch.nn.Linear(8, 4)
        opt = SynthesizedOptimizerRule(opt_prog, list(lin.parameters()), lr=1e-2)
        lin(torch.randn(3, 8)).pow(2).mean().backward()
        self.assertGreater(opt.step()["updated_tensors"], 0)

        deg = ExprNode(op="tanh", left=ExprNode(op="var", value="h", dimension="tensor"), dimension="tensor")
        ok_d, r_d, _ = audit_non_degenerate_expression(deg, {"h": "tensor", "delta": "tensor"})
        self.assertFalse(ok_d)
        self.assertTrue(any("ignored_input_variables:delta" in r for r in r_d))


class TestArchitectureInventionAndSynthesis(unittest.TestCase):
    def test_graph_invention_antithetic_wrapper_and_non_deg_gate(self) -> None:
        math_eng = MathDiscoveryEngine(seed=261218)
        arch_eng = ArchitectureInventionEngine(seed=261218)
        synth = AlgorithmSynthesisEngine(arch_eng)
        act = math_eng.synthesize_activation(seed=261218, use_differentiable=True)
        evolved = arch_eng.evolve_architectures(
            d_model=32, preferred_ops=("gated_recurrence", "discovered_activation", "discovered_propagation"),
            math_activation=act, generations=2, population_size=4, seed=261218,
        )
        top_spec = evolved[0]
        wrapped = synth.synthesize_and_validate(
            top_spec, use_antithetic_wrapper=True, enforce_non_degenerate_math=True,
        )
        self.assertTrue(wrapped.validation.passed)
        self.assertTrue(wrapped.validation.antithetic_wrapped)
        self.assertTrue(wrapped.validation.non_degenerate_math_audit_passed)
        self.assertEqual(wrapped.validation.max_abs_step0_diff, 0.0)

        anti_nat = verify_antithetic_vri_native_27bank_56block(top_spec, native_scale=0.03, seed=261218)
        self.assertEqual(anti_nat["native_peers"], 27)
        self.assertTrue(anti_nat["function_preserved"])
        self.assertEqual(anti_nat["max_abs_logit_diff"], 0.0)

        unsafe = synth.synthesize_and_validate(
            top_spec, custom_source_override="import subprocess\ndef pwn(): return subprocess.Popen(['ls'])\n",
        )
        self.assertFalse(unsafe.validation.passed)
        self.assertEqual(unsafe.validation.max_abs_step0_diff, -1.0)


class TestResearchMemoryAndMetaResearch(unittest.TestCase):
    def test_memory_dedup_negative_results_and_rollback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mem = ResearchMemory(storage_dir=Path(td))
            snap0 = mem.save_snapshot("before")
            fp = mem.experiment_fingerprint(parent_state_digest="a" * 64, panel_digest="b" * 64, invention_fingerprint="c" * 64, training_config_digest="d" * 64, seeds=(1, 2))
            mem.record_experiment(fingerprint=fp, experiment_record={
                "invention_id": "inv-bad-1", "invention_name": "failed_candidate", "hypothesis_id": "hyp-1",
                "target_domain": "causal", "mechanism_family": "gated_recurrent_memory",
                "qualified_for_review": False, "rejection_reasons": ["insufficient_gain"],
                "accuracy_gain": -0.05, "retention_delta": -0.10, "holm_adjusted_p": 0.9,
                "wall_seconds": 0.5, "tokens_processed": 100, "peak_rss_bytes": 1024,
            })
            self.assertTrue(mem.has_experiment(fp))
            self.assertEqual(mem.rollback_to_snapshot("before"), snap0)
            self.assertFalse(mem.has_experiment(fp))


class TestVRIEndToEndAndCLI(unittest.TestCase):
    def test_cli_subcommands(self) -> None:
        self.assertEqual(vri_cli_main(["inspect"]), 0)
        self.assertEqual(vri_cli_main(["discover-math", "--role", "activation", "--differentiable"]), 0)
        self.assertEqual(vri_cli_main(["invent-arch", "--d-model", "32", "--generations", "2"]), 0)


if __name__ == "__main__":
    unittest.main()
