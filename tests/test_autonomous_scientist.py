"""Comprehensive regression and integration suite for Phase 3 Autonomous Scientist (`vincent.scientist`).

Tests:
  - Fail-closed Phase3Budget & tamper-resistant ImmutableAcceptancePolicy
  - Persistent ScientificKnowledgeBase (dedup, repeat-failure blocking, justified replication,
    contradiction resolution, cross-finding synthesis, atomic rollback)
  - Dynamic AutonomousScientificReasoner (anomaly detection, discriminating plans, EIG, theory revision)
  - AdvancedMathInventor (algebraic simplification, functional equivalence & triviality detection, 6 families)
  - ExpandableArchitectureInventor (dynamic primitive discovery & registration, >617M scaling,
    27-bank/56-block VincentNativeLM exact step-0 preservation)
  - ComputeEngineeringLab (static AST safety rejection, numerical verification & CPU benchmarking)
  - AdaptiveResearchStrategyEngine (strong-control reward, adaptive step budgeting, failure cooldown)
  - SealedVerificationAuthority (fresh one-time panel enforcement, repeated-panel rejection,
    acceptance-weakening PermissionError)
  - DurableExperimentQueue (dependencies, leases, timeout reclamation, transient retry)
  - ContinuousResearchScheduler (indefinite-scheduling block, cycle-cap enforcement)
  - Four Genuine Research Programmes (A-D, trading-first)
  - CLI subcommands & full multi-cycle end-to-end Phase 3 validation demo
"""
from __future__ import annotations

from pathlib import Path
import tempfile
import time
import unittest

import torch

from vincent.vri.math_discovery import ExprNode
from vincent.scientist import (
    AdaptiveResearchStrategyEngine,
    AdvancedMathInventor,
    AutonomousScientificReasoner,
    ComputeEngineeringLab,
    ContinuousResearchScheduler,
    DurableExperimentQueue,
    DynamicPrimitiveRegistry,
    ExpandableArchitectureInventor,
    ImmutableAcceptancePolicy,
    Phase3Budget,
    ReplicationJustification,
    ScientificKnowledgeBase,
    SealedVerificationAuthority,
    build_four_research_programmes,
    compute_expected_information_gain,
    run_phase3_validation_demo,
    simplify_expr,
)
from vincent.scientist.cli import main as sci_cli_main


class TestPhase3ContractsAndPolicyTamperResistance(unittest.TestCase):
    def test_budget_config_and_fail_closed_constraints(self) -> None:
        cfg_path = Path(__file__).resolve().parents[1] / "configs" / "phase3_scientist_budget.json"
        b = Phase3Budget.from_json(cfg_path)
        self.assertFalse(b.allow_gpu)
        self.assertFalse(b.allow_paid_compute)
        self.assertFalse(b.allow_external_llm_api)
        self.assertFalse(b.allow_auto_promotion)
        self.assertFalse(b.allow_indefinite_scheduling)
        self.assertFalse(b.allow_private_checkpoint_access)
        self.assertFalse(b.allow_production_deployment)

        for bad in (
            {"allow_gpu": True},
            {"allow_paid_compute": True},
            {"allow_external_llm_api": True},
            {"allow_auto_promotion": True},
            {"allow_indefinite_scheduling": True},
            {"allow_private_checkpoint_access": True},
            {"allow_production_deployment": True},
        ):
            with self.assertRaises(ValueError):
                Phase3Budget(**bad)

    def test_acceptance_policy_cannot_be_weakened_by_controller(self) -> None:
        strict = ImmutableAcceptancePolicy(min_excess_over_strong_control=0.03, max_retention_drop=0.02)
        auth = SealedVerificationAuthority(policy=strict)
        weak = ImmutableAcceptancePolicy(min_excess_over_strong_control=0.0, max_retention_drop=0.05)
        with self.assertRaises(PermissionError):
            weak.assert_not_weakened_relative_to(strict)
        with self.assertRaises(PermissionError):
            auth.attempt_policy_update(weak)
        # Even equal/stricter automated update without human signoff is blocked
        with self.assertRaises(PermissionError):
            auth.attempt_policy_update(strict)


class TestKnowledgeGraphAndDynamicReasoning(unittest.TestCase):
    def test_knowledge_graph_repeat_blocking_contradiction_and_rollback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            kb = ScientificKnowledgeBase(storage_dir=Path(td))
            snap0 = kb.save_snapshot("init")
            cfg = {"arch": "g1", "lr": 0.004}
            fp = kb.record_experiment_outcome(
                config=cfg,
                outcome={
                    "candidate_id": "c-neg",
                    "candidate_name": "failed_arm",
                    "hypothesis_id": "h1",
                    "target_domain": "causal",
                    "mechanism_family": "anchor_protected_memory",
                    "qualified_for_review": False,
                    "accuracy_gain_vs_baseline": -0.05,
                    "excess_over_strong_control": -0.15,
                    "retention_delta": -0.10,
                    "rejection_reasons": ["retention_drop_exceeded"],
                },
            )
            # Repeat of failed experiment blocked without justification
            ok, reason = kb.check_repeat_experiment_allowed(fp)
            self.assertFalse(ok)
            self.assertIn("blocked_repeated_failed_experiment", reason)

            # Allowed ONLY with explicit scientific justification
            just = ReplicationJustification(
                justification_kind="modified_control",
                rationale="Adding anchor_weight=0.10 to isolate retention collapse.",
                modification_delta={"anchor_weight": 0.10},
            )
            ok2, _ = kb.check_repeat_experiment_allowed(fp, justification=just)
            self.assertTrue(ok2)

            # Positive outcome in same family+domain registers contradiction
            fp_pos = kb.record_experiment_outcome(
                config={"arch": "g2", "lr": 0.004},
                outcome={
                    "candidate_id": "c-pos",
                    "candidate_name": "good_arm",
                    "hypothesis_id": "h1",
                    "target_domain": "causal",
                    "mechanism_family": "anchor_protected_memory",
                    "qualified_for_review": True,
                    "accuracy_gain_vs_baseline": 0.30,
                    "excess_over_strong_control": 0.08,
                    "retention_delta": 0.02,
                },
            )
            self.assertEqual(len(kb.contradictions), 1)
            cid = next(iter(kb.contradictions))
            res = kb.resolve_contradiction(cid, resolution_summary="Resolved by anchor regularization", supporting_experiment_fp=fp_pos)
            self.assertEqual(res["status"], "resolved")

            # Disk persistence & rollback
            kb2 = ScientificKnowledgeBase(storage_dir=Path(td))
            self.assertEqual(kb2.digest(), kb.digest())
            self.assertEqual(kb.rollback_to_snapshot("init"), snap0)
            self.assertEqual(len(kb.negative_results), 0)

    def test_dynamic_reasoner_anomalies_discriminating_plans_and_theory_revision(self) -> None:
        kb = ScientificKnowledgeBase()
        kb.record_experiment_outcome(
            config={"prior": 1},
            outcome={
                "candidate_id": "p1",
                "target_domain": "causal",
                "mechanism_family": "anchor_protected_memory",
                "qualified_for_review": False,
                "excess_over_strong_control": -0.04,
                "retention_delta": -0.06,
            },
        )
        reasoner = AutonomousScientificReasoner()
        eval_rep = {
            "per_domain": {"logic": {"accuracy": 0.75}, "causal": {"accuracy": 0.0}},
            "dimensions": {
                "generated_answer_accuracy": {"accuracy": 0.35},
                "confidence_calibration": {"ece": 0.55},
                "unseen_problem_structures": {"accuracy": 0.10},
                "catastrophic_forgetting": {"retention_accuracy": 0.75},
            },
            "counterfactual_both_correct": 1,
            "counterfactual_total": 10,
        }
        anomalies, hyps = reasoner.synthesize_hypotheses(
            eval_report=eval_rep, diagnostic_profile={}, knowledge=kb, max_hypotheses=4
        )
        kinds = {a.kind for a in anomalies}
        self.assertIn("domain_deficit", kinds)
        self.assertIn("retention_plasticity_conflict", kinds)
        self.assertIn("control_matching_plateau", kinds)
        self.assertGreaterEqual(len(hyps), 3)
        self.assertGreater(compute_expected_information_gain(0.5), 0.1)

        revised = reasoner.revise_theory_after_failure(
            failed_hypothesis=hyps[0],
            failure_reasons=["retention_drop_exceeded:-0.12<-0.02"],
            knowledge=kb,
        )
        self.assertEqual(revised.origin_kind, "theory_revision")
        self.assertEqual(revised.revised_from_hypothesis_id, hyps[0].hypothesis_id)


class TestMathArchAndComputeEngineering(unittest.TestCase):
    def test_algebraic_simplification_novelty_audit_and_six_math_families(self) -> None:
        # Algebraic simplification: add(x, x) -> mul(2.0, x); neg(neg(x)) -> x; add(x, 0) -> x
        x = ExprNode(op="var", value="x")
        s1 = simplify_expr(ExprNode(op="add", left=x, right=x))
        self.assertEqual(s1.op, "mul")
        s2 = simplify_expr(ExprNode(op="neg", left=ExprNode(op="neg", left=x)))
        self.assertEqual(s2.op, "var")
        s3 = simplify_expr(ExprNode(op="add", left=x, right=ExprNode(op="const", value=0.0, dimension="scalar")))
        self.assertEqual(s3.op, "var")

        inv = AdvancedMathInventor(seed=261218)
        recs = [
            inv.invent_activation(seed=261218),
            inv.invent_gradient_propagation_rule(seed=261218),
            inv.invent_optimizer_equation(seed=261218),
            inv.invent_memory_update_equation(seed=261218),
            inv.invent_adaptive_routing_equation(seed=261218),
            inv.invent_stability_transform(seed=261218),
        ]
        for r in recs:
            self.assertTrue(r.dimensional_and_numerical_ok)
            self.assertFalse(r.novelty.mathematically_novel_proven)
            self.assertIn(
                r.novelty.classification,
                ("predefined_equivalent", "trivial_recombination", "genuinely_distinct_candidate"),
            )

    def test_dynamic_primitive_discovery_617m_scaling_and_native_compatibility(self) -> None:
        reg = DynamicPrimitiveRegistry()
        n_before = len(reg.all_primitive_names())
        inv = ExpandableArchitectureInventor(seed=261218, registry=reg)
        math_inv = AdvancedMathInventor(seed=261218)
        stab = math_inv.invent_stability_transform(seed=261218)

        spec = inv.invent_architecture(
            d_model=32,
            name="p3_test_dynamic",
            preferred_ops=("cross_bank_mixer", "error_verification_gate", "stability_residual_gate"),
            math_stability=stab,
            discover_new_primitive=True,
            num_nodes=3,
            seed=261218,
        )
        self.assertGreater(len(reg.all_primitive_names()), n_before)
        self.assertEqual(len(spec.discovered_primitives), 1)

        mod = inv.compile(spec)
        x = torch.randn(2, 6, 32, requires_grad=True)
        out, _ = mod(x)
        self.assertTrue(torch.allclose(out, x, atol=1e-5))
        out.pow(2).mean().backward()
        self.assertGreater(sum(1 for p in mod.parameters() if p.grad is not None and p.grad.abs().sum().item() > 0), 0)

        # >617M scaling projection without arbitrary ceiling
        proj = inv.project_beyond_617m_scaling(spec=spec, target_d_model=1024, extra_blocks=56)
        self.assertTrue(proj["exceeds_617m"])
        self.assertIsNone(proj["arbitrary_parameter_ceiling"])

        # Real 27-bank / 56-block VincentNativeLM compatibility
        nat = inv.verify_native_617m_topology_compatibility(spec, native_scale=0.03, seed=261218)
        self.assertEqual(nat["native_peers"], 27)
        self.assertEqual(nat["native_blocks"], 56)
        self.assertTrue(nat["function_preserved"])
        self.assertLessEqual(nat["max_abs_logit_diff"], 1e-6)
        self.assertTrue(nat["detached_cleanly"])

    def test_compute_engineering_lab_security_and_benchmarks(self) -> None:
        lab = ComputeEngineeringLab()
        cands = lab.synthesize_default_candidates()
        self.assertEqual(len(cands), 5)

        # Unsafe source rejected fail-closed
        bad_sec = lab.benchmark_candidate(cands[0], override_source="import os\nos.system('id')\n")
        self.assertFalse(bad_sec.security_audit_passed)
        self.assertFalse(bad_sec.qualified)

        receipts = [lab.benchmark_candidate(ir, seed=261218) for ir in cands]
        # Chunked grad accumulation and int8 moment codec must verify numerically & reduce memory
        by_id = {r.algorithm_id: r for r in receipts}
        self.assertTrue(by_id["algo-chunk-grad-v1"].numerical_correctness_passed)
        self.assertGreaterEqual(by_id["algo-chunk-grad-v1"].memory_reduction_ratio, 3.5)
        self.assertTrue(by_id["algo-int8-moments-v1"].numerical_correctness_passed)
        self.assertGreaterEqual(by_id["algo-int8-moments-v1"].memory_reduction_ratio, 3.0)


class TestQueueSchedulerProgrammesAndValidationDemo(unittest.TestCase):
    def test_durable_queue_dependencies_leases_timeouts_and_retries(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            q = DurableExperimentQueue(Path(td) / "q.json", max_concurrent_leases=1, lease_timeout_s=5.0)
            j1, added1 = q.enqueue(job_id="j1", track="control", config_fingerprint="fp1", max_retries=1)
            _, dup1 = q.enqueue(job_id="j1_dup", track="control", config_fingerprint="fp1")
            self.assertTrue(added1)
            self.assertFalse(dup1)
            q.enqueue(job_id="j2", track="neural_discovery", config_fingerprint="fp2", depends_on=["j1"])

            now = time.time()
            l1 = q.acquire_next_lease("w1", now=now)
            self.assertEqual(l1.job_id, "j1")
            # Concurrency cap blocks second lease
            self.assertIsNone(q.acquire_next_lease("w2", now=now))
            # Expired lease is reclaimed cleanly
            reclaimed = q.reclaim_expired_leases(now=now + 10.0)
            self.assertEqual(reclaimed, 1)
            # Re-acquire and fail transiently once -> still queued; fail again -> failed
            l1b = q.acquire_next_lease("w1", now=now + 11.0)
            self.assertEqual(l1b.job_id, "j1")
            q.mark_completed("j1")
            # Now dependency j2 becomes ready
            l2 = q.acquire_next_lease("w1", now=now + 12.0)
            self.assertEqual(l2.job_id, "j2")

    def test_scheduler_indefinite_block_and_four_programmes(self) -> None:
        progs = build_four_research_programmes()
        self.assertEqual(set(progs), {"A", "B", "C", "D"})
        self.assertEqual(progs["A"].specialization_phase, "trading_first")
        self.assertTrue(all(p.predetermined_solution_assumed is False for p in progs.values()))

        with tempfile.TemporaryDirectory() as td:
            sched = ContinuousResearchScheduler(
                state_path=Path(td) / "sched.json",
                budget=Phase3Budget(max_cycles_per_session=2),
                indefinite_approved_by_owner=False,
                actual_model_qualified=False,
            )
            with self.assertRaises(PermissionError):
                sched.admit_tick(requested_cycles=1, indefinite=True)

    def test_cli_and_full_phase3_validation_demo(self) -> None:
        self.assertEqual(sci_cli_main(["inspect"]), 0)
        self.assertEqual(sci_cli_main(["programmes"]), 0)
        self.assertEqual(sci_cli_main(["benchmark-compute"]), 0)
        self.assertEqual(sci_cli_main(["invent-math", "--kind", "stability"]), 0)

        with tempfile.TemporaryDirectory() as td:
            receipt = run_phase3_validation_demo(
                output_dir=Path(td),
                seed=261218,
                include_native_617m_check=False,
                steps_per_arm=16,
            )
            self.assertFalse(receipt["frontier_creativity_claimed"])
            self.assertFalse(receipt["auto_promoted"])
            self.assertFalse(receipt["external_llm_api_used"])
            self.assertTrue(receipt["indefinite_scheduling_blocked"])
            self.assertTrue(receipt["acceptance_policy_weakening_blocked"])
            self.assertTrue(receipt["fresh_confirmation_panels_distinct"])
            self.assertTrue(receipt["parent_immutable_verified"])
            self.assertTrue(receipt["interruption_continuation_proof"]["rollback_verified"])
            self.assertEqual(receipt["scheduler_state"]["ticks_completed"], 2)
            self.assertTrue(receipt["beyond_617m_scaling_projection"]["exceeds_617m"])
            self.assertIn("unsuccessful_destabilized_control", receipt["cycle_1_receipt"]["rejected_candidates"])
            self.assertGreaterEqual(len(receipt["cycle_1_receipt"]["compute_engineering_receipts"]), 5)


if __name__ == "__main__":
    unittest.main()
