"""Comprehensive regression, concurrency, fencing, retention & integration tests for Phase 3 (`vincent.scientist`)."""
from __future__ import annotations

import multiprocessing as mp
from pathlib import Path
import tempfile
import time
import unittest

import torch

from vincent.factory import ArchitectureCompiler, CurriculumEngine, TrainingConfig, UniversalEvaluator, model_state_digest
from vincent.vri.math_discovery import ExprNode
from vincent.scientist import (
    RETENTION_MECHANISMS,
    AdaptiveResearchStrategyEngine,
    AdvancedMathInventor,
    AutonomousScientificReasoner,
    ComputeEngineeringLab,
    ContinuousResearchScheduler,
    DurableExperimentQueue,
    DynamicPrimitiveRegistry,
    ExpandableArchitectureInventor,
    ImmutableAcceptancePolicy,
    Phase12IntegrationAdapter,
    Phase3Budget,
    ReplicationJustification,
    RetentionAndAcquisitionLab,
    ScientificKnowledgeBase,
    SealedVerificationAuthority,
    audit_expression_non_degeneracy,
    build_four_research_programmes,
    compute_expected_information_gain,
    compute_measured_information_gain_bits,
    run_phase3_validation_demo,
    simplify_expr,
    train_with_retention_mechanism,
)
from vincent.scientist.cli import main as sci_cli_main


def _mp_worker_acquire_and_complete(queue_path_str: str, worker_id: str, out_q) -> None:
    """Separate OS process worker testing cross-process fcntl locking and lease exclusivity."""
    q = DurableExperimentQueue(Path(queue_path_str), max_concurrent_leases=2, lease_timeout_s=30.0)
    claimed = []
    for _ in range(12):
        item = q.acquire_next_lease(worker_id)
        if item is None:
            time.sleep(0.01)
            continue
        claimed.append((item.job_id, item.lease_token, item.fence_epoch))
        time.sleep(0.005)
        q.mark_completed(
            item.job_id,
            lease_token=item.lease_token,
            worker_id=worker_id,
            fence_epoch=item.fence_epoch,
        )
    out_q.put(claimed)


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
        with self.assertRaises(PermissionError):
            auth.attempt_policy_update(strict)


class TestQueueConcurrencyAndStaleWorkerFencing(unittest.TestCase):
    def test_stale_worker_fencing_and_job_id_collision_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            q = DurableExperimentQueue(Path(td) / "q.json", max_concurrent_leases=1, lease_timeout_s=5.0)
            q.enqueue(job_id="j1", track="control", config_fingerprint="fp1", max_retries=2)
            # Duplicate fingerprint deduplicates cleanly
            _, added_dup = q.enqueue(job_id="j1_other", track="control", config_fingerprint="fp1")
            self.assertFalse(added_dup)
            # Distinct fingerprint with colliding job_id MUST raise ValueError
            with self.assertRaises(ValueError):
                q.enqueue(job_id="j1", track="control", config_fingerprint="fp_different")

            now = time.time()
            # Worker A acquires lease (epoch 1)
            lease_a = q.acquire_next_lease("worker_A", now=now)
            self.assertIsNotNone(lease_a)
            self.assertEqual(lease_a.fence_epoch, 1)

            # Lease expires; Worker B reclaims and acquires lease (epoch 2)
            lease_b = q.acquire_next_lease("worker_B", now=now + 10.0)
            self.assertIsNotNone(lease_b)
            self.assertEqual(lease_b.job_id, "j1")
            self.assertEqual(lease_b.fence_epoch, 2)
            self.assertNotEqual(lease_a.lease_token, lease_b.lease_token)

            # Stale Worker A tries to complete OR fail the job -> MUST be fenced with PermissionError!
            with self.assertRaises(PermissionError):
                q.mark_completed("j1", lease_token=lease_a.lease_token, worker_id="worker_A", fence_epoch=1)
            with self.assertRaises(PermissionError):
                q.mark_transient_failure("j1", "stale_err", lease_token=lease_a.lease_token, worker_id="worker_A", fence_epoch=1)

            # Active Worker B completes cleanly
            q.mark_completed("j1", lease_token=lease_b.lease_token, worker_id="worker_B", fence_epoch=2)
            self.assertEqual(q.summary()["status_counts"]["completed"], 1)

    def test_multiprocess_queue_serialization_no_double_claim(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            qpath = Path(td) / "mp_q.json"
            q = DurableExperimentQueue(qpath, max_concurrent_leases=2, lease_timeout_s=30.0)
            for i in range(8):
                q.enqueue(job_id=f"mp_job_{i:02d}", track="neural_discovery", config_fingerprint=f"fp_{i:02d}")

            ctx = mp.get_context("spawn")
            out_q = ctx.Queue()
            procs = [
                ctx.Process(target=_mp_worker_acquire_and_complete, args=(str(qpath), f"proc_{w}", out_q))
                for w in range(3)
            ]
            for p in procs:
                p.start()
            for p in procs:
                p.join(timeout=20)
                self.assertEqual(p.exitcode, 0)

            all_claimed = []
            for _ in range(3):
                all_claimed.extend(out_q.get(timeout=5))
            claimed_ids = [c[0] for c in all_claimed]
            # Every job claimed & completed EXACTLY once across all 3 OS processes!
            self.assertEqual(len(claimed_ids), 8)
            self.assertEqual(len(set(claimed_ids)), 8)
            self.assertEqual(q.summary()["status_counts"].get("completed"), 8)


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
            ok, reason = kb.check_repeat_experiment_allowed(fp)
            self.assertFalse(ok)
            self.assertIn("blocked_repeated_failed_experiment", reason)

            just = ReplicationJustification(
                justification_kind="modified_control",
                rationale="Adding parent_output_distillation to isolate retention collapse.",
                modification_delta={"mechanism": "parent_output_distillation"},
            )
            ok2, _ = kb.check_repeat_experiment_allowed(fp, justification=just)
            self.assertTrue(ok2)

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
            res = kb.resolve_contradiction(cid, resolution_summary="Resolved by distillation", supporting_experiment_fp=fp_pos)
            self.assertEqual(res["status"], "resolved")

            kb2 = ScientificKnowledgeBase(storage_dir=Path(td))
            self.assertEqual(kb2.digest(), kb.digest())
            self.assertEqual(kb.rollback_to_snapshot("init"), snap0)
            self.assertEqual(len(kb.negative_results), 0)

    def test_dynamic_reasoner_and_measured_vs_expected_ig(self) -> None:
        kb = ScientificKnowledgeBase()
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
        self.assertGreaterEqual(len(anomalies), 3)
        self.assertGreaterEqual(len(hyps), 3)
        eig = compute_expected_information_gain(0.5)
        mig = compute_measured_information_gain_bits(
            prior_prob=0.5, observed_qualified=False, observed_excess=-0.08, observed_retention_delta=-0.25
        )
        self.assertGreater(eig, 0.0)
        self.assertGreater(mig, 0.0)


class TestMathNonDegeneracyArchAndCompute(unittest.TestCase):
    def test_reject_ignored_input_variables_and_validate_six_math_families(self) -> None:
        # Degenerate expression 'h' ignoring 'delta' MUST be rejected
        deg_h = ExprNode(op="var", value="h", dimension="tensor")
        ok_deg, reasons_deg, _ = audit_expression_non_degeneracy(deg_h, {"h": "tensor", "delta": "tensor"})
        self.assertFalse(ok_deg)
        self.assertTrue(any("ignored_input_variables:delta" in r for r in reasons_deg))

        # Simplification removes redundant nested gate_blend(gate_blend(x, x), x)
        x = ExprNode(op="var", value="x")
        gb = ExprNode(op="gate_blend", left=x, right=x)
        gb2 = ExprNode(op="gate_blend", left=gb, right=x)
        self.assertEqual(simplify_expr(gb2).digest(), gb.digest())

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
            self.assertTrue(r.non_degenerate_ok)
            self.assertTrue(r.novelty.all_required_vars_active)
            self.assertEqual(r.validation_metrics["missing_variables"], [])
            self.assertFalse(r.novelty.mathematically_novel_proven)

        bench = inv.benchmark_activation_against_established(recs[0], seed=261218, steps=20)
        self.assertIn("silu", bench["established_baselines_mse"])
        self.assertFalse(bench["mathematically_novel_proven"])

    def test_compute_engineering_measured_ram_and_exact_segmented_custody(self) -> None:
        lab = ComputeEngineeringLab()
        cands = lab.synthesize_default_candidates()
        self.assertEqual(len(cands), 7)

        bad_sec = lab.benchmark_candidate(cands[0], override_source="import os\nos.system('id')\n")
        self.assertFalse(bad_sec.security_audit_passed)
        self.assertFalse(bad_sec.qualified)

        by_id = {ir.algorithm_id: lab.benchmark_candidate(ir, seed=261218) for ir in cands}
        # Exact segmented checkpoint custody passes bit-exact parity & next-update match
        seg = by_id["algo-segmented-exact-ckpt-v1"]
        self.assertEqual(seg.custody_class, "exact_state_custody")
        self.assertTrue(seg.qualified)
        self.assertEqual(seg.max_abs_error, 0.0)
        self.assertTrue(seg.details["exact_next_update_digest_match"])

        # Approximate int8 moments explicitly separated from exact custody
        i8 = by_id["algo-int8-moments-v1"]
        self.assertEqual(i8.custody_class, "approximate_not_for_exact_custody")
        self.assertTrue(i8.details["excluded_from_exact_checkpoint_custody"])
        self.assertGreaterEqual(i8.measured_tracemalloc_cand_peak_bytes, 0)

    def test_dynamic_primitive_and_native_617m_topology(self) -> None:
        reg = DynamicPrimitiveRegistry()
        n_before = len(reg.all_primitive_names())
        inv = ExpandableArchitectureInventor(seed=261218, registry=reg)
        math_inv = AdvancedMathInventor(seed=261218)
        stab = math_inv.invent_stability_transform(seed=261218)
        prop = math_inv.invent_adaptive_routing_equation(seed=261218)

        spec = inv.invent_architecture(
            d_model=32,
            name="p3_test_dynamic",
            preferred_ops=("cross_bank_mixer", "discovered_propagation", "stability_residual_gate"),
            math_propagation=prop,
            math_stability=stab,
            discover_new_primitive=True,
            num_nodes=3,
            seed=261218,
        )
        self.assertGreater(len(reg.all_primitive_names()), n_before)
        nat = inv.verify_native_617m_topology_compatibility(spec, native_scale=0.03, seed=261218)
        self.assertEqual(nat["native_peers"], 27)
        self.assertEqual(nat["native_blocks"], 56)
        self.assertTrue(nat["function_preserved"])
        self.assertLessEqual(nat["max_abs_logit_diff"], 1e-6)
        self.assertTrue(nat["detached_cleanly"])


class TestRetentionLabWorkIntegrationAndFullDemo(unittest.TestCase):
    def test_retention_mechanisms_and_immutable_parent(self) -> None:
        compiler = ArchitectureCompiler()
        spec = compiler.registry.get_template("vincent-factory-synthetic-tiny")
        raw, _ = compiler.compile(spec, seed=261218)
        curr = CurriculumEngine(master_seed=261218)
        ev = UniversalEvaluator(curr)
        conf_p = ev.create_sealed_panel("ret_test_c", ["logic", "causal"], split="heldout", per_domain=4, seed=261218)
        ret_p = ev.create_sealed_panel("ret_test_r", ["logic"], split="retention", per_domain=4, seed=261218)
        t_logic = curr.build_split_panel(["logic"], split="train", per_domain=24, complexity=1)
        t_causal = curr.build_split_panel(["causal"], split="train", per_domain=24, complexity=1)

        arch_inv = ExpandableArchitectureInventor(seed=261218)
        ext = arch_inv.compile(
            arch_inv.invent_architecture(
                d_model=int(raw.d_model),
                name="ret_ext",
                preferred_ops=("gated_recurrence", "stability_residual_gate"),
                discover_new_primitive=False,
                num_nodes=2,
            )
        )
        lab = RetentionAndAcquisitionLab(curriculum=curr, evaluator=ev)
        res = lab.run_comparative_study(
            parent_model=raw,
            train_tasks=t_causal,
            replay_tasks=t_logic,
            confirmation_panel=conf_p,
            retention_panel=ret_p,
            extension_module=ext,
            mechanisms=("full_finetune_replay", "frozen_parent_extension", "parent_output_distillation", "gradient_conflict_projection"),
            seeds=(261218,),
            steps=6,
        )
        self.assertEqual(len(res["results"]), 4)
        for row in res["results"]:
            self.assertTrue(row["parent_immutable_verified"])
            self.assertTrue(row["reproducibility_verified"])

    def test_phase12_duplicate_private_run_blocking_and_actual_packages(self) -> None:
        adapter = Phase12IntegrationAdapter()
        with self.assertRaises(ValueError):
            adapter.assert_not_duplicate_private_run("private_actual_decision_diagnostic_zero_update")
        with self.assertRaises(ValueError):
            adapter.assert_not_duplicate_private_run("private_actual_native_content_history_zero_update_engineering")
        summary = adapter.export_integration_summary(
            best_retention_mechanism="parent_output_distillation",
            best_arch_graph_digest="a" * 64,
            best_math_formula="add(silu(x), tanh(x))",
        )
        self.assertEqual(len(summary["actual_617m_packages"]), 6)
        self.assertTrue(summary["duplicate_private_execution_blocked"])
        self.assertFalse(summary["private_execution_executed_by_phase3_agent"])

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
                steps_per_arm=12,
                run_retention_lab=False,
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
            self.assertTrue(receipt["cycle_1_receipt"]["strategy_comparison"]["search_budget_matched"])
            self.assertTrue(receipt["cycle_2_receipt"]["strategy_comparison"]["search_budget_matched"])
            self.assertEqual(len(receipt["phase12_work_integration"]["actual_617m_packages"]), 6)


if __name__ == "__main__":
    unittest.main()
