"""Comprehensive automated regression suite for Vincent Intelligence Factory.

Tests all 12 Factory subsystems, AntitheticResidualBranch step-0 preservation &
gradient flow, fail-closed safety invariants, real 27-bank / 56-block
VincentNativeLM compatibility, and the end-to-end synthetic demo.
Runs strictly on authorized public CPU without external APIs or private weights.
"""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import torch

from vincent.factory import (
    COGNITIVE_REGISTRY,
    DETERMINISTIC_UTILITY_REGISTRY,
    DOMAINS,
    FAILURE_MODES,
    AntitheticResidualBranch,
    ArchitectureCompiler,
    ArchitectureSpec,
    ComponentSpec,
    CurriculumEngine,
    CurriculumScheduler,
    DatasetRecord,
    DiagnosticObservation,
    FailureAnalysisEngine,
    KnowledgeAcquisitionEngine,
    NativeUnifiedBridge,
    ProgressiveExpansionEngine,
    ResourceBudget,
    UniversalEvaluator,
    build_cognitive_module,
    holm_bonferroni,
    mcnemar_exact_p,
    model_state_digest,
    run_end_to_end_demo,
    wilson_ci,
)
from vincent.factory.cli import main as cli_main


class TestArchitectureCompiler(unittest.TestCase):
    def test_compile_validate_and_unlimited_scale_estimate(self) -> None:
        compiler = ArchitectureCompiler()
        tiny_spec = compiler.registry.get_template("vincent-factory-synthetic-tiny")
        model, info = compiler.compile(tiny_spec, seed=101)
        self.assertTrue(info["validation"]["valid"])
        self.assertGreater(info["resources"]["trainable_parameters"], 10_000)
        chain = compiler.registry.get_lineage(info["spec_digest"])
        self.assertEqual(len(chain), 1)

        big_spec = ArchitectureSpec(
            name="vincent-future-2b",
            family="vincent_native_lm",
            vocab_size=4096,
            d_model=1024,
            num_heads=16,
            num_layers=12,
            ffn_dim=4096,
            kv_latent_dim=256,
            max_seq_len=2048,
            peer_count=27,
            block_count=168,
        )
        est = compiler.estimate_spec_parameters(big_spec)
        self.assertTrue(est["exceeds_617m"])
        self.assertIsNone(est["arbitrary_ceiling"])

    def test_native_27bank_56block_function_preserving_attach_detach(self) -> None:
        compiler = ArchitectureCompiler()
        native_spec = compiler.registry.get_template("vincent-native-617m-canonical")
        model, info = compiler.compile(native_spec, seed=261218, native_scale=0.03)
        self.assertEqual(len(model.peer_ids), 27)
        self.assertTrue(info["validation"]["valid"])

        comp = ComponentSpec(name="factory_wm", kind="working_memory", kwargs={"state_dim": 16})
        rep = compiler.attach_to_native(model, comp, verify_preservation=True)
        self.assertTrue(rep["function_preserved"])
        self.assertLessEqual(rep["max_abs_logit_diff"], 1e-6)
        self.assertGreater(rep["added_parameters"], 0)
        compiler.detach_from_native(model, "factory_wm")
        self.assertFalse(hasattr(model, "factory_wm"))

    def test_antithetic_residual_branch_exact_step0_and_native_attach(self) -> None:
        branch = AntitheticResidualBranch(d_model=32, rank=12, seed=261218)
        chk = branch.verify_step0_and_gradients()
        self.assertTrue(chk["exact_step0_preserved"])
        self.assertEqual(chk["step0_max_abs_diff"], 0.0)
        self.assertTrue(chk["down_grad_nonzero"])
        self.assertTrue(chk["up_grad_nonzero"])
        self.assertTrue(chk["ref_frozen"])

        compiler = ArchitectureCompiler()
        compiler.registry.register_component("antithetic_residual_branch", AntitheticResidualBranch)
        native_spec = compiler.registry.get_template("vincent-native-617m-canonical")
        native_model, _ = compiler.compile(native_spec, seed=261218, native_scale=0.03)
        rep = compiler.attach_to_native(
            native_model,
            ComponentSpec(name="factory_anti", kind="antithetic_residual_branch", kwargs={"rank": 12}),
            verify_preservation=True,
        )
        self.assertTrue(rep["function_preserved"])
        self.assertEqual(rep["max_abs_logit_diff"], 0.0)
        compiler.detach_from_native(native_model, "factory_anti")
        self.assertFalse(hasattr(native_model, "factory_anti"))


class TestCognitiveLibrary(unittest.TestCase):
    def test_all_16_trainable_modules_preserve_zero_init_and_backprop(self) -> None:
        self.assertEqual(len(COGNITIVE_REGISTRY), 16)
        self.assertGreaterEqual(len(DETERMINISTIC_UTILITY_REGISTRY), 4)
        for util in DETERMINISTIC_UTILITY_REGISTRY.values():
            self.assertFalse(util["is_trainable_neural"])

        x = torch.randn(2, 6, 32, requires_grad=True)
        for kind in sorted(COGNITIVE_REGISTRY):
            with self.subTest(mechanism=kind):
                mod = build_cognitive_module(kind, d_model=32)
                self.assertTrue(mod.IS_TRAINABLE_NEURAL)
                self.assertFalse(mod.CLAIMS_INTELLIGENCE_IMPROVEMENT)
                res = mod.resource_estimate()
                self.assertGreater(res["parameters"], 0)
                self.assertFalse(res["claims_intelligence_improvement"])

                out, info = mod(x)
                self.assertEqual(tuple(out.shape), (2, 6, 32))
                self.assertTrue(torch.allclose(out, x, atol=1e-5))
                loss = out.pow(2).mean()
                if isinstance(info.get("aux_loss"), torch.Tensor):
                    loss = loss + info["aux_loss"]
                loss.backward()
                nonzero_grads = sum(
                    1 for p in mod.parameters() if p.grad is not None and p.grad.abs().sum().item() > 0
                )
                self.assertGreater(nonzero_grads, 0, f"No nonzero gradient for {kind}")

                ctrl = mod.scientific_control()
                ctrl_out, _ = ctrl(x.detach())
                self.assertTrue(torch.allclose(ctrl_out, x.detach(), atol=1e-6))


class TestCurriculumEngine(unittest.TestCase):
    def test_all_15_domains_verifiable_ood_counterfactual_and_firewall(self) -> None:
        self.assertEqual(len(DOMAINS), 15)
        eng = CurriculumEngine(master_seed=42)
        for dom in DOMAINS:
            with self.subTest(domain=dom):
                t1 = eng.generate_one(dom, split="train", index=0, complexity=1)
                t2 = eng.generate_one(dom, split="train", index=0, complexity=1)
                self.assertEqual(t1.problem_id, t2.problem_id)
                self.assertTrue(t1.verify(t1.answer))
                self.assertFalse(t1.verify("__WRONG_VALUE__"))

                ood = eng.generate_one(dom, split="heldout", index=1, complexity=2, ood_structure=True)
                self.assertTrue(ood.is_ood_structure)
                self.assertTrue(ood.verify(ood.answer))

                cf = eng.generate_counterfactual(t1)
                self.assertTrue(cf.is_counterfactual)
                self.assertEqual(cf.parent_problem_id, t1.problem_id)
                self.assertNotEqual(cf.prompt, t1.prompt)

        stream = eng.iter_tasks(["arithmetic", "trading"], split="train", count=200, complexity=1)
        items = list(stream)
        self.assertEqual(len(items), 200)
        self.assertEqual(len({t.semantic_id for t in items}), 200)

        sched = CurriculumScheduler(initial_complexity=1, max_complexity=4, mastery_threshold=0.8)
        self.assertEqual(sched.update("calibration", 0.90, 10), 2)
        with self.assertRaises(ValueError):
            sched.update("heldout", 1.0, 20)


class TestDiagnosticsAndEvaluator(unittest.TestCase):
    def test_all_11_failure_modes_and_12_eval_dimensions(self) -> None:
        self.assertEqual(len(FAILURE_MODES), 11)
        eng = CurriculumEngine(master_seed=99)
        diag = FailureAnalysisEngine(eng)
        t_arith = eng.generate_one("arithmetic", split="calibration", index=0, complexity=1)
        t_ctx = eng.generate_one("contextual", split="calibration", index=0, complexity=1)
        t_ood = eng.generate_one("logic", split="calibration", index=0, complexity=2, ood_structure=True)

        self.assertEqual(
            diag.classify_observation(DiagnosticObservation(t_arith, "0", False, 0.5, 1, 2, budget_exhausted=True)),
            "computational_limitation",
        )
        self.assertEqual(
            diag.classify_observation(DiagnosticObservation(t_arith, "0", False, 0.5, 2, 2, prior_accuracy=0.85)),
            "catastrophic_forgetting",
        )
        self.assertEqual(
            diag.classify_observation(DiagnosticObservation(t_arith, "", False, 0.5, 0, 4)),
            "premature_conclusion",
        )
        self.assertEqual(
            diag.classify_observation(DiagnosticObservation(t_ood, "FALSE", False, 0.5, 5, 5)),
            "poor_generalization",
        )
        self.assertEqual(
            diag.classify_observation(
                DiagnosticObservation(t_ctx, "0", False, 0.5, 2, 2, hinted_correct=True, distractor_correct=False)
            ),
            "contextual_interference",
        )
        self.assertEqual(
            diag.classify_observation(DiagnosticObservation(t_ctx, "0", False, 0.5, 2, 2, hinted_correct=True)),
            "retrieval_failure",
        )
        self.assertEqual(
            diag.classify_observation(DiagnosticObservation(t_ctx, "0", False, 0.5, 2, 2, hinted_correct=False)),
            "memory_failure",
        )

        ev = UniversalEvaluator(eng)
        panel = ev.create_sealed_panel(
            "test_panel",
            ["arithmetic", "logic"],
            split="heldout",
            per_domain=3,
            complexities=(1,),
            include_ood=True,
            seed=99,
        )
        with self.assertRaises(ValueError):
            ev.assert_not_in_sealed_panels([panel.tasks[0]])

        report = ev.evaluate("oracle_stub", lambda p: ("TRUE", 0.7, 4), panel)
        self.assertEqual(len(report.dimensions), 12)
        self.assertFalse(report.frontier_intelligence_claimed)
        self.assertFalse(report.arbitrary_composite_score_emitted)

        m, lo, hi = wilson_ci(8, 10)
        self.assertTrue(0.0 <= lo <= m <= hi <= 1.0)
        mc = mcnemar_exact_p([False] * 10, [True] * 10)
        self.assertLess(mc["exact_two_sided_p"], 0.01)


class TestProgressiveExpansionAndKnowledge(unittest.TestCase):
    def test_function_preserving_expansions_migration_and_rollback(self) -> None:
        compiler = ArchitectureCompiler()
        spec = compiler.registry.get_template("vincent-factory-synthetic-tiny")
        parent, _ = compiler.compile(spec, seed=7)
        opt = torch.optim.AdamW(parent.parameters(), lr=3e-3)
        x = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
        y = torch.tensor([[-100, 2, 3, 4]], dtype=torch.long)
        parent(x, labels=y)["loss"].backward()
        opt.step()
        parent_sha = model_state_digest(parent)

        exp = ProgressiveExpansionEngine(compiler)
        for kind, kw in [
            ("residual_branch", {"rank": 8}),
            ("cognitive_module", {"component": "working_memory", "state_dim": 16}),
            ("depth", {"add_layers": 1}),
            ("ffn_width", {"delta_ffn": 16}),
        ]:
            with self.subTest(expansion=kind):
                child, child_opt, receipt = exp.expand_model(parent, expansion_kind=kind, spec=kw, optimizer=opt)
                self.assertTrue(receipt.function_preserved)
                self.assertTrue(receipt.parent_immutable_verified)
                self.assertGreater(receipt.added_parameters, 0)
                self.assertEqual(model_state_digest(parent), parent_sha)
                self.assertGreater(len(child_opt.state), 0)
                rb = exp.rollback_to_parent(parent, receipt)
                self.assertTrue(rb["rolled_back"])
                self.assertEqual(rb["restored_parent_digest"], parent_sha)

    def test_knowledge_acquisition_fail_closed_and_staging(self) -> None:
        kae = KnowledgeAcquisitionEngine()
        all_ds = kae.list_datasets()
        self.assertEqual(len(all_ds), 29)
        self.assertEqual(len(kae.list_datasets(only_approved=True)), 0)

        ok, reasons = kae.verify_rights_and_admission(all_ds[0].dataset_id)
        self.assertFalse(ok)
        self.assertGreater(len(reasons), 0)

        kae.register_dataset(
            DatasetRecord(
                dataset_id="verified/trading-synthetic-v1",
                origin="verified_internal",
                domains=("trading",),
                stage="trading_first",
                revision="a" * 40,
                license_id="apache-2.0",
                license_verified=True,
                provenance_verified=True,
                contamination_checked=True,
                training_approved=True,
            )
        )
        rows = [
            {"prompt": "TRADING long qty=2 entry=100 exit=110 fee=1 net_pnl | ANSWER:", "answer": "18"},
            {"prompt": "TRADING long qty=2 entry=100 exit=110 fee=1 net_pnl | ANSWER:", "answer": "18"},
            {"prompt": "short", "answer": "1"},
        ]
        tasks, rep, manifest = kae.qualify_and_build_manifest("verified/trading-synthetic-v1", rows)
        self.assertTrue(rep.admitted)
        self.assertEqual(rep.rows_retained, 1)
        self.assertEqual(rep.duplicates_removed, 1)
        self.assertEqual(rep.quality_rejected, 1)
        self.assertIn("manifest_digest", manifest)


class TestOrchestrationSearchAndDemo(unittest.TestCase):
    def test_budget_guards_and_holm_bonferroni(self) -> None:
        with self.assertRaises(ValueError):
            ResourceBudget(allow_gpu=True)
        with self.assertRaises(ValueError):
            ResourceBudget(allow_paid_compute=True)
        with self.assertRaises(ValueError):
            ResourceBudget(allow_external_llm_api=True)
        with self.assertRaises(ValueError):
            ResourceBudget(allow_auto_promotion=True)

        adj = holm_bonferroni([0.01, 0.04, 0.20])
        self.assertAlmostEqual(adj[0], 0.03)
        self.assertAlmostEqual(adj[1], 0.08)
        self.assertAlmostEqual(adj[2], 0.20)

    def test_native_27bank_56block_unified_bridge(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            native_rec = NativeUnifiedBridge.run_native_fixture_step_and_resume(
                Path(td) / "native", scale=0.03, seed=261218
            )
            self.assertEqual(native_rec["native_peers"], 27)
            self.assertEqual(native_rec["native_blocks"], 56)
            self.assertTrue(native_rec["exact_restore_verified"])

    def test_cli_subcommands(self) -> None:
        self.assertEqual(cli_main(["inspect-registry"]), 0)
        self.assertEqual(cli_main(["list-modules"]), 0)
        self.assertEqual(cli_main(["audit-datasets"]), 0)
        self.assertEqual(cli_main(["estimate-arch", "--template", "vincent-native-expanded-1p2b"]), 0)
        self.assertEqual(cli_main(["generate-tasks", "--domain", "trading", "--count", "3"]), 0)

    def test_full_end_to_end_demonstration_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            receipt = run_end_to_end_demo(
                output_dir=Path(td),
                seed=261218,
                include_native_bridge_check=False,
            )
            self.assertFalse(receipt["frontier_intelligence_claimed"])
            self.assertFalse(receipt["auto_promoted"])
            self.assertFalse(receipt["external_llm_api_used"])
            self.assertTrue(receipt["checkpoint_continuation_drill"]["bit_exact_continuation_verified"])
            self.assertTrue(receipt["knowledge_registry_audit"]["unverified_admitted_blocked"])
            cycle = receipt["research_cycle"]
            self.assertTrue(cycle["parent_immutable_verified"])
            self.assertIn("intentional_unsuccessful_destabilized", cycle["rejected_candidates"])
            self.assertIsNotNone(cycle["next_research_objective"]["next_target_domain"])


if __name__ == "__main__":
    unittest.main()
