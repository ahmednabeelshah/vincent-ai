"""Comprehensive regression tests for Vincent Intelligence Factory.

Public synthetic CPU-only tests. Never accesses private checkpoints,
external networks, paid compute, or production deployments.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import unittest

import torch

from vincent.factory.cli import main as cli_main
from vincent.factory.cognitive import (
    COGNITIVE_REGISTRY,
    DETERMINISTIC_UTILITY_REGISTRY,
    build_cognitive_module,
)
from vincent.factory.compiler import ArchitectureCompiler, ArchitectureSpec, ComponentSpec
from vincent.factory.contracts import ResourceBudget, model_state_digest
from vincent.factory.curriculum import DOMAINS, CurriculumEngine, CurriculumScheduler
from vincent.factory.diagnostics import FailureAnalysisEngine, PredictionRecord
from vincent.factory.evaluator import UniversalEvaluator, build_sealed_panel, mcnemar_exact_pvalue, wilson_ci
from vincent.factory.expansion import ProgressiveExpansionEngine, capacity_utilization_diagnostics, expansion_decision
from vincent.factory.knowledge import DatasetRegistration, KnowledgeAcquisitionEngine
from vincent.factory.orchestrator import (
    FactoryCharTokenizer,
    FactoryCheckpointJournal,
    FactoryTrainer,
    TrainingConfig,
    make_task_predictor,
)
from vincent.factory.search import (
    BoundedSearchEngine,
    ExperimentCandidateSpec,
    ExperimentRegistry,
    holm_bonferroni_adjust,
)


class TestIntelligenceFactory(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="test-vincent-factory-")
        self.addCleanup(self._tmp.cleanup)
        self.tmp_dir = Path(self._tmp.name)
        torch.manual_seed(261218)

    def test_resource_budget_and_safety_guards(self) -> None:
        budget_path = Path(__file__).resolve().parents[1] / "configs" / "factory_budget.json"
        b = ResourceBudget.from_json(str(budget_path))
        self.assertFalse(b.allow_gpu)
        self.assertFalse(b.allow_paid_compute)
        self.assertFalse(b.allow_external_llm_api)
        self.assertFalse(b.allow_auto_promotion)
        for bad_kw in (
            {"allow_gpu": True},
            {"allow_paid_compute": True},
            {"allow_external_llm_api": True},
            {"allow_auto_promotion": True},
            {"max_cpu_threads": 16},
        ):
            with self.assertRaises(ValueError):
                ResourceBudget(**bad_kw)

    def test_architecture_compiler_and_beyond_617m_scaling(self) -> None:
        compiler = ArchitectureCompiler()
        spec = compiler.registry.get_template("vincent-factory-synthetic-tiny")
        ext_spec = spec.with_components(
            ComponentSpec(name="mem_0", kind="working_memory", kwargs={"state_dim": 16}),
            name="tiny-with-mem",
        )
        model, report = compiler.compile(ext_spec, seed=101)
        self.assertTrue(report["validation"]["valid"])
        self.assertGreater(report["resources"]["trainable_parameters"], 0)
        lineage = compiler.registry.get_lineage(ext_spec.digest())
        self.assertEqual(len(lineage), 1)
        self.assertEqual(lineage[0].parent_digest, spec.digest())

        # Analytical scaling >617M without arbitrary ceiling
        big_spec = compiler.registry.get_template("vincent-native-expanded-1p2b")
        big_est = compiler.estimate_spec_parameters(big_spec)
        self.assertIsNone(big_est["arbitrary_ceiling"])
        self.assertGreater(big_est["estimated_parameters"], 0)

        # Verify arbitrary >1B custom spec works with no cap
        huge_spec = ArchitectureSpec(
            name="vincent-future-2b",
            family="vincent_factory_lm",
            vocab_size=32000,
            d_model=2048,
            num_heads=16,
            num_layers=24,
            ffn_dim=8192,
            max_seq_len=4096,
        )
        huge_est = compiler.estimate_spec_parameters(huge_spec)
        self.assertTrue(huge_est["exceeds_617m"])
        self.assertGreater(huge_est["estimated_parameters"], 1_000_000_000)

        # Real 27-bank / 56-block VincentNativeLM function-preserving attach & detach
        native_spec = compiler.registry.get_template("vincent-native-617m-canonical")
        native_model, native_rep = compiler.compile(native_spec, seed=102, native_scale=0.03)
        self.assertEqual(len(native_model.peer_ids), 27)
        att = compiler.attach_to_native(
            native_model,
            ComponentSpec(name="test_cog_wm", kind="working_memory", kwargs={"state_dim": 16}),
            verify_preservation=True,
        )
        self.assertTrue(att["function_preserved"])
        self.assertLessEqual(att["max_abs_logit_diff"], 1e-6)
        compiler.detach_from_native(native_model, "test_cog_wm")
        self.assertFalse(hasattr(native_model, "test_cog_wm"))

    def test_all_16_cognitive_modules_trainable_and_zero_init(self) -> None:
        self.assertEqual(len(COGNITIVE_REGISTRY), 16)
        self.assertTrue(all(v["is_trainable_neural"] is False for v in DETERMINISTIC_UTILITY_REGISTRY.values()))
        x = torch.randn(2, 6, 32, requires_grad=True)
        for kind in sorted(COGNITIVE_REGISTRY):
            with self.subTest(kind=kind):
                mod = build_cognitive_module(kind, d_model=32)
                self.assertTrue(mod.IS_TRAINABLE_NEURAL)
                self.assertFalse(mod.CLAIMS_INTELLIGENCE_IMPROVEMENT)
                res = mod.resource_estimate()
                self.assertGreater(res["parameters"], 0)
                self.assertFalse(res["claims_intelligence_improvement"])

                # Function preservation at initialization (zero-init output projection)
                out, info = mod(x)
                self.assertEqual(tuple(out.shape), tuple(x.shape))
                self.assertLessEqual(float((out - x).abs().max().item()), 1e-6)
                self.assertIsInstance(info, dict)

                # Differentiable gradient flow into module parameters
                mod.zero_grad(set_to_none=True)
                loss = out.square().mean()
                if "aux_loss" in info and isinstance(info["aux_loss"], torch.Tensor):
                    loss = loss + info["aux_loss"]
                loss.backward()
                nonzero_grads = sum(
                    1 for p in mod.parameters() if p.grad is not None and p.grad.count_nonzero().item() > 0
                )
                self.assertGreater(nonzero_grads, 0)

                # Matched scientific control
                ctrl = mod.scientific_control()
                c_out, _ = ctrl(x.detach())
                self.assertEqual(tuple(c_out.shape), tuple(x.shape))

    def test_all_15_curriculum_domains_ood_counterfactual_firewall(self) -> None:
        self.assertEqual(len(DOMAINS), 15)
        eng = CurriculumEngine(master_seed=777)
        for dom in DOMAINS:
            with self.subTest(domain=dom):
                t1 = eng.generate_one(dom, split="train", index=0, complexity=1, ood_structure=False)
                t1_repeat = eng.generate_one(dom, split="train", index=0, complexity=1, ood_structure=False)
                self.assertEqual(t1.problem_id, t1_repeat.problem_id)
                self.assertTrue(t1.verify(t1.answer))
                self.assertFalse(t1.verify("__WRONG_ANSWER__"))

                t_ood = eng.generate_one(dom, split="heldout", index=0, complexity=2, ood_structure=True)
                self.assertTrue(t_ood.is_ood_structure)
                self.assertTrue(t_ood.verify(t_ood.answer))

                cf = eng.generate_counterfactual(t1)
                self.assertTrue(cf.is_counterfactual)
                self.assertEqual(cf.parent_problem_id, t1.problem_id)
                self.assertNotEqual(cf.prompt, t1.prompt)

        # Firewall blocks cross-split semantic leakage
        t_eval = eng.generate_one("arithmetic", split="heldout", index=5, complexity=1)
        eng.firewall.register(t_eval)
        leaked = copy.copy(t_eval)
        object.__setattr__(leaked, "split", "train")
        self.assertTrue(eng.firewall.is_contaminated_for_train(leaked))
        with self.assertRaises(ValueError):
            eng.firewall.register(leaked)

        # Calibration-only scheduler
        sched = CurriculumScheduler(initial_complexity=1, max_complexity=3, mastery_threshold=0.8)
        with self.assertRaises(ValueError):
            sched.update("heldout", 0.95, 20)
        self.assertEqual(sched.update("calibration", 0.5, 20), 1)
        self.assertEqual(sched.update("calibration", 0.9, 20), 2)

    def test_failure_analysis_and_sealed_evaluator_12_axes(self) -> None:
        eng = CurriculumEngine(master_seed=999)
        heldout = build_sealed_panel(eng, panel_id="p-test", domains=["logic", "causal", "conflicting"], split="heldout", per_domain=4, complexities=(1, 2))
        retention = build_sealed_panel(eng, panel_id="p-ret", domains=["logic"], split="retention", per_domain=4, complexities=(1,))
        with self.assertRaises(ValueError):
            heldout.assert_not_training("train")

        def mock_base(task):
            ok = task.domain == "logic" and task.complexity == 1
            return PredictionRecord(
                task=task,
                prediction=task.answer if ok else "",
                correct=ok,
                confidence=0.92,
                generated_tokens=4 if ok else 0,
                latency_s=0.01,
                truncated=not ok,
            )

        def mock_cand(task):
            ok = task.domain in ("logic", "causal")
            return PredictionRecord(
                task=task,
                prediction=task.answer if ok else "WRONG",
                correct=ok,
                confidence=0.85 if ok else 0.3,
                generated_tokens=4,
                latency_s=0.01,
                truncated=False,
            )

        ev = UniversalEvaluator()
        r_base = ev.evaluate_panel("base", heldout, mock_base, retention_panel=retention)
        r_cand = ev.evaluate_panel(
            "cand",
            heldout,
            mock_cand,
            retention_panel=retention,
            parent_retention_accuracy=r_base["axes"]["catastrophic_forgetting"]["retention_accuracy"],
            transfer_domains=["conflicting"],
        )
        self.assertFalse(r_base["frontier_intelligence_equivalent"])
        self.assertIsNone(r_base["arbitrary_composite_score"])
        self.assertEqual(len(r_cand["axes"]), 12)

        paired = ev.compare_paired(r_base, r_cand)
        self.assertGreater(paired["accuracy_delta"], 0.0)
        self.assertGreater(paired["candidate_wins"], 0)
        lo, hi = wilson_ci(8, 10)
        self.assertLess(lo, 0.8)
        self.assertGreater(hi, 0.8)
        self.assertLess(mcnemar_exact_pvalue(10, 0), 0.01)

        diag = FailureAnalysisEngine(eng)
        profile = diag.analyze(
            "base",
            r_base["records"],
            ood_records=r_base["ood_records"],
            counterfactual_records=r_base["counterfactual_pairs"],
            parent_retention_acc=1.0,
            current_retention_acc=0.85,
        )
        found_modes = {f.failure_mode for f in profile.findings}
        self.assertIn("missing_primitive_knowledge", found_modes)
        self.assertIn("catastrophic_forgetting", found_modes)
        self.assertTrue(all(f.causal_claim_proven is False for f in profile.findings))
        self.assertGreaterEqual(len(profile.hypotheses), 1)

    def test_progressive_expansion_optimizer_migration_and_rollback(self) -> None:
        compiler = ArchitectureCompiler()
        spec = compiler.registry.get_template("vincent-factory-synthetic-tiny")
        parent, _ = compiler.compile(spec, seed=55)
        parent_sha = model_state_digest(parent)
        exp = ProgressiveExpansionEngine(compiler)

        fake_opt = {
            n: {"m": torch.ones_like(p) * 0.1, "v": torch.ones_like(p) * 0.01, "step": 5}
            for n, p in parent.named_parameters()
        }

        # Residual, cognitive, width, and depth expansions all preserve logits & parent immutability
        c_res, r_res, opt_res = exp.expand_residual(parent, name="res0", rank=8, optimizer_state=fake_opt)
        self.assertTrue(r_res["function_preserved"])
        self.assertGreater(r_res["added_parameters"], 0)
        self.assertEqual(len(opt_res), len(fake_opt))

        c_cog, r_cog, _ = exp.expand_cognitive(parent, name="mem0", module_kind="working_memory", module_kwargs={"state_dim": 16})
        self.assertTrue(r_cog["function_preserved"])

        c_wid, r_wid, opt_wid = exp.expand_width_ffn(parent, extra_ffn_dim=16, optimizer_state=fake_opt)
        self.assertTrue(r_wid["function_preserved"])
        self.assertEqual(c_wid.ffn_dim, parent.ffn_dim + 16)
        self.assertEqual(opt_wid["layers.0.gate_proj.weight"]["m"].shape[0], parent.ffn_dim + 16)

        c_dep, r_dep, _ = exp.expand_depth(parent, extra_layers=1, optimizer_state=fake_opt)
        self.assertTrue(r_dep["function_preserved"])
        self.assertEqual(len(c_dep.layers), len(parent.layers) + 1)

        # Rollback verification
        rb_sha = exp.save_rollback_point("c-res", c_res)
        with torch.no_grad():
            next(c_res.parameters()).add_(1.0)
        self.assertNotEqual(model_state_digest(c_res), rb_sha)
        restored = exp.rollback("c-res")
        self.assertEqual(model_state_digest(restored), rb_sha)

        # Utilization & evidence gate
        util = capacity_utilization_diagnostics(parent)
        self.assertGreater(util["layers_measured"], 0)
        ev_ok = expansion_decision(
            utilization=util,
            parent_accuracy=0.5,
            candidate_accuracy=0.8,
            retention_drop=0.0,
            matched_budget=True,
            resource_admitted=True,
        )
        self.assertTrue(ev_ok.recommended)
        ev_bad = expansion_decision(
            utilization=util,
            parent_accuracy=0.5,
            candidate_accuracy=0.8,
            retention_drop=0.15,
            matched_budget=True,
            resource_admitted=True,
        )
        self.assertFalse(ev_bad.recommended)
        exp.verify_parent_immutable(parent, parent_sha)

    def test_knowledge_acquisition_29_dataset_registry_and_streaming(self) -> None:
        ke = KnowledgeAcquisitionEngine()
        audit = ke.audit_registry()
        self.assertEqual(audit["total_registered"], 29)
        self.assertEqual(audit["admitted_for_training"], 0)
        self.assertFalse(audit["auto_admission_performed"])

        # Refuses unverified dataset approval
        with self.assertRaises(ValueError):
            ke.register_dataset(
                DatasetRegistration(
                    repo="unverified/ds",
                    origin="community",
                    domains=("trading",),
                    phases=(1,),
                    status="pending_review",
                    revision=None,
                    license_review="other",
                    provenance_review=None,
                    training_approved=True,
                )
            )

        # Streaming JSONL qualification + deduplication + contamination rejection
        eng = CurriculumEngine(master_seed=123)
        sealed = build_sealed_panel(eng, panel_id="sealed-k", domains=["trading"], split="heldout", per_domain=2, complexities=(1,))
        jsonl = self.tmp_dir / "sample.jsonl"
        rows = [
            {"prompt": "TRADING long qty=2 entry=100 exit=120 fee_per_side=1 funding=0 net_pnl | ANSWER:", "answer": "36"},
            {"prompt": "TRADING long qty=2 entry=100 exit=120 fee_per_side=1 funding=0 net_pnl | ANSWER:", "answer": "36"},  # dup
            {"prompt": sealed.tasks[0].prompt, "answer": sealed.tasks[0].answer, "problem_id": sealed.tasks[0].problem_id},  # contaminated
            {"prompt": "", "answer": ""},  # quality reject
        ]
        jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        res = ke.qualify_stream(
            ke.iter_jsonl_stream(jsonl),
            dataset_name="synthetic-trading-sample",
            version="v1",
            license_id="apache-2.0",
            provenance_verified=True,
            sealed_panels=[sealed],
        )
        self.assertEqual(res["manifest"]["counts"]["accepted"], 1)
        self.assertEqual(res["manifest"]["counts"]["duplicate_rejected"], 1)
        self.assertEqual(res["manifest"]["counts"]["contaminated_rejected"], 1)
        self.assertEqual(res["manifest"]["counts"]["quality_rejected"], 1)

    def test_orchestrator_modes_and_exact_checkpoint_interrupt_resume(self) -> None:
        tok = FactoryCharTokenizer()
        compiler = ArchitectureCompiler()
        spec = ArchitectureSpec(name="ckpt-test", vocab_size=tok.vocab_size, d_model=32, num_heads=4, num_layers=1, ffn_dim=64, max_seq_len=64)
        m1, _ = compiler.compile(spec, seed=33)
        m2 = copy.deepcopy(m1)
        eng = CurriculumEngine(master_seed=33)
        tasks = list(eng.iter_tasks(["logic"], split="train", count=16, complexity=1))
        cfg = TrainingConfig(mode="full", lr=3e-3, steps=8, batch_size=4, max_seq_len=64, seed=33, checkpoint_interval=4)

        ref_rep = FactoryTrainer(m1, tok, cfg).train(tasks)

        journal = FactoryCheckpointJournal(self.tmp_dir / "j", "run-parity-01")
        FactoryTrainer(m2, tok, cfg).train(tasks, journal=journal, stop_after_step=4)
        m3 = copy.deepcopy(m1)
        with torch.no_grad():
            for p in m3.parameters():
                p.zero_()
        resumed_rep = FactoryTrainer(m3, tok, cfg).train(tasks, journal=journal)

        self.assertEqual(resumed_rep["resumed_from_step"], 4)
        self.assertEqual(resumed_rep["final_model_digest"], ref_rep["final_model_digest"])
        self.assertEqual(resumed_rep["final_moment_digest"], ref_rep["final_moment_digest"])
        self.assertEqual(resumed_rep["losses"], ref_rep["losses"])

        # Corrupt checkpoint fails closed
        ckpt_file = self.tmp_dir / "j" / "step-000008.pt"
        ckpt_file.write_bytes(ckpt_file.read_bytes() + b"corrupt")
        with self.assertRaises(ValueError):
            FactoryTrainer(copy.deepcopy(m1), tok, cfg).train(tasks, journal=journal)

    def test_bounded_search_dedup_budget_and_holm_bonferroni(self) -> None:
        budget = ResourceBudget(max_ram_mib=256, max_candidates=4)
        reg = ExperimentRegistry(self.tmp_dir / "reg.jsonl")
        search = BoundedSearchEngine(budget, reg)
        c1 = ExperimentCandidateSpec(candidate_id="c1", label="ok", intervention_kind="control", estimated_ram_mib=64.0)
        c1_dup = ExperimentCandidateSpec(candidate_id="c1-dup", label="dup", intervention_kind="control", estimated_ram_mib=64.0)
        c_big = ExperimentCandidateSpec(candidate_id="c-big", label="too big", intervention_kind="control", lr=1e-2, estimated_ram_mib=512.0)
        admitted, skipped = search.filter_and_deduplicate([c1, c1_dup, c_big])
        self.assertEqual([c.candidate_id for c in admitted], ["c1"])
        self.assertEqual(len(skipped), 2)
        self.assertEqual(holm_bonferroni_adjust([0.01, 0.04, 0.20]), [0.03, 0.08, 0.2])

    def test_cli_subcommands(self) -> None:
        for argv in (
            ["inspect"],
            ["modules"],
            ["audit-datasets"],
            ["curriculum", "--domain", "trading", "--count", "2"],
            ["compile", "--template", "vincent-native-expanded-1p2b"],
        ):
            self.assertEqual(cli_main(argv), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
