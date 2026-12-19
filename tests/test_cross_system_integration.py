"""Cross-system integration contracts: parity, conflicts, ablation, gates.

Runs with plain unittest (no installs) and under pytest.
"""
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vincent.cross_system import (  # noqa: E402
    CheckpointManifest,
    CrossSystemIntegrator,
    Experience,
    ExperienceStore,
    IntegrationConfig,
    Mechanism,
    NativeInvariants,
    PrefixStateCache,
    RecursiveReasoner,
    SelfCorrector,
    ValidationFramework,
    curate,
    fit_ridge_alignment,
    gradient_diagnostics,
    intelligence_per_cpu_second,
    load_shared_baseline,
    mix_with_replay,
    parameter_utilization,
    project_retention_gradient,
    route_banks,
    routing_utilization,
)
from vincent.cross_system.learning import gradient_interference  # noqa: E402
from vincent.cross_system.tensors import alignment_error, matmul  # noqa: E402

HIDDEN = [[1.0, -2.0, 0.5], [0.25, 0.75, -1.5]]


def manifest_data(**overrides):
    invariants = NativeInvariants()
    data = CheckpointManifest(
        baseline_id="parent-fixture",
        native={
            "parameters": invariants.parameters,
            "neural_banks": invariants.neural_banks,
            "expansion_blocks": invariants.expansion_blocks,
            "dataset_registrations": invariants.dataset_registrations,
        },
        optimizer={"step": 17, "state_digest": "abc", "groups": ["banks", "head"]},
    ).to_dict()
    data.update(overrides)
    return data


class ConfigTests(unittest.TestCase):
    def test_all_mechanisms_disabled_by_default(self):
        cfg = IntegrationConfig()
        self.assertFalse(cfg.any_enabled())
        for mechanism in Mechanism:
            self.assertFalse(cfg.is_enabled(mechanism))

    def test_roundtrip_and_digest_stable(self):
        cfg = IntegrationConfig().enable(Mechanism.ADAPTIVE_ROUTING)
        clone = IntegrationConfig.from_dict(cfg.to_dict())
        self.assertEqual(cfg.digest(), clone.digest())
        self.assertTrue(clone.is_enabled(Mechanism.ADAPTIVE_ROUTING))

    def test_unknown_keys_and_mechanisms_rejected(self):
        with self.assertRaises(ValueError):
            IntegrationConfig.from_dict({"nope": 1})
        with self.assertRaises(ValueError):
            IntegrationConfig.from_dict({"enabled": {"telepathy": True}})
        with self.assertRaises(ValueError):
            IntegrationConfig.from_dict({"schema": "other-v9"})

    def test_rejected_strategies_need_acknowledgement(self):
        cfg = IntegrationConfig().enable(Mechanism.RECURSIVE_REASONING)
        codes = [c.code for c in cfg.conflicts() if c.severity == "error"]
        self.assertIn("rejected_strategy_not_acknowledged", codes)
        cfg.experimental_acknowledged = True
        cfg.hidden_dim = 8
        self.assertEqual(
            [c for c in cfg.conflicts() if c.severity == "error"], []
        )

    def test_conflict_detection(self):
        cfg = IntegrationConfig().enable(
            Mechanism.REPRESENTATION_ALIGNMENT, Mechanism.VERIFIED_LEARNING
        )
        cfg.proposer = cfg.verifier = "same"
        codes = {c.code for c in cfg.conflicts()}
        self.assertIn("alignment_without_anchors", codes)
        self.assertIn("proposer_equals_verifier", codes)
        with self.assertRaises(ValueError):
            cfg.require_valid()

    def test_schema_translation_from_source_branches(self):
        gemini = IntegrationConfig.from_gemini_config(
            {"enabled": True, "max_steps": 6, "retention_replay_ratio": 0.25}
        )
        self.assertEqual(gemini.recursive_max_steps, 6)
        self.assertEqual(gemini.replay_share, 0.25)
        self.assertTrue(gemini.is_enabled(Mechanism.ADAPTIVE_COMPUTATION))
        codex = IntegrationConfig.from_codex_kwargs(
            enabled=True, top_k=2, confidence=0.7, sparse=True
        )
        self.assertEqual(codex.routing_top_k, 2)
        self.assertTrue(codex.is_enabled(Mechanism.ADAPTIVE_ROUTING))


class ParityAndRoutingTests(unittest.TestCase):
    def test_disabled_forward_is_bitwise_parity(self):
        integrator = CrossSystemIntegrator()
        report = integrator.forward(HIDDEN)
        self.assertEqual(report.output, HIDDEN)
        self.assertEqual(report.mechanisms_active, [])

    def test_disabled_routing_is_dense(self):
        decision = route_banks([[2.0, 0.0, -1.0]], enabled=False, top_k=1)
        self.assertEqual(decision.selected, [[0, 1, 2]])
        self.assertAlmostEqual(sum(decision.gates[0]), 1.0)

    def test_topk_routing_and_confidence_fallback(self):
        decision = route_banks(
            [[5.0, 0.0, 0.0], [0.1, 0.1, 0.1]],
            enabled=True,
            top_k=1,
            confidence=0.9,
        )
        self.assertEqual(decision.selected[0], [0])
        self.assertTrue(decision.fallback[1])  # uncertain row routes densely
        util = routing_utilization(decision, sparse=True)
        self.assertEqual(util["executed_bank_rows"], 1 + 3)
        self.assertEqual(util["fallback_rows"], 1)

    def test_shape_mismatch_is_hard_error(self):
        integrator = CrossSystemIntegrator()
        integrator.forward(HIDDEN)
        with self.assertRaises(ValueError):
            integrator.forward([[1.0, 2.0]])


class AlignmentTests(unittest.TestCase):
    def test_ridge_bridge_recovers_mixing(self):
        rng = random.Random(7)
        target = [[rng.gauss(0, 1) for _ in range(3)] for _ in range(80)]
        mix = [[1.0, 0.5, 0.0], [0.5, 1.0, 0.25], [0.0, 0.25, 1.0]]
        source = matmul(target, mix)
        bridge = fit_ridge_alignment(source, target, ridge=0.001)
        self.assertLess(alignment_error(bridge, source, target), 0.01)
        self.assertEqual(bridge.coefficient_count(), 3 * 3 + 3)

    def test_alignment_requires_bridge_and_anchors(self):
        cfg = IntegrationConfig().enable(Mechanism.REPRESENTATION_ALIGNMENT)
        cfg.alignment_anchors = 10
        cfg.hidden_dim = 3
        with self.assertRaises(ValueError):
            CrossSystemIntegrator(cfg)


class LearningTests(unittest.TestCase):
    def test_verified_only_trainable_and_quarantine(self):
        store = ExperienceStore()
        good = Experience(
            task_id="t1", family="arith", level=1, prompt="1+1", response="2",
            origin="model", proposer="model", verifier="audit", verified=True,
        )
        bad = Experience(
            task_id="t2", family="arith", level=1, prompt="2+2", response="5",
            origin="model", proposer="model", verifier="audit", verified=False,
        )
        store.record(good)
        store.record(bad)
        self.assertEqual(store.stats(), {"verified": 1, "quarantined": 1})
        examples = curate(store, blocked_task_ids={"t1"})
        self.assertEqual(examples, [])  # decontamination gate removes it

    def test_self_correction_loop_and_gold_fallback(self):
        store = ExperienceStore()
        corrector = SelfCorrector(
            store,
            generate=lambda prompt, attempt: "wrong" if attempt < 2 else "right",
            verify=lambda prompt, response: response == "right",
            max_attempts=3,
        )
        outcome = corrector.run(task_id="t", family="f", level=1, prompt="p")
        self.assertEqual(outcome.solved_by, "resample")
        self.assertEqual(store.stats()["verified"], 1)
        self.assertEqual(store.stats()["quarantined"], 2)

        store2 = ExperienceStore()
        gold = SelfCorrector(
            store2,
            generate=lambda prompt, attempt: "wrong",
            verify=lambda prompt, response: response == "gold",
            gold=lambda prompt: "gold",
            max_attempts=2,
        )
        self.assertEqual(
            gold.run(task_id="t", family="f", level=1, prompt="p").solved_by,
            "gold",
        )

    def test_replay_mix_share(self):
        store = ExperienceStore()
        for i in range(10):
            store.record(
                Experience(
                    task_id=f"t{i}", family="f", level=1, prompt="p",
                    response="r", origin="model", proposer="m",
                    verifier="a", verified=True,
                )
            )
        examples = curate(store)
        mixed = mix_with_replay(examples, examples, 10, 0.3, random.Random(0))
        self.assertEqual(len(mixed), 10)

    def test_gradient_interference_and_projection(self):
        primary = [1.0, 0.0]
        retention = [-1.0, 0.0]
        diag = gradient_interference(primary, retention)
        self.assertTrue(diag["conflicts"])
        self.assertEqual(
            project_retention_gradient(primary, retention, enabled=False), primary
        )
        projected = project_retention_gradient(primary, retention, enabled=True)
        self.assertAlmostEqual(projected[0], 0.0)


class ReasoningTests(unittest.TestCase):
    def test_disabled_reasoner_exact_passthrough(self):
        reasoner = RecursiveReasoner(lambda s, a, step: [[9.0]], enabled=False)
        out, telemetry = reasoner.run(HIDDEN)
        self.assertEqual(out, HIDDEN)
        self.assertEqual(telemetry.steps_executed, 0)

    def test_bounded_steps_and_verifier_veto(self):
        with self.assertRaises(ValueError):
            RecursiveReasoner(lambda s, a, step: s, enabled=True, max_steps=9)
        reasoner = RecursiveReasoner(
            lambda s, a, step: [[v * 0.5 for v in row] for row in s],
            enabled=True,
            adaptive=True,
            max_steps=4,
        )
        _, telemetry = reasoner.run(HIDDEN, verifier_ok=lambda state: False)
        self.assertEqual(telemetry.steps_executed, 4)  # veto forces continuation
        self.assertIn("verifier_veto", telemetry.halting_reasons)

    def test_prefix_cache_invalidation_by_weights_version(self):
        cache = PrefixStateCache()
        cache.put(1, [1, 2, 3], HIDDEN)
        self.assertEqual(cache.get(1, [1, 2, 3]), HIDDEN)
        self.assertIsNone(cache.get(2, [1, 2, 3]))


class CheckpointTests(unittest.TestCase):
    def test_shared_baseline_validation_and_overlay_preserves_optimizer(self):
        manifest = load_shared_baseline(manifest_data())
        overlaid = manifest.with_overlay({"kind": "alignment", "coefficients": 12})
        self.assertEqual(overlaid.optimizer, manifest.optimizer)
        self.assertEqual(overlaid.baseline_id, manifest.baseline_id)
        self.assertIsNone(manifest.overlay)  # parent manifest untouched

    def test_invariant_mismatch_rejected(self):
        data = manifest_data()
        data["native"] = dict(data["native"], parameters=123)
        with self.assertRaises(ValueError):
            load_shared_baseline(data)
        data = manifest_data()
        data["native"] = dict(data["native"], neural_banks=26)
        with self.assertRaises(ValueError):
            load_shared_baseline(data)


class ValidationTests(unittest.TestCase):
    def test_ablation_compute_matched_and_regression_rejection(self):
        from vincent.cross_system.validation import EvalOutcome

        def evaluate(config, budget, seed):
            if config.is_enabled(Mechanism.RECURSIVE_REASONING):
                return EvalOutcome(0.40, 0.40, {"ops": 2000})
            if config.any_enabled():
                return EvalOutcome(0.80, 0.80, {"ops": 1200})
            if budget is not None:
                # Compute-matched baseline consumes its exact budget.
                return EvalOutcome(0.75, 0.75, {"ops": int(budget)})
            return EvalOutcome(0.70, 0.75, {"ops": 1000})

        baseline = IntegrationConfig()
        baseline.hidden_dim = 8
        baseline.alignment_anchors = 10
        combined = IntegrationConfig.from_dict(baseline.to_dict())
        combined.enable(Mechanism.ADAPTIVE_ROUTING)
        framework = ValidationFramework(baseline, baseline_digest="digest")
        receipt = framework.run_ablation(evaluate, combined=combined)
        arms = {arm.name: arm for arm in receipt.arms}
        self.assertEqual(arms["baseline"].verdict, "baseline")
        self.assertEqual(arms["only_recursive_reasoning"].verdict, "rejected")
        self.assertNotIn("only_adaptive_computation", arms)
        self.assertEqual(arms["recursive_plus_adaptive_computation"].verdict, "rejected")
        self.assertTrue(arms["only_recursive_reasoning"].rejection_reasons)
        self.assertIn("compute_matched_baseline", arms)
        self.assertGreaterEqual(
            arms["compute_matched_baseline"].compute_units,
            arms["combined"].compute_units - 1e-9,
        )
        payload = receipt.to_dict()
        self.assertFalse(payload["claims"]["actual_617m_intelligence_improvement"])

    def test_diagnostics(self):
        util = parameter_utilization({"a": [1.0, 0.0], "b": [2.0]})
        self.assertEqual(util["total_parameters"], 3)
        self.assertAlmostEqual(util["nonzero_fraction"], 2 / 3)
        ipc = intelligence_per_cpu_second(
            accuracy=0.8, baseline_accuracy=0.7, cpu_seconds=2.0
        )
        self.assertAlmostEqual(ipc["gain_per_cpu_second"], 0.05)
        diag = gradient_diagnostics({"x": [1.0, 0.0], "y": [-1.0, 0.0]})
        self.assertTrue(diag["x__vs__y"]["conflicts"])


class CombinedPipelineTests(unittest.TestCase):
    def test_combined_forward_all_mechanisms(self):
        rng = random.Random(3)
        target = [[rng.gauss(0, 1) for _ in range(3)] for _ in range(60)]
        bridge = fit_ridge_alignment(target, target, ridge=0.001)
        cfg = IntegrationConfig()
        cfg.enable(
            Mechanism.ADAPTIVE_ROUTING,
            Mechanism.REPRESENTATION_ALIGNMENT,
            Mechanism.RECURSIVE_REASONING,
            Mechanism.ADAPTIVE_COMPUTATION,
        )
        cfg.experimental_acknowledged = True
        cfg.num_banks = 2
        cfg.routing_top_k = 1
        cfg.routing_sparse = True
        cfg.alignment_anchors = 60
        cfg.hidden_dim = len(HIDDEN[0])
        integrator = CrossSystemIntegrator(
            cfg,
            alignment_bridge=bridge,
            refine_fn=lambda s, a, step: [[v * 0.9 for v in row] for row in s],
        )
        banks = [
            lambda hidden: [[v * 2 for v in row] for row in hidden],
            lambda hidden: [[v * 0.5 for v in row] for row in hidden],
        ]
        report = integrator.forward(
            HIDDEN, gate_logits=[[3.0, 0.0], [0.0, 3.0]], banks=banks
        )
        self.assertEqual(len(report.output), 2)
        self.assertIn("adaptive_routing", report.mechanisms_active)
        self.assertIn("recursive_reasoning", report.mechanisms_active)
        self.assertIsNotNone(report.telemetry)


if __name__ == "__main__":
    unittest.main()
