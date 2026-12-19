"""Phase 2 adversarial, regression, adapter and superiority tests."""
from __future__ import annotations

import json
import math
import sys
import tempfile
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vincent.cross_system import (  # noqa: E402
    AdapterUnavailable,
    CheckpointState,
    ClaudeAdapter,
    CodexAdapter,
    CrossSystemIntegrator,
    GeminiAdapter,
    IntegrationConfig,
    Mechanism,
    NativeInvariants,
    OptimizerState,
    TensorRecord,
    ValidationFramework,
    adam_next_update,
    load_state,
    save_state,
)
from vincent.cross_system.validation import EvalOutcome, check_disjoint  # noqa: E402


def make_state() -> CheckpointState:
    tensors = {
        "banks.weight": TensorRecord(
            "banks.weight", [2, 2], "float64", [1.0, 2.0, 3.0, 4.0]
        ),
        "head.bias": TensorRecord("head.bias", [2], "float64", [0.1, -0.2]),
    }
    optimizer = OptimizerState(
        step=17,
        learning_rate=0.001,
        exp_avg={"banks.weight": [0.01, 0.02, 0.03, 0.04]},
        exp_avg_sq={"banks.weight": [0.001, 0.002, 0.003, 0.004]},
        rng_state=b"\x01\x02\x03",
        groups=["banks", "head"],
    )
    invariants = NativeInvariants()
    return CheckpointState(
        tensors=tensors,
        optimizer=optimizer,
        native={
            "parameters": invariants.parameters,
            "neural_banks": invariants.neural_banks,
            "expansion_blocks": invariants.expansion_blocks,
            "dataset_registrations": invariants.dataset_registrations,
        },
    )


class CheckpointIntegrityTests(unittest.TestCase):
    def test_roundtrip_verifies_actual_bytes(self):
        state = make_state()
        with tempfile.TemporaryDirectory() as tmp:
            manifest = save_state(state, tmp)
            loaded = load_state(tmp)
            self.assertEqual(loaded.root_digest(), state.root_digest())
            self.assertEqual(manifest["parameter_count"], 6)

    def test_tampered_tensor_detected(self):
        state = make_state()
        manifest = state.manifest()
        state.tensors["banks.weight"].values[0] = 999.0
        problems = state.verify_against_manifest(manifest)
        self.assertTrue(any("tampered" in p for p in problems))

    def test_tampered_optimizer_moments_detected(self):
        state = make_state()
        manifest = state.manifest()
        state.optimizer.exp_avg["banks.weight"][0] = 5.0
        problems = state.verify_against_manifest(manifest)
        self.assertTrue(any("optimizer" in p for p in problems))

    def test_missing_and_extra_tensors_detected(self):
        state = make_state()
        manifest = state.manifest()
        del state.tensors["head.bias"]
        state.tensors["evil"] = TensorRecord("evil", [1], "float64", [0.0])
        problems = state.verify_against_manifest(manifest)
        self.assertTrue(any("tensor set mismatch" in p for p in problems))

    def test_shape_dtype_and_nonfinite_rejected(self):
        with self.assertRaises(ValueError):
            TensorRecord("x", [2, 2], "float64", [1.0]).digest()
        with self.assertRaises(ValueError):
            TensorRecord("x", [1], "float64", [math.nan]).digest()
        with self.assertRaises(ValueError):
            TensorRecord("x", [1], "float16", [1.0]).digest()

    def test_optimizer_moment_length_mismatch(self):
        state = make_state()
        state.optimizer.exp_avg["banks.weight"] = [0.1]
        problems = state.verify_against_manifest(state.manifest())
        self.assertTrue(any("length" in p for p in problems))

    def test_restored_optimizer_reproduces_next_update_bitwise(self):
        params = [1.0, -2.0, 0.5]
        grad = [0.3, -0.1, 0.2]
        avg = [0.01, 0.02, -0.03]
        sq = [0.001, 0.004, 0.002]
        first = adam_next_update(
            params, grad, avg, sq, step=17, learning_rate=0.001
        )
        # Simulate save/restore through JSON (exact float round-trip).
        restored = json.loads(json.dumps(
            {"p": params, "g": grad, "m": avg, "v": sq}
        ))
        second = adam_next_update(
            restored["p"], restored["g"], restored["m"], restored["v"],
            step=17, learning_rate=0.001,
        )
        self.assertEqual(first, second)


class StrictShapeTests(unittest.TestCase):
    def routing_config(self, num_banks=27, native_mode=False):
        cfg = IntegrationConfig().enable(Mechanism.ADAPTIVE_ROUTING)
        cfg.num_banks = num_banks
        cfg.native_mode = native_mode
        cfg.hidden_dim = 3
        cfg.routing_top_k = 1
        cfg.routing_sparse = True
        return cfg

    def test_bank_count_no_native_default_bypass(self):
        # Phase 1 bug: num_banks=27 (default) skipped the count check.
        cfg = self.routing_config(num_banks=27)
        integrator = CrossSystemIntegrator(cfg)
        banks = [lambda h: h, lambda h: h]
        with self.assertRaises(ValueError):
            integrator.forward(
                [[1.0, 2.0, 3.0]],
                gate_logits=[[0.0] * 27],
                banks=banks,
            )

    def test_gate_logits_shape_strict(self):
        cfg = self.routing_config(num_banks=2)
        integrator = CrossSystemIntegrator(cfg)
        banks = [lambda h: h, lambda h: h]
        with self.assertRaises(ValueError):
            integrator.forward(
                [[1.0, 2.0, 3.0]], gate_logits=[[0.0] * 3], banks=banks
            )

    def test_native_mode_pins_27_banks(self):
        cfg = self.routing_config(num_banks=4, native_mode=True)
        codes = {c.code for c in cfg.conflicts() if c.severity == "error"}
        self.assertIn("native_bank_count", codes)

    def test_hidden_dim_must_be_declared_and_exact(self):
        cfg = IntegrationConfig().enable(Mechanism.ADAPTIVE_ROUTING)
        cfg.num_banks = 1
        codes = {c.code for c in cfg.conflicts() if c.severity == "error"}
        self.assertIn("hidden_dim_not_declared", codes)
        cfg.hidden_dim = 4
        integrator = CrossSystemIntegrator(cfg)
        with self.assertRaises(ValueError):
            integrator.forward(
                [[1.0, 2.0, 3.0]],
                gate_logits=[[0.0]],
                banks=[lambda h: h],
            )

    def test_nonfinite_and_ragged_inputs_rejected(self):
        cfg = self.routing_config(num_banks=1)
        integrator = CrossSystemIntegrator(cfg)
        with self.assertRaises(ValueError):
            integrator.forward(
                [[math.inf, 0.0, 0.0]],
                gate_logits=[[0.0]],
                banks=[lambda h: h],
            )
        with self.assertRaises(ValueError):
            integrator.forward(
                [[1.0, 2.0], [1.0]],
                gate_logits=[[0.0], [0.0]],
                banks=[lambda h: h],
            )


class FakeTensor:
    def __init__(self, shape):
        self.shape = shape


class AdapterTests(unittest.TestCase):
    def install(self, name, module):
        previous = sys.modules.get(name)
        sys.modules[name] = module
        self.addCleanup(
            lambda: sys.modules.pop(name, None)
            if previous is None
            else sys.modules.__setitem__(name, previous)
        )

    def test_unavailable_adapter_reports_provenance_no_standin(self):
        # Real modules are not in this tree; binding must fail loudly.
        if "vincent.unified.provenance" in sys.modules:
            self.skipTest("claude modules present in this tree")
        with self.assertRaises(AdapterUnavailable) as ctx:
            ClaudeAdapter.bind()
        self.assertIn("research/vincent-unified-intelligence-20261219", str(ctx.exception))

    def test_claude_adapter_delegates_to_actual_signatures(self):
        calls = []

        class Experience:
            def __init__(self, **kwargs):
                calls.append(("Experience", kwargs))
                self.kwargs = kwargs

            def validate(self):
                calls.append(("validate", None))

        provenance = types.SimpleNamespace(
            Experience=Experience,
            ExperienceStore=lambda root: ("store", root),
        )
        correction = types.SimpleNamespace(
            AnswerCorrector=lambda store, generate, **kw: ("corrector", store, kw)
        )
        curate_mod = types.SimpleNamespace(
            curate=lambda store, *, mode, **kw: ("curate", mode, kw)
        )
        verification = types.SimpleNamespace(
            verify_answer=lambda task, text, mode, *, proposer: (
                "verify", proposer,
            )
        )
        promotion = types.SimpleNamespace(PromotionGate=lambda: "gate")
        for name, module in [
            ("vincent.unified.provenance", provenance),
            ("vincent.unified.correction", correction),
            ("vincent.unified.curate", curate_mod),
            ("vincent.unified.verification", verification),
            ("vincent.unified.promotion", promotion),
        ]:
            self.install(name, module)
        adapter = ClaudeAdapter.bind()
        exp = adapter.to_claude_experience(
            kind="answer", task={"sid": "t1"}, candidate="2", origin="greedy",
            verdict="verified", verifiers=["audit"], strict=True,
            model_lineage="parent",
        )
        self.assertEqual(exp.kwargs["origin"], "model_greedy")
        self.assertEqual(adapter.corrector("store", lambda t: "x")[0], "corrector")
        self.assertEqual(adapter.curate("store", mode="scratch2")[1], "scratch2")
        self.assertEqual(
            adapter.verify_answer(object(), "2", "scratch2", proposer="model"),
            ("verify", "model"),
        )

    def test_codex_adapter_delegates_and_checks_shapes(self):
        calls = []
        fusion = types.SimpleNamespace(
            route_banks=lambda logits, **kw: calls.append(("route", kw)) or "decision",
            dispatch_banks=lambda hidden, banks, decision, **kw: "dispatched",
            fit_ridge_alignment=lambda s, t, ridge: "bridge",
            apply_alignment=lambda h, b: "aligned",
        )
        learning = types.SimpleNamespace(
            project_retention_gradients=lambda p, r, **kw: "projected"
        )
        utilization = types.SimpleNamespace(
            parameter_utilization=lambda *a, **kw: "util"
        )
        for name, module in [
            ("vincent.research.codex_adaptive.fusion", fusion),
            ("vincent.research.codex_adaptive.learning", learning),
            ("vincent.research.codex_adaptive.utilization", utilization),
        ]:
            self.install(name, module)
        cfg = IntegrationConfig().enable(Mechanism.ADAPTIVE_ROUTING)
        cfg.num_banks = 27
        cfg.native_mode = True
        cfg.hidden_dim = 8
        cfg.routing_top_k = 2
        adapter = CodexAdapter.bind(cfg)
        self.assertEqual(adapter.route_banks(FakeTensor((4, 27))), "decision")
        self.assertEqual(calls[0][1]["top_k"], 2)
        with self.assertRaises(ValueError):
            adapter.route_banks(FakeTensor((4, 26)))  # strict native banks
        with self.assertRaises(ValueError):
            adapter.dispatch_banks(FakeTensor((4, 8)), [object()] * 26, "d")

    def test_gemini_adapter_disabled_by_default_and_ack_gate(self):
        class RecursiveAdaptiveConfig:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

        config_mod = types.SimpleNamespace(
            RecursiveAdaptiveConfig=RecursiveAdaptiveConfig
        )
        bridge = types.SimpleNamespace(
            wrap_vincent_model=lambda base, config: ("wrapped", config.kwargs),
            verify_baseline_fallback_and_init_parity=(
                lambda base, config, *, probe_ids=None: "parity"
            ),
        )
        self.install("vincent.recursive_adaptive.config", config_mod)
        self.install("vincent.recursive_adaptive.claude_bridge", bridge)

        cfg = IntegrationConfig()
        cfg.hidden_dim = 8
        adapter = GeminiAdapter.bind(cfg)
        self.assertFalse(adapter.recursive_config().kwargs["enabled"])

        cfg2 = IntegrationConfig().enable(Mechanism.RECURSIVE_REASONING)
        cfg2.hidden_dim = 8
        adapter2 = GeminiAdapter.bind(cfg2)
        with self.assertRaises(ValueError):
            adapter2.recursive_config()  # rejected: needs acknowledgement
        cfg2.experimental_acknowledged = True
        self.assertTrue(adapter2.recursive_config().kwargs["enabled"])


class SuperiorityTests(unittest.TestCase):
    def framework(self):
        baseline = IntegrationConfig()
        baseline.hidden_dim = 8
        baseline.alignment_anchors = 10
        return ValidationFramework(baseline), baseline

    def combined(self, baseline):
        cfg = IntegrationConfig.from_dict(baseline.to_dict())
        cfg.enable(Mechanism.ADAPTIVE_ROUTING)
        return cfg

    def test_beats_baseline_but_not_matched_is_rejected(self):
        framework, baseline = self.framework()

        def evaluate(config, budget, seed):
            if config.any_enabled():
                return EvalOutcome(0.80, 0.80, {"ops": 2000})
            if budget is not None:
                return EvalOutcome(0.81, 0.80, {"ops": int(budget)})
            return EvalOutcome(0.70, 0.80, {"ops": 1000})

        receipt = framework.run_ablation(
            evaluate,
            mechanisms=[Mechanism.ADAPTIVE_ROUTING],
            combined=self.combined(baseline),
        )
        arms = {a.name: a for a in receipt.arms}
        self.assertEqual(arms["combined"].verdict, "rejected")
        self.assertTrue(
            any("compute-matched" in r for r in arms["combined"].reasons)
        )

    def test_compute_matching_failure_rejects(self):
        framework, baseline = self.framework()

        def evaluate(config, budget, seed):
            if config.any_enabled():
                return EvalOutcome(0.90, 0.90, {"ops": 2000})
            # Matched baseline ignores its budget: matching must fail.
            return EvalOutcome(0.70, 0.90, {"ops": 1000})

        receipt = framework.run_ablation(
            evaluate,
            mechanisms=[Mechanism.ADAPTIVE_ROUTING],
            combined=self.combined(baseline),
        )
        arms = {a.name: a for a in receipt.arms}
        self.assertEqual(arms["combined"].verdict, "rejected")
        self.assertTrue(
            any("compute matching failed" in r for r in arms["combined"].reasons)
        )

    def test_winning_mean_but_losing_one_seed_is_not_accepted(self):
        framework, baseline = self.framework()

        def evaluate(config, budget, seed):
            if config.any_enabled():
                acc = 0.95 if seed == 1 else 0.65
                return EvalOutcome(acc, 0.90, {"ops": 2000})
            if budget is not None:
                return EvalOutcome(0.72, 0.90, {"ops": int(budget)})
            return EvalOutcome(0.70, 0.90, {"ops": 1000})

        result = framework.run_multi_seed(
            evaluate,
            combined=self.combined(baseline),
            seeds=[1, 2],
            mechanisms=[Mechanism.ADAPTIVE_ROUTING],
        )
        combined = result["summary"]["combined"]
        self.assertGreater(combined["accuracy_mean"], 0.72)  # wins mean
        self.assertFalse(combined["accepted_all_seeds"])  # loses seed 2

    def test_measured_time_and_ops_recorded(self):
        framework, baseline = self.framework()

        def evaluate(config, budget, seed):
            total = 0
            for i in range(20000):
                total += i
            if config.any_enabled():
                return EvalOutcome(0.90, 0.90, {"ops": 2000, "loop": total % 7})
            if budget is not None:
                return EvalOutcome(0.72, 0.90, {"ops": int(budget)})
            return EvalOutcome(0.70, 0.90, {"ops": 1000})

        receipt = framework.run_ablation(
            evaluate,
            mechanisms=[Mechanism.ADAPTIVE_ROUTING],
            combined=self.combined(baseline),
        )
        for arm in receipt.arms:
            self.assertGreater(arm.wall_seconds, 0)
            self.assertGreaterEqual(arm.cpu_seconds, 0)
            self.assertGreater(arm.total_operations, 0)

    def test_train_eval_leakage_detected(self):
        with self.assertRaises(ValueError):
            check_disjoint({"a", "b"}, {"b", "c"})
        check_disjoint({"a"}, {"b"})  # disjoint passes


if __name__ == "__main__":
    unittest.main()
