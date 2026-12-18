"""Public integration regression; does not repeat the previous five-seed campaign."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from vincent.factory import ArchitectureCompiler, CurriculumEngine, model_state_digest
from vincent.factory.orchestrator import UnifiedTrainingOrchestrator, TrainingConfig
from vincent.vri import AlgorithmSynthesisEngine, ArchitectureInventionEngine, ArchGraphSpec, ArchNodeSpec
from vincent.scientist.integrated_cycle import CompleteContextCodec, run_three_phase_cycle


class ThreePhaseTests(unittest.TestCase):
    def test_source_and_resource_guard_survive_antithetic_opt_in(self):
        engine = ArchitectureInventionEngine()
        synth = AlgorithmSynthesisEngine(engine)
        graph = ArchGraphSpec("simple", "simple", 48, (ArchNodeSpec("n","linear_bottleneck",16,("INPUT",)),), "n")
        bundle = synth.synthesize_and_validate(graph, use_antithetic_wrapper=True, enforce_non_degenerate_math=True)
        self.assertTrue(bundle.validation.passed)
        self.assertTrue(bundle.validation.antithetic_wrapped)
        self.assertEqual(bundle.validation.max_abs_step0_diff, 0.0)
        self.assertLessEqual(abs(bundle.validation.control_parameter_count-bundle.validation.parameter_count//2), 2*graph.d_model)
        with patch.object(engine, "compile_module", side_effect=AssertionError("allocation forbidden")):
            blocked = synth.synthesize_and_validate(graph, use_antithetic_wrapper=True,
                                                   max_candidate_params=bundle.validation.parameter_count-1)
            self.assertIn("preallocation_resource_budget_exceeded", blocked.validation.rejection_reasons)
            altered = synth.synthesize_and_validate(graph, use_antithetic_wrapper=True,
                                                   custom_source_override="def benign(): return 0")
            self.assertIn("source_not_compiler_output", altered.validation.rejection_reasons)
    def test_complete_context_fail_closed(self):
        codec = CompleteContextCodec()
        good = SimpleNamespace(prompt="2+2=", answer="4", trace="2+2=4")
        x, y = codec.encode_task(good, max_seq_len=96, include_trace=True)
        self.assertEqual(x[-1],codec.EOS_ID)
        self.assertEqual(y[-1],codec.EOS_ID)
        with self.assertRaises(ValueError):
            codec.encode_task(SimpleNamespace(prompt="a"*100,answer="1",trace="ok"),max_seq_len=96)
        with self.assertRaises(ValueError):
            codec.encode_task(SimpleNamespace(prompt="a",answer="1",trace="x"*100),max_seq_len=96,include_trace=True)
    def test_integrated_cycle_real_training_and_fresh_public_screen(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            receipt = run_three_phase_cycle(root)
            self.assertTrue(receipt["cycle_complete"])
            self.assertTrue(receipt["all_arms_trained"])
            self.assertTrue(receipt["phase1"]["reference_unchanged_all_arms"])
            self.assertTrue(receipt["parent_immutable_verified"])
            self.assertFalse(receipt["phase3"]["scientific_admission"])
            self.assertFalse(receipt["phase3"]["feedback_to_development"])
            self.assertFalse(receipt["auto_promoted"])
            self.assertFalse(receipt["actual_617m_training"])
            self.assertEqual(len(receipt["phase2"]["arms"]),5)
            self.assertEqual(len(receipt["phase3"]["comparisons"]),5)
            self.assertEqual(json.loads((root/"cycle_receipt.json").read_text()), json.loads(json.dumps(receipt)))
            print("THREE_PHASE_RECEIPT",json.dumps(receipt, sort_keys=True, allow_nan=False),flush=True)
            with self.assertRaisesRegex(ValueError,"duplicate completed cycle"):
                run_three_phase_cycle(root)


if __name__ == "__main__":
    unittest.main()
