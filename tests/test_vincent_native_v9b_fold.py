"""Static and pure-function tests for resumable native H-007 CPU folding."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from scripts.vincent_native_v9b_fold import (
    _candidate_gate,
    _fold_source_digest,
    _new_progress,
    _validate_progress,
)


class NativeFoldStageTests(unittest.TestCase):
    def test_stage_is_bounded_private_and_integrated_into_existing_controller(self):
        root = Path(__file__).resolve().parents[1]
        source = (root / "scripts/vincent_native_v9b_fold.py").read_text(encoding="utf-8")
        compile(source, "scripts/vincent_native_v9b_fold.py", "exec")
        self.assertIn("PROMPT_COUNT = 50", source)
        self.assertIn("CHUNK_SIZE = 5", source)
        self.assertIn("MAX_NEW_TOKENS = 64", source)
        self.assertIn('audit="all"', source)
        self.assertIn("install=False", source)
        self.assertIn("model_state_unchanged", source)
        self.assertIn("checkpoint_writes", source)
        self.assertIn("save_progress(progress, progress_sha)", source)
        self.assertIn("cpu_inference_bench.py", source)
        self.assertIn("local_access.py", source)
        self.assertNotIn('"generated_text":', source)
        self.assertNotIn('"generated_ids":', source)
        for forbidden in (
            "dbutils.secrets",
            "GITHUB_TOKEN",
            "requests.",
            "urllib.request",
            "save_vincent_checkpoint",
            "optimizer.step(",
            "write_bytes(",
        ):
            self.assertNotIn(forbidden, source)

        runner = (root / "scripts/vincent_native_v9b.py").read_text(encoding="utf-8")
        continuation = (root / "scripts/vincent_native_v9b_continuation.py").read_text(encoding="utf-8")
        self.assertIn('["H-003", "H-004", "H-006", "H-007"]', runner)
        self.assertIn("run_h007(", runner)
        self.assertIn('STAGES = ("H-003", "H-004", "H-006", "H-007")', continuation)
        self.assertIn(
            'LEGACY_H003_SCRIPT_SHA256 = "f610bcddce61e196dea6e3ca8edaadf72458210d7e74c55f8562967d4be15668"',
            runner,
        )
        self.assertIn(
            'LEGACY_HYP_SCRIPT_SHA256 = "ca2f9d0749f848c21032c01783dc89f8a7729ae0c4cded151e9c8bc2e7e998fd"',
            runner,
        )
        self.assertIn('paths.append(here.with_name("vincent_native_v9b_fold.py"))', runner)
        self.assertIn('paths.append(Path(bridge_dir) / "local_access.py")', runner)

        native_workflow = (root / ".github/workflows/vincent-native-v9b-cpu.yml").read_text(encoding="utf-8")
        synthetic_workflow = (root / ".github/workflows/vincent-native-cpu-fold-contracts.yml").read_text(encoding="utf-8")
        self.assertIn("workflow_run:", native_workflow)
        self.assertIn("branches: [main]", native_workflow)
        self.assertNotIn("schedule:", synthetic_workflow)
        self.assertNotIn("GITHUB_TOKEN", synthetic_workflow)

    def test_partial_progress_requires_exact_source_panel_driver_and_cursor(self):
        digest = "a" * 64
        progress = _new_progress(
            panel_sha256=digest,
            script_sha256=digest,
            fold_sha256=digest,
            driver_sha256=digest,
            parent_run_id="12345",
        )
        progress.update(
            completed_count=5,
            resume_cursor=5,
            resume_attempts=1,
            chunks=[{"start": 0, "count": 5, "baseline": {}, "unfolded": {}, "folded": {}, "lvpa": {}}],
        )
        self.assertTrue(_validate_progress(
            progress,
            panel_sha256=digest,
            script_sha256=digest,
            fold_sha256=digest,
            driver_sha256=digest,
        ))
        self.assertFalse(_validate_progress(
            progress,
            panel_sha256=digest,
            script_sha256=digest,
            fold_sha256="b" * 64,
            driver_sha256=digest,
        ))
        self.assertFalse(_validate_progress(
            progress,
            panel_sha256=digest,
            script_sha256=digest,
            fold_sha256=digest,
            driver_sha256="b" * 64,
        ))
        invalid = dict(progress, resume_cursor=6)
        self.assertFalse(_validate_progress(
            invalid,
            panel_sha256=digest,
            script_sha256=digest,
            fold_sha256=digest,
            driver_sha256=digest,
        ))
        invalid = dict(progress, checkpoint_writes=1)
        self.assertFalse(_validate_progress(
            invalid,
            panel_sha256=digest,
            script_sha256=digest,
            fold_sha256=digest,
            driver_sha256=digest,
        ))

        complete_chunks = [
            {"start": i * 5, "count": 5, "baseline": {}, "unfolded": {}, "folded": {}, "lvpa": {}}
            for i in range(10)
        ]
        completed = dict(
            progress,
            status="COMPLETED",
            completed_count=50,
            resume_cursor=50,
            chunks=complete_chunks,
            final_result={
                "stage": "H-007",
                "tested": 50,
                "model_state_unchanged": True,
                "checkpoint_writes": 0,
                "fold_source_sha256": digest,
                "fold_driver_sha256": digest,
            },
        )
        self.assertTrue(_validate_progress(
            completed,
            panel_sha256=digest,
            script_sha256=digest,
            fold_sha256=digest,
            driver_sha256=digest,
        ))
        invalid_completed = dict(completed, final_result=dict(
            completed["final_result"], fold_driver_sha256="b" * 64
        ))
        self.assertFalse(_validate_progress(
            invalid_completed,
            panel_sha256=digest,
            script_sha256=digest,
            fold_sha256=digest,
            driver_sha256=digest,
        ))
        mutated_terminal = dict(completed, final_result=dict(
            completed["final_result"],
            status="REJECTED_MODEL_MUTATION",
            model_state_unchanged=False,
        ))
        self.assertTrue(_validate_progress(
            mutated_terminal,
            panel_sha256=digest,
            script_sha256=digest,
            fold_sha256=digest,
            driver_sha256=digest,
        ))

    def test_fold_source_digest_binds_all_inference_dependencies(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            engine = root / "engine"
            bridge = root / "bridge"
            files = (
                engine / "experiments/v9b_r3/cpu_inference_acceleration.py",
                engine / "experiments/v9b_r3/cpu_inference_bench.py",
                engine / "vincent/neural_fusion/bridge_fold.py",
                bridge / "local_access.py",
            )
            for index, path in enumerate(files):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(f"synthetic-{index}".encode("ascii"))
            first = _fold_source_digest(engine, bridge)
            self.assertEqual(len(first), 64)
            files[1].write_bytes(b"changed synthetic benchmark source")
            second = _fold_source_digest(engine, bridge)
            self.assertNotEqual(first, second)
            files[3].unlink()
            with self.assertRaises(ValueError):
                _fold_source_digest(engine, bridge)

    def test_candidate_gate_requires_parity_accuracy_and_1_5x_gain(self):
        candidate = {
            "greedy_token_agreement": 1.0,
            "token_positions_agreement": 1.0,
            "accuracy": {"tested": 50, "exact": 7},
            "fallback_count": 0,
            "max_absolute_logit_error": 1e-5,
            "max_relative_logit_error": 1e-5,
            "relative_l2_logit_error": 1e-5,
            "kl_divergence_mean": 1e-6,
            "total_variation_mean": 1e-5,
        }
        baseline = {"tested": 50, "exact": 7}
        self.assertTrue(_candidate_gate(candidate, baseline, speedup=1.5, existing_speedup=1.0))
        self.assertFalse(_candidate_gate(candidate, baseline, speedup=1.49, existing_speedup=1.0))
        self.assertFalse(_candidate_gate(dict(candidate, greedy_token_agreement=0.98), baseline, speedup=2.0, existing_speedup=1.2))
        self.assertFalse(_candidate_gate(dict(candidate, accuracy={"tested": 50, "exact": 6}), baseline, speedup=2.0, existing_speedup=1.2))
        self.assertFalse(_candidate_gate(dict(candidate, relative_l2_logit_error=1e-2), baseline, speedup=2.0, existing_speedup=1.2))
        self.assertFalse(_candidate_gate(candidate, baseline, speedup=2.0, existing_speedup=0.99))
        self.assertFalse(_candidate_gate(dict(candidate, max_absolute_logit_error=float("nan")), baseline, speedup=2.0, existing_speedup=1.2))


if __name__ == "__main__":
    unittest.main()
