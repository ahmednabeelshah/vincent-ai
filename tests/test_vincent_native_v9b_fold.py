"""Static and pure-function tests for resumable native H-007 CPU folding."""
from __future__ import annotations

from pathlib import Path
import unittest

from scripts.vincent_native_v9b_fold import (
    _candidate_gate,
    _new_progress,
    _validate_progress,
)


class NativeFoldStageTests(unittest.TestCase):
    def test_stage_is_bounded_and_contains_no_checkpoint_or_network_writer(self):
        root = Path(__file__).resolve().parents[1]
        source = (root / "scripts/vincent_native_v9b_fold.py").read_text(encoding="utf-8")
        compile(source, "scripts/vincent_native_v9b_fold.py", "exec")
        self.assertIn('PROMPT_COUNT = 50', source)
        self.assertIn('CHUNK_SIZE = 5', source)
        self.assertIn('MAX_NEW_TOKENS = 64', source)
        self.assertIn('audit="all"', source)
        self.assertIn('install=False', source)
        self.assertIn('model_state_unchanged', source)
        self.assertIn('checkpoint_writes', source)
        self.assertIn('save_progress(progress, progress_sha)', source)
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

    def test_partial_progress_requires_exact_source_panel_and_cursor(self):
        digest = "a" * 64
        progress = _new_progress(
            panel_sha256=digest, script_sha256=digest,
            fold_sha256=digest, driver_sha256=digest, parent_run_id="12345",
        )
        progress.update(
            completed_count=5,
            resume_cursor=5,
            resume_attempts=1,
            chunks=[{"start": 0, "count": 5}],
        )
        self.assertTrue(_validate_progress(
            progress, panel_sha256=digest, script_sha256=digest, fold_sha256=digest, driver_sha256=digest
        ))
        self.assertFalse(_validate_progress(
            progress, panel_sha256=digest, script_sha256=digest, fold_sha256="b" * 64, driver_sha256=digest
        ))
        invalid = dict(progress, resume_cursor=6)
        self.assertFalse(_validate_progress(
            invalid, panel_sha256=digest, script_sha256=digest, fold_sha256=digest, driver_sha256=digest
        ))
        invalid = dict(progress, checkpoint_writes=1)
        self.assertFalse(_validate_progress(
            invalid, panel_sha256=digest, script_sha256=digest, fold_sha256=digest
        ))

    def test_candidate_gate_requires_parity_accuracy_and_1_5x_gain(self):
        candidate = {
            "greedy_token_agreement": 1.0,
            "token_positions_agreement": 1.0,
            "accuracy": {"tested": 50, "exact": 7},
            "fallback_count": 0,
            "max_absolute_logit_error": 1e-5,
            "max_relative_logit_error": 1e-5,
            "kl_divergence_mean": 1e-6,
            "total_variation_mean": 1e-5,
        }
        baseline = {"tested": 50, "exact": 7}
        self.assertTrue(_candidate_gate(candidate, baseline, speedup=1.5))
        self.assertFalse(_candidate_gate(candidate, baseline, speedup=1.49))
        self.assertFalse(_candidate_gate(dict(candidate, greedy_token_agreement=0.98), baseline, speedup=2.0))
        self.assertFalse(_candidate_gate(dict(candidate, accuracy={"tested": 50, "exact": 6}), baseline, speedup=2.0))


if __name__ == "__main__":
    unittest.main()
