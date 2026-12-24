"""Static safety and syntax contracts for private actual-checkpoint CPU validation."""
from pathlib import Path
import unittest


class ActualCPUValidationNotebookTests(unittest.TestCase):
    def test_parent_notebook_is_local_private_and_read_only(self):
        root = Path(__file__).resolve().parents[1]
        path = root / "notebooks/research/cpu_v9b_fold_validation.py"
        source = path.read_text(encoding="utf-8")
        self.assertTrue(source.startswith("# Databricks notebook source\n"))
        compile(source, str(path), "exec")
        for required in (
            "actual_checkpoint_fold_child",
            "subprocess.run(",
            "source_binding",
            '"prompt_count": 50',
            '"max_new_tokens": 64',
            "PINS = {",
            '"optimizer_steps": 0',
            '"checkpoint_writes": 0',
            '"remote_bytes_written": 0',
            "quality_claim_allowed",
            "promotion_allowed",
            "stdout=subprocess.DEVNULL",
            "stderr=subprocess.DEVNULL",
        ):
            self.assertIn(required, source)
        for forbidden in (
            "dbutils.secrets",
            "DATABRICKS_TOKEN",
            "GITHUB_TOKEN",
            "requests.",
            "urllib.request",
            "socket.",
            "git fetch",
            "git clone",
            "ENGINE_COMMIT",
            "v9b-engine-",
            "restore_streamed",
            "torch.optim",
            "optimizer.step(",
            "save_vincent_checkpoint",
            "write_bytes(",
            "print(",
        ):
            self.assertNotIn(forbidden, source)
        self.assertEqual(source.count("dbutils.notebook.exit"), 1)
        self.assertNotIn("generated_text", source[source.rindex("dbutils.notebook.exit"):])

    def test_child_uses_established_private_restore_and_no_training(self):
        root = Path(__file__).resolve().parents[1]
        path = root / "experiments/v9b_r3/actual_checkpoint_fold_child.py"
        source = path.read_text(encoding="utf-8")
        compile(source, str(path), "exec")
        for required in (
            "private()",
            "preflight_unified_actual()",
            "restore_expanded_checkpoint(checkpoint_root)",
            "inventory(VOLUME)",
            "exact_batch_greedy",
            'audit="all"',
            "fold_bridges=fold",
            "lvpa=lvpa",
            "617_426_443",
            "model_state_unchanged",
            "checkpoint_inventory_unchanged",
            "BLOCKED_29_QUARANTINED_DATASETS",
        ):
            self.assertIn(required, source)
        for forbidden in (
            "restore_streamed",
            "torch.optim",
            "optimizer.step(",
            "save_vincent_checkpoint",
            "write_bytes(",
            '"generated_text":',
        ):
            self.assertNotIn(forbidden, source)


if __name__ == "__main__":
    unittest.main()
