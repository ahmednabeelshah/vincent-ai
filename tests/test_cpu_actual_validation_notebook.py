"""Static safety and syntax contract for the private CPU notebook.

This test never imports or executes the Databricks notebook or reads checkpoint data.
"""
from pathlib import Path
import unittest


class ActualCPUValidationNotebookTests(unittest.TestCase):
    def test_notebook_is_syntax_valid_and_private_read_only(self):
        root = Path(__file__).resolve().parents[1]
        path = root / "notebooks/research/cpu_v9b_fold_validation.py"
        source = path.read_text(encoding="utf-8")
        self.assertTrue(source.startswith("# Databricks notebook source\n"))
        compile(source, str(path), "exec")
        for required in (
            "private_v9b_bundle import inventory",
            "restore_streamed",
            "verified_checkpoint",
            "PROMPT_COUNT = 50",
            'audit="all"',
            "fold_bridges=fold",
            "lvpa=lvpa",
            "model_state_unchanged",
            "checkpoint_inventory_unchanged",
            '"optimizer_steps": 0',
            '"checkpoint_writes": 0',
            '"remote_bytes_written": 0',
        ):
            self.assertIn(required, source)
        for forbidden in (
            "dbutils.secrets",
            "DATABRICKS_TOKEN",
            "GITHUB_TOKEN",
            "requests.",
            "urllib.request",
            "socket.",
            "torch.optim",
            "optimizer.step(",
            "save_vincent_checkpoint",
            "write_bytes(",
            "print(",
        ):
            self.assertNotIn(forbidden, source)
        self.assertNotIn("generated_text", source[source.index("dbutils.notebook.exit"):])
        self.assertIn("29 registered datasets remain quarantined", source)


if __name__ == "__main__":
    unittest.main()
