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
            "bridge/private_v9b_bundle.py",
            "inventory = private_bundle.inventory",
            "restore_streamed",
            "verified_checkpoint",
            "PROMPT_COUNT = 50",
            "ENGINE_COMMIT = \"957dec79aaf5c074a188f443831b72f6526f76b5\"",
            'git -C "$ENGINE_DIR" fetch --depth=1 --filter=blob:none',
            "ENGINE_PINS",
            "enter(4)",
            "617_426_443",
            "617_604_400",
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
        self.assertEqual(source.count("dbutils.notebook.exit"), 2)
        self.assertNotIn("generated_text", source[source.rindex("dbutils.notebook.exit"):])
        self.assertIn("29 registered datasets remain quarantined", source)


if __name__ == "__main__":
    unittest.main()
