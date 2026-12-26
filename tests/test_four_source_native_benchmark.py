"""Regression tests for the standalone four-source native benchmark notebook."""
from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from unittest.mock import Mock
from pathlib import Path

from tests.test_four_source_migration import (
    TestStandaloneNotebookRegression,
    _build_mock_fetcher,
    _load_standalone_notebook_module,
)


def _load_benchmark_module():
    nb_path = Path(__file__).resolve().parent.parent / "notebooks" / "research" / "cpu_four_source_native_benchmark_v1.py"
    spec = importlib.util.spec_from_file_location("standalone_native_bench_nb", nb_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestNativeBenchmarkNotebook(unittest.TestCase):
    def test_runtime_identity_and_mcp_visible_failure(self):
        bench = _load_benchmark_module()
        session = Mock()
        for principal in (bench.CPU_RUNNER_UUID, bench.DEDICATED_WRITER_UUID):
            session.sql.return_value.collect.return_value = [{"principal": principal}]
            self.assertEqual(bench.verified_runtime_principal(session), principal)
        session.sql.return_value.collect.return_value = [{"principal": "unapproved"}]
        with self.assertRaises(PermissionError):
            bench.verified_runtime_principal(session)
        receipt = bench.failure_receipt("CANDIDATE_MANIFEST_READ", PermissionError("private detail"), bench.CPU_RUNNER_UUID)
        self.assertEqual(receipt["stopped_reason"], "CANDIDATE_MANIFEST_READ:PermissionError")
        self.assertEqual(receipt["quality_gate"]["failed"], [receipt["stopped_reason"]])
        self.assertEqual(receipt["original_checkpoint_writes"], 0)
        self.assertFalse(receipt["promotion_allowed"])
        self.assertNotIn("private detail", json.dumps(receipt))

    def test_benchmark_preflight_on_migrated_27_slot_56_exp_candidate(self) -> None:
        mig = _load_standalone_notebook_module()
        bench = _load_benchmark_module()
        fixture = TestStandaloneNotebookRegression()

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            parent = base / "parent"
            stage = base / "stage"
            publish = base / "candidate"
            psha, _ = fixture._build_27_slot_56_exp_synthetic_parent(parent)
            fetcher = _build_mock_fetcher(fixture._build_large_mock_hf_repos())

            res = mig.run_migration(
                mode="extract_and_try_publish",
                parent_dir=parent,
                stage_dir=stage,
                publish_dir=publish,
                expected_parent_sha=psha,
                strict_counts=False,
                fetcher=fetcher,
            )
            self.assertEqual(res["status"], "EXTRACTED_AND_PUBLISHED")

            report = bench.run_benchmark(
                parent_dir=parent,
                candidate_dir=publish,
                expected_parent_sha=psha,
                strict_counts=False,
            )
            self.assertEqual(report["status"], "BENCHMARK_PREFLIGHT_VERIFIED")
            self.assertEqual(report["slot_count"], 27)
            self.assertEqual(report["expansion_block_count"], 56)
            self.assertEqual(report["preserved_slots"], 1)
            self.assertEqual(report["replaced_slots"], 26)
            self.assertEqual(report["replaced_q_tensors"], 26)
            self.assertTrue(report["approved_sources_only"])
            self.assertFalse(report["promoted"])
            self.assertFalse(report["intelligence_improvement_claimed"])
            self.assertEqual(report["original_checkpoint_writes"], 0)
            self.assertEqual(report["native_torch_status"], "TORCH_UNAVAILABLE")

            # Fail closed on mutated candidate config
            cfg_path = publish / "config.json"
            bad_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            bad_cfg["peer_ids"] = list(reversed(bad_cfg["peer_ids"]))
            cfg_path.write_text(json.dumps(bad_cfg), encoding="utf-8")
            with self.assertRaises(ValueError):
                bench.run_benchmark(
                    parent_dir=parent,
                    candidate_dir=publish,
                    expected_parent_sha=psha,
                    strict_counts=False,
                )


if __name__ == "__main__":
    unittest.main()
