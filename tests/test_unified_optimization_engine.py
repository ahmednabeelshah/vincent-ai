"""Tests for Vincent AI Unified Hardware Optimization & Intelligence Engine."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vincent.optimization_engine import (
    CHECKLIST_ITEMS,
    EngineConfig,
    ResultCache,
    UnifiedOptimizationEngine,
    build_compatibility_matrix,
    build_master_registry,
    build_source_coverage_audit,
    evaluate_stack_compatibility,
    render_markdown_report,
    validate_registry,
)
from vincent.optimization_engine.kernels import PROBES


class TestUnifiedOptimizationEngine(unittest.TestCase):
    def test_registry_covers_all_50_checklist_items_and_acronyms(self) -> None:
        reg = build_master_registry()
        self.assertEqual(len(CHECKLIST_ITEMS), 50)
        self.assertEqual(reg["mandatory_checklist_covered"], 50)
        self.assertEqual(reg["mandatory_checklist_missing"], [])
        self.assertGreaterEqual(reg["deduplicated_method_count"], 50)
        errors = validate_registry(reg)
        self.assertEqual(errors, [])
        for acr in ("ASODD", "CSTP", "BGSE", "LR-KV-SR", "VGAD", "LVPA", "FPOC", "SGCA"):
            self.assertIn(acr, reg["named_acronyms"])
            self.assertTrue(reg["named_acronyms"][acr]["full_name"])

    def test_source_coverage_audit_flags_blocked_private_repo(self) -> None:
        audit = build_source_coverage_audit()
        self.assertIn("SRC-EXTERNAL-CHECKPOINTS", audit["blocked_or_unavailable_sources"])
        self.assertFalse(audit["complete_local_coverage"])
        self.assertEqual(audit["mandatory_checklist_missing"], [])

    def test_compatibility_matrix_symmetry_and_conflicts(self) -> None:
        reg = build_master_registry()
        compat = build_compatibility_matrix(reg)
        mat = compat["matrix"]
        ids = compat["method_ids"]
        for a in ids:
            self.assertEqual(mat[a][a], "SELF")
            for b in ids:
                self.assertEqual(mat[a][b], mat[b][a])

        chk_bad = evaluate_stack_compatibility(["OPT-001", "OPT-003"], compat)
        self.assertFalse(chk_bad["compatible"])
        self.assertFalse(chk_bad["allow_multiplicative_speedup_estimate"])

        chk_good = evaluate_stack_compatibility(["OPT-001", "OPT-009", "OPT-029", "OPT-033"], compat)
        self.assertTrue(chk_good["compatible"])
        self.assertGreaterEqual(len(chk_good["synergistic_pairs"]), 2)

    def test_all_math_screening_probes_execute(self) -> None:
        for name, fn in PROBES.items():
            out = fn(0)
            self.assertTrue(out["measured"], f"{name} did not report measured=True")
            self.assertIn(out["status"], ("PASS", "FAIL", "INCONCLUSIVE"))
            if name != "probe_ternary_qat_ste":
                self.assertEqual(out["status"], "PASS", f"{name} unexpectedly failed: {out}")

    def test_end_to_end_resumable_engine_stages_a_to_g(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = EngineConfig(cache_dir=tmp, source_digest="test-sha", seed=0)
            engine = UnifiedOptimizationEngine(cfg)
            res1 = engine.run()
            self.assertEqual(res1["completed_stages"], ["A", "B", "C", "D", "E", "F", "G"])
            self.assertGreater(res1["cache_entries"], 50)
            self.assertEqual(res1["stage_results"]["C"]["status"], "BLOCKED_NO_NATIVE_CHECKPOINT")
            self.assertTrue(len(res1["stage_results"]["E"]["promoted_to_stage_f"]) >= 1)

            # Confirm resume reuses cached state without rerunning
            res2 = UnifiedOptimizationEngine(cfg).run()
            self.assertEqual(res2["completed_stages"], res1["completed_stages"])
            self.assertEqual(res2["cache_entries"], res1["cache_entries"])

            report = render_markdown_report(engine.registry, engine.audit, engine.compat, res1)
            self.assertIn("50/50", report)
            self.assertIn("ASODD", report)
            self.assertNotIn("—", report)


if __name__ == "__main__":
    unittest.main()
