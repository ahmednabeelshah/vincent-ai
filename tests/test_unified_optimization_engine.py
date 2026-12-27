"""Tests for Vincent AI Unified Hardware Optimization & Intelligence Engine."""

from __future__ import annotations

import hashlib
import json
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
    verify_checkpoint_inventory,
)
from vincent.optimization_engine.kernels import PROBES


def _create_fake_checkpoint(root: Path, payload: bytes = b"fake-shard-bytes") -> Path:
    shard = root / "model-00001.safetensors"
    shard.write_bytes(payload)
    manifest = {
        "files": {
            "model-00001.safetensors": {
                "sha256": hashlib.sha256(payload).hexdigest(),
                "size": len(payload),
            }
        }
    }
    (root / "VINCent_COMPLETE.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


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
            self.assertEqual(res1["stage_results"]["F"]["status"], "BLOCKED_NO_NATIVE_CHECKPOINT")
            self.assertFalse(res1["stage_results"]["C"]["actual_model"])
            self.assertFalse(res1["stage_results"]["F"]["actual_model"])
            self.assertTrue(len(res1["stage_results"]["E"]["promoted_to_stage_f"]) >= 1)

            res2 = UnifiedOptimizationEngine(cfg).run()
            self.assertEqual(res2["completed_stages"], res1["completed_stages"])
            self.assertEqual(res2["cache_entries"], res1["cache_entries"])

            report = render_markdown_report(engine.registry, engine.audit, engine.compat, res1)
            self.assertIn("50/50", report)
            self.assertIn("ASODD", report)
            self.assertNotIn("—", report)

    def test_checkpoint_verification_safeguards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = _create_fake_checkpoint(Path(tmp))
            ok = verify_checkpoint_inventory(ckpt)
            self.assertTrue(ok["ok"])
            self.assertEqual(ok["file_count"], 1)

            # Corrupt shard bytes -> SHA mismatch
            (ckpt / "model-00001.safetensors").write_bytes(b"corrupted!")
            bad = verify_checkpoint_inventory(ckpt)
            self.assertFalse(bad["ok"])
            self.assertEqual(bad["reason"], "INVENTORY_VERIFICATION_FAILED")

            # Missing shard
            (ckpt / "model-00001.safetensors").unlink()
            missing = verify_checkpoint_inventory(ckpt)
            self.assertFalse(missing["ok"])

            # Path traversal rejected
            (ckpt / "VINCent_COMPLETE.json").write_text(
                json.dumps({"files": {"../escape.bin": {"sha256": "0" * 64}}}), encoding="utf-8"
            )
            esc = verify_checkpoint_inventory(ckpt)
            self.assertFalse(esc["ok"])
            self.assertIn("UNSAFE_PATH:../escape.bin", esc["errors"])

    def test_stage_c_and_f_fail_closed_without_executor(self) -> None:
        with tempfile.TemporaryDirectory() as ckpt_tmp, tempfile.TemporaryDirectory() as cache_tmp:
            _create_fake_checkpoint(Path(ckpt_tmp))
            cfg = EngineConfig(
                cache_dir=cache_tmp,
                source_digest="test-sha",
                native_checkpoint_dir=ckpt_tmp,
                require_native_deps=False,
            )
            res = UnifiedOptimizationEngine(cfg).run()
            self.assertEqual(res["stage_results"]["C"]["status"], "BLOCKED_NO_NATIVE_EXECUTOR")
            self.assertFalse(res["stage_results"]["C"]["measured"])
            self.assertTrue(res["stage_results"]["C"]["parent_unchanged"])
            self.assertEqual(res["stage_results"]["F"]["status"], "BLOCKED_NO_NATIVE_EXECUTOR")
            self.assertFalse(res["stage_results"]["F"]["measured"])

    def test_stage_c_and_f_real_callbacks_five_seed_and_resume(self) -> None:
        with tempfile.TemporaryDirectory() as ckpt_tmp, tempfile.TemporaryDirectory() as cache_tmp:
            _create_fake_checkpoint(Path(ckpt_tmp))
            c_calls = {"n": 0}
            f_calls = {"n": 0}

            def fake_method_runner(mid: str, ckpt: Path, seed: int) -> dict:
                c_calls["n"] += 1
                self.assertTrue((ckpt / "VINCent_COMPLETE.json").is_file())
                return {"actual_model": True, "measured": True, "s_per_step": 10.0}

            def fake_stack_runner(methods: list[str], ckpt: Path, seed: int, is_control: bool) -> dict:
                f_calls["n"] += 1
                if is_control:
                    return {"actual_model": True, "measured": True, "eval_ce": 3.5, "ret_ce": 1.0, "s_per_step": 20.0}
                return {"actual_model": True, "measured": True, "eval_ce": 3.2, "ret_ce": 1.02, "s_per_step": 12.0}

            cfg = EngineConfig(
                cache_dir=cache_tmp,
                source_digest="test-sha",
                native_checkpoint_dir=ckpt_tmp,
                require_native_deps=False,
                retention_eps=0.05,
            )
            res1 = UnifiedOptimizationEngine(cfg, method_runner=fake_method_runner, stack_runner=fake_stack_runner).run()
            self.assertEqual(res1["stage_results"]["C"]["status"], "COMPLETED")
            self.assertTrue(res1["stage_results"]["C"]["parent_unchanged"])
            self.assertEqual(res1["stage_results"]["F"]["status"], "COMPLETED")
            self.assertTrue(res1["stage_results"]["F"]["parent_unchanged"])
            self.assertFalse(res1["stage_results"]["F"]["promotion_allowed"])
            for sid, rep in res1["stage_results"]["F"]["stack_reports"].items():
                self.assertEqual(rep["seeds_completed"], 5, f"{sid} did not complete 5 seeds")
                self.assertTrue(rep["retention_gate_passed_all_5_seeds"])

            # Re-run Stage F with fresh state but existing cache entries -> zero duplicate runner calls
            calls_before = f_calls["n"]
            state = ResultCache(cache_tmp).load_state()
            state["completed_stages"] = [s for s in state["completed_stages"] if s != "F"]
            ResultCache(cache_tmp).save_state(state)
            res2 = UnifiedOptimizationEngine(cfg, method_runner=fake_method_runner, stack_runner=fake_stack_runner).run()
            self.assertEqual(f_calls["n"], calls_before)
            for rep in res2["stage_results"]["F"]["stack_reports"].values():
                self.assertEqual(rep["cache_hits"], 5)

    def test_stage_c_detects_checkpoint_mutation(self) -> None:
        with tempfile.TemporaryDirectory() as ckpt_tmp, tempfile.TemporaryDirectory() as cache_tmp:
            _create_fake_checkpoint(Path(ckpt_tmp))

            def mutating_runner(mid: str, ckpt: Path, seed: int) -> dict:
                (ckpt / "model-00001.safetensors").write_bytes(b"TAMPERED")
                return {"actual_model": True, "measured": True}

            cfg = EngineConfig(
                cache_dir=cache_tmp,
                source_digest="test-sha",
                native_checkpoint_dir=ckpt_tmp,
                require_native_deps=False,
                stages=["C"],
            )
            res = UnifiedOptimizationEngine(cfg, method_runner=mutating_runner).run()
            self.assertEqual(res["stage_results"]["C"]["status"], "CHECKPOINT_MUTATION_DETECTED")
            self.assertFalse(res["stage_results"]["C"]["parent_unchanged"])

    def test_databricks_notebook_contract(self) -> None:
        nb = REPO_ROOT / "notebooks" / "research" / "cpu_unified_optimization_engine_v1.py"
        data = nb.read_bytes()
        self.assertTrue(data.startswith(b"# Databricks notebook source\n"))
        compile(data, str(nb), "exec")
        text = data.decode("utf-8")
        self.assertIn("torch==2.11.0+cpu", text)
        self.assertIn("safetensors==0.7.0", text)
        self.assertIn("GITHUB_ACTIONS", text)
        self.assertIn("CUDA_VISIBLE_DEVICES", text)
        self.assertIn("verify_checkpoint_inventory", text)
        self.assertIn("build_default_native_runners", text)
        self.assertIn("0o700", text)

    def test_native_executor_flag_mapping_and_archive_integrity(self) -> None:
        from vincent.optimization_engine.native_executors import _methods_to_flags, build_default_native_runners
        from vincent.optimization_engine.native_runner import check_native_dependencies

        flags = _methods_to_flags(["OPT-001", "OPT-009", "OPT-012", "OPT-016", "OPT-018", "OPT-029", "OPT-033"])
        self.assertTrue(flags["fold_bridges"])
        self.assertTrue(flags["artifact_cache"])
        self.assertTrue(flags["use_bf16"])
        self.assertTrue(flags["activation_checkpoint"])
        self.assertEqual(flags["grad_accum_steps"], 2)
        self.assertTrue(flags["int8_optimizer"])
        self.assertTrue(flags["retention_kl"])

        mr, sr = build_default_native_runners()
        if not check_native_dependencies()["ok"]:
            self.assertIsNone(mr)
            self.assertIsNone(sr)
        else:
            self.assertIsNotNone(mr)
            self.assertIsNotNone(sr)

        archive = REPO_ROOT / "Vincent_V9B_R1.zip"
        if not archive.is_file():
            self.skipTest("Legacy Vincent_V9B_R1.zip archive not stored on main")
        self.assertTrue(archive.is_file())
        self.assertEqual(
            hashlib.sha256(archive.read_bytes()).hexdigest(),
            "22592c26b18602e723b6c2a32f3f16669115dc3a6e836572797ddecc33f9a368",
        )


if __name__ == "__main__":
    unittest.main()
