from __future__ import annotations
import hashlib
import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/muse_cross_system_617m_diagnostic.json"
NOTEBOOK = ROOT / "notebooks/research/cpu_muse_cross_system_617m_diagnostic.py"
EXPECTED_CONFIG_SHA256 = "554fc4726b5e9fda66856575a58df27b280c64aea65525f55354eef5b6e7c5d5"


def git_blob_sha1(path: Path) -> str:
    raw = path.read_bytes()
    return hashlib.sha1(b"blob " + str(len(raw)).encode("ascii") + bytes([0]) + raw).hexdigest()


class ExpandedV9BSourcePinTests(unittest.TestCase):
    def test_pin_manifest_and_native_invariants(self):
        raw = CONFIG.read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), EXPECTED_CONFIG_SHA256)
        cfg = json.loads(raw)
        self.assertEqual(cfg["schema"], "vincent-muse-expanded-v9b-source-pins-v1")
        self.assertEqual(cfg["native_invariants"], {
            "parameters": 617426443, "neural_banks": 27,
            "expansion_blocks": 56, "dataset_registrations": 29,
        })
        self.assertGreaterEqual(len(cfg["source_git_blob_sha1"]), 25)

    def test_every_pinned_source_blob_matches(self):
        cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
        for relative, expected in cfg["source_git_blob_sha1"].items():
            with self.subTest(path=relative):
                path = ROOT / relative
                self.assertTrue(path.is_file(), relative)
                self.assertFalse(path.is_symlink(), relative)
                self.assertEqual(git_blob_sha1(path), expected, relative)

    def test_reviewed_notebook_sha256_is_exact(self):
        raw = NOTEBOOK.read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(),
                         "e5ac14869a709ee0fde6cf9885f374111900946878bb1a56d9f377d2932804e1")

    def test_expanded_fusion_imports_with_pinned_cpu_torch(self):
        code = (
            "import torch; "
            "assert torch.__version__ == '2.11.0+cpu', torch.__version__; "
            "import torch.nn; "
            "from vincent.neural_fusion.expanded_fusion import "
            "PeerBlockBank, restore_expanded_checkpoint; "
            "assert PeerBlockBank and restore_expanded_checkpoint"
        )
        result = subprocess.run(
            [sys.executable, "-c", code], cwd=ROOT,
            capture_output=True, text=True, timeout=90,
        )
        self.assertEqual(result.returncode, 0, result.stderr[-6000:])

    def test_gemini_uniform_loop_allocates_native_shared_backbone_gates(self):
        code = """
from vincent.cross_system.adapters import GeminiAdapter
from vincent.cross_system.config import IntegrationConfig, Mechanism
uniform = IntegrationConfig(hidden_dim=64, num_banks=27, native_mode=True)
uniform.experimental_acknowledged = True
uniform.recursive_max_steps = 2
uniform.enable(Mechanism.RECURSIVE_REASONING)
u = GeminiAdapter.bind(uniform).recursive_config()
assert u.mode == "uniform_loop"
assert u.share_backbone_layers is True
adaptive = IntegrationConfig(hidden_dim=64, num_banks=27, native_mode=True)
adaptive.experimental_acknowledged = True
adaptive.enable(Mechanism.RECURSIVE_REASONING, Mechanism.ADAPTIVE_COMPUTATION)
a = GeminiAdapter.bind(adaptive).recursive_config()
assert a.mode == "adaptive_halting"
assert a.share_backbone_layers is False
"""
        result = subprocess.run(
            [sys.executable, "-c", code], cwd=ROOT,
            capture_output=True, text=True, timeout=90,
        )
        self.assertEqual(result.returncode, 0, result.stderr[-6000:])

    def test_diagnostic_uses_expanded_loader_and_no_training(self):
        source = NOTEBOOK.read_text(encoding="utf-8")
        self.assertIn("restore_expanded_checkpoint", source)
        self.assertIn("verified_checkpoint", source)
        self.assertIn("CONFIG_SHA256", source)
        self.assertNotIn("load_vincent_checkpoint", source)
        self.assertIn('"training_performed": False', source)
        self.assertIn('"checkpoint_written": False', source)
        self.assertIn("emit_durable_diagnostic_report", source)
        self.assertIn("VINCENT_DIAGNOSTIC_RESULT_JSON=", source)
        self.assertIn("failed_stage", source)
        self.assertIn("dbutils.notebook.exit(encoded)", source)
        self.assertIn('"quality_gate": {', source)
        self.assertIn('"result": {', source)
        self.assertIn('"failed": [', source)
        self.assertIn("STAGE_CODES", source)
        self.assertIn("ERROR_CODES", source)
        self.assertIn("import_cross_system_adapters", source)
        self.assertIn("import_vendor_learning_core_tasks", source)
        self.assertIn("REQUIREMENTS_LOCK_GIT_BLOB_SHA1", source)
        self.assertIn("verify_lazy_cross_system_package_init", source)
        self.assertIn("import_torch_nn", source)
        self.assertIn("clear_foreign_vincent_modules", source)
        self.assertIn("clear_preloaded_torch_modules", source)
        self.assertIn("load_expanded_fusion_by_verified_path", source)
        self.assertIn("spec_from_file_location", source)
        self.assertIn("normalize_local_package_resolution", source)
        self.assertIn('"traceback_tail": traceback.format_exc()[-6000:]', source)
        self.assertIn('"torch_version": str(torch.__version__)', source)
        self.assertIn("https://download.pytorch.org/whl/cpu", source)
        lock = (ROOT / "experiments/v9b_next/requirements.lock").read_text(encoding="utf-8")
        self.assertIn("torch==2.11.0+cpu", lock)
        self.assertEqual(git_blob_sha1(ROOT / "vincent/cross_system/__init__.py"),
                         "1d03f465c7f150d4c9cb67fcda7278db00d886ff")
        self.assertIn('"profile": (', source)
        self.assertIn('"expanded_fusion_import"', source)
        self.assertIn('"error_message": str(exc)[:2000]', source)
        self.assertIn('"adapter_status_probe"', source)
        self.assertIn('"claude_native_answer_verification"', source)
        self.assertIn('"load_expanded_fusion_by_verified_path": 21', source)
        self.assertIn('"adapter_status_probe": 22', source)
        self.assertIn('"adapter_status_probe": 22', source)
        self.assertIn('"stage_code": STAGE_CODES.get(CURRENT_STAGE, 99)', source)
        self.assertIn('"error_code": ERROR_CODES.get(type(exc).__name__, 99)', source)
        self.assertIn('"checkpoint_manifest_reverify": 44', source)
        self.assertIn('"optimizer_custody_inventory": 46', source)
        self.assertIn('"checkpoint_immutability_validation": 50', source)
        self.assertIn('measured["dataset_registrations"] = dataset_status["registered"]', source)
        self.assertIn('"traceback": traceback.format_exc()[-10000:]', source)


if __name__ == "__main__":
    unittest.main()

# Vincent-Review target: notebooks/research/cpu_muse_cross_system_617m_diagnostic.py
