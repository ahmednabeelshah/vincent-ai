"""Phase 3 real-module integration tests.

These execute the actual vendored Claude/Codex/Gemini/native
implementations (source-pinned in configs/cross_system_source_lock.json),
not mocks.  Torch-dependent tests run where torch is installed (CI
installs pinned CPU torch); elsewhere they skip with the reason recorded.
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[1]

try:
    import torch
except ImportError:
    torch = None


class SourceLockTests(unittest.TestCase):
    def test_vendored_files_match_source_lock(self):
        lock = json.loads(
            (ROOT / "configs/cross_system_source_lock.json").read_text()
        )
        self.assertGreaterEqual(len(lock["files"]), 19)
        for entry in lock["files"]:
            data = (ROOT / entry["vendored_path"]).read_bytes()
            self.assertEqual(
                hashlib.sha256(data).hexdigest(),
                entry["vendored_sha256"],
                entry["vendored_path"],
            )
            self.assertIn(entry["original_sha256"], data.decode()[:400])


class ClaudeRealModuleTests(unittest.TestCase):
    def test_verified_learning_correction_curation_actual(self):
        from vincent.cross_system.adapters import ClaudeAdapter
        from vincent.cross_system.vendor.learning_core import tasks as T

        adapter = ClaudeAdapter.bind()
        self.assertIn("vendor.claude_unified", adapter.provenance.__name__)
        task = T.make_task("add", 1, random.Random(0))
        text = T.render_response(task, "scratch2")
        verdict, checks = adapter.verify_answer(
            task, text, "scratch2", proposer="model"
        )
        self.assertEqual(verdict, "verified")
        self.assertEqual(set(checks), {"process", "solver", "audit"})

        with tempfile.TemporaryDirectory() as tmp:
            store = adapter.store(tmp)
            exp = adapter.verification.answer_experience(
                task, text, "scratch2", origin="model_greedy",
                proposer="model", lineage="parent",
            )
            store.add(exp)
            self.assertEqual(store.stats()["verified"], 1)
            self.assertEqual(len(store.trainable()), 1)
            examples = adapter.curate(store, mode="scratch2")
            self.assertGreaterEqual(len(examples), 1)

            corrector = adapter.corrector(
                store,
                lambda t, prefix, attempt: T.render_response(t, "scratch2"),
            )
            task2 = T.make_task("sub", 1, random.Random(1))
            outcome = corrector.run(task2)
            self.assertTrue(outcome.recorded)

    def test_promotion_gate_actual(self):
        from vincent.cross_system.adapters import ClaudeAdapter

        adapter = ClaudeAdapter.bind()
        gate = adapter.promotion_gate()
        self.assertTrue(hasattr(gate, "decide"))


class GeminiRealModuleTests(unittest.TestCase):
    def test_actual_config_disabled_and_digest(self):
        from vincent.cross_system import IntegrationConfig, Mechanism
        from vincent.cross_system.adapters import GeminiAdapter

        cfg = IntegrationConfig()
        cfg.hidden_dim = 8
        adapter = GeminiAdapter.bind(cfg)
        recursive = adapter.recursive_config()
        self.assertFalse(recursive.enabled)
        self.assertEqual(len(recursive.digest()), 64)

        cfg2 = IntegrationConfig().enable(Mechanism.RECURSIVE_REASONING)
        cfg2.hidden_dim = 8
        with self.assertRaises(ValueError):
            GeminiAdapter.bind(cfg2).recursive_config()


@unittest.skipUnless(torch is not None, "torch not installed in this environment")
class CodexRealModuleTests(unittest.TestCase):
    def test_actual_routing_and_alignment(self):
        from vincent.cross_system import IntegrationConfig, Mechanism
        from vincent.cross_system.adapters import CodexAdapter

        cfg = IntegrationConfig().enable(
            Mechanism.ADAPTIVE_ROUTING, Mechanism.REPRESENTATION_ALIGNMENT
        )
        cfg.num_banks = 27
        cfg.native_mode = True
        cfg.hidden_dim = 8
        cfg.routing_top_k = 2
        cfg.alignment_anchors = 64
        adapter = CodexAdapter.bind(cfg)
        self.assertIn("vendor.codex_adaptive", adapter.fusion.__name__)

        torch.manual_seed(0)
        logits = torch.randn(4, 27)
        decision = adapter.route_banks(logits)
        hidden = torch.randn(4, 8)
        banks = [torch.nn.Linear(8, 8, bias=False) for _ in range(27)]
        out = adapter.dispatch_banks(hidden, banks, decision)
        self.assertEqual(tuple(out.shape), (4, 8))

        source = torch.randn(64, 8)
        bridge = adapter.fit_alignment(source, source.clone())
        aligned = adapter.apply_alignment(source, bridge)
        self.assertLess(float((aligned - source).abs().max()), 0.1)


@unittest.skipUnless(torch is not None, "torch not installed in this environment")
class GeminiNativeRealModuleTests(unittest.TestCase):
    def test_disabled_wrap_bitwise_parity_on_native_model(self):
        from vincent.cross_system import IntegrationConfig
        from vincent.cross_system.adapters import GeminiAdapter
        from vincent.cross_system.vendor.native.architecture import (
            CHECKPOINT_SCHEMA,
            VincentNativeLM,
        )

        config = {
            "schema": CHECKPOINT_SCHEMA,
            "source_backbone": None,
            "vocab_size": 64,
            "d_model": 32,
            "num_heads": 4,
            "kv_latent_dim": 16,
            "max_seq_len": 32,
            "use_int8_peer_weights": False,
            "top_k": None,
            "layer_peer_specs": [[
                {"repo": "peer-a", "revision": "pin-a", "kind": "matrix_proj",
                 "in_dim": 32, "out_dim": 32},
                {"repo": "peer-b", "revision": "pin-b", "kind": "matrix_proj",
                 "in_dim": 32, "out_dim": 32},
            ]],
        }
        torch.manual_seed(0)
        # No silent skipping: construction failure is a test failure.
        model = VincentNativeLM(config)
        model.eval()
        ids = torch.randint(0, 64, (2, 8))
        with torch.no_grad():
            baseline = model(ids)["logits"]
        cfg = IntegrationConfig()
        cfg.hidden_dim = 32
        adapter = GeminiAdapter.bind(cfg)
        wrapped = adapter.wrap_native_model(model)
        wrapped.eval()
        with torch.no_grad():
            out = wrapped(ids)
        logits = out["logits"] if isinstance(out, dict) else out
        self.assertTrue(torch.equal(baseline, logits))


class Phase4ReadinessTests(unittest.TestCase):
    def test_vendored_sources_reconstruct_originals(self):
        sys.path.insert(0, str(ROOT / "experiments"))
        from verify_vendored_sources import verify

        self.assertEqual(verify(ROOT), [])

    def test_workflow_dependency_closure_no_no_deps(self):
        workflow = (
            ROOT / "configs/workflows/muse-cross-system-integration.yml"
        ).read_text()
        self.assertNotIn("--no-deps", workflow)
        self.assertIn("cross_system_requirements.lock", workflow)
        self.assertIn("safetensors", (
            ROOT / "experiments/cross_system_requirements.lock"
        ).read_text())

    def test_diagnostic_self_test_nonzero_on_failure(self):
        import subprocess

        result = subprocess.run(
            [sys.executable,
             str(ROOT / "notebooks/research/cpu_muse_cross_system_617m_diagnostic.py"),
             "--self-test", "--root", str(ROOT)],
            capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stdout[-500:])
        # Corrupted pin must exit nonzero.
        import tempfile, shutil
        with tempfile.TemporaryDirectory() as tmp:
            shutil.copytree(ROOT / "configs", Path(tmp) / "configs")
            pin_path = Path(tmp) / "configs/muse_cross_system_617m_diagnostic.json"
            pin = json.loads(pin_path.read_text())
            pin["file_sha256"] = {"nonexistent.py": "0" * 64}
            pin_path.write_text(json.dumps(pin))
            bad = subprocess.run(
                [sys.executable,
                 str(ROOT / "notebooks/research/cpu_muse_cross_system_617m_diagnostic.py"),
                 "--self-test", "--root", tmp],
                capture_output=True, text=True,
            )
            self.assertNotEqual(bad.returncode, 0)


if __name__ == "__main__":
    unittest.main()
