"""CPU tests for version-2 checkpoint integrity and shared-store CAS."""
import hashlib
import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import torch

from vincent.checkpoint_sync import (
    CheckpointConflictError,
    CheckpointIntegrityError,
    DatabricksVolumeStorageAdapter,
    IncrementalCheckpointSync,
    LocalFixtureStorageAdapter,
    _tensor_dict_sha256,
)


class _FilesAPIHandler(BaseHTTPRequestHandler):
    files = {}
    expected_token = "scoped-checkpoint-token"
    seen = []

    def log_message(self, *_args):
        return

    def _key(self):
        prefix = "/api/3.0/fs/files"
        if not self.path.startswith(prefix):
            return None
        return self.path[len(prefix):]

    @staticmethod
    def _tag(data):
        return '"' + hashlib.sha256(data).hexdigest() + '"'

    def _respond(self, status, data=b"", etag=None):
        self.send_response(status)
        if etag:
            self.send_header("ETag", etag)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        if data and self.command != "HEAD":
            self.wfile.write(data)

    def _authorized(self):
        type(self).seen.append({
            "method": self.command,
            "path": self.path,
            "authorization": self.headers.get("Authorization"),
            "if_match": self.headers.get("If-Match"),
            "if_none_match": self.headers.get("If-None-Match"),
        })
        return self.headers.get("Authorization") == "Bearer " + type(self).expected_token

    def do_HEAD(self):
        if not self._authorized():
            return self._respond(403)
        key = self._key()
        if key not in type(self).files:
            return self._respond(404)
        data = type(self).files[key]
        self._respond(200, etag=self._tag(data))

    def do_GET(self):
        if not self._authorized():
            return self._respond(403)
        key = self._key()
        if key not in type(self).files:
            return self._respond(404)
        data = type(self).files[key]
        self._respond(200, data, self._tag(data))

    def do_PUT(self):
        if not self._authorized():
            return self._respond(403)
        key = self._key()
        data = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        current = type(self).files.get(key)
        if self.headers.get("If-None-Match") == "*" and current is not None:
            return self._respond(412)
        if self.headers.get("If-Match") is not None:
            if current is None or self.headers.get("If-Match") != self._tag(current):
                return self._respond(412)
        elif self.headers.get("If-None-Match") != "*":
            return self._respond(428)
        type(self).files[key] = data
        self._respond(200, etag=self._tag(data))


class CheckpointSyncV2Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.adapter = LocalFixtureStorageAdapter(self.temp.name)
        self.sync = IncrementalCheckpointSync(self.adapter)
        self.base = {
            "weight": torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32),
            "bf16": torch.tensor([0.5, -1.25], dtype=torch.bfloat16),
            "scale": torch.tensor(0.02, dtype=torch.float32),
        }
        self.sync.init_base_checkpoint("v0", self.base)

    def tearDown(self):
        self.temp.cleanup()

    def candidate(self, version, weight_value):
        return self.sync.save_delta_checkpoint(
            version=version,
            parent_version="v0",
            modified_tensors={"weight": torch.tensor([weight_value, 2.0, 3.0])},
            expanded_tensors={"expansion.new": torch.tensor([[0.0, 0.5]])},
            optimizer_tensors={"adam.exp_avg.weight": torch.tensor([0.1, 0.2, 0.3])},
            author_agent="unit-test-agent",
        )

    def test_exact_model_optimizer_reconstruction_and_incremental_storage(self):
        manifest = self.candidate("v1", 4.0)
        self.assertEqual(manifest.status, "CANDIDATE")
        candidate = self.sync.reconstruct_checkpoint("v1")
        self.assertEqual(candidate["weight"].tolist(), [4.0, 2.0, 3.0])
        self.assertEqual(candidate["expansion.new"].tolist(), [[0.0, 0.5]])
        self.assertEqual(self.sync.reconstruct_optimizer_state("v1")["adam.exp_avg.weight"].tolist(),
                         [0.1, 0.2, 0.3])
        self.assertTrue((Path(self.temp.name) / "versions/v0/weights.pt").is_file())
        self.assertFalse((Path(self.temp.name) / "versions/v1/weights.pt").exists())
        validated = self.sync.validate_candidate("v1")
        self.assertEqual(validated.status, "VALIDATED")
        promoted = self.sync.promote_candidate("v1", expected_active_version="v0")
        self.assertEqual(promoted.status, "PROMOTED")
        active = self.sync.get_active_version()
        self.assertEqual(active["active_version"], "v1")
        self.assertEqual(active["generation"], 1)
        self.assertEqual(active["sha256"], manifest.reconstructed_sha256)
        self.assertEqual(_tensor_dict_sha256(self.sync.reconstruct_checkpoint("v1")), active["sha256"])
        self.assertEqual(_tensor_dict_sha256(self.sync.reconstruct_checkpoint("v0")),
                         _tensor_dict_sha256(self.base))

    def test_identical_base_registration_is_idempotent(self):
        first = self.sync.load_manifest("v0")
        second = self.sync.init_base_checkpoint("v0", self.base)
        self.assertEqual(second.reconstructed_sha256, first.reconstructed_sha256)
        self.assertEqual(self.sync.get_active_version()["active_version"], "v0")

    def test_base_is_immutable_and_different_reinitialization_is_rejected(self):
        with self.assertRaises(CheckpointConflictError):
            self.sync.init_base_checkpoint(
                "v0", {"weight": torch.tensor([99.0]), "bf16": self.base["bf16"]}
            )
        self.assertEqual(_tensor_dict_sha256(self.sync.reconstruct_checkpoint("v0")),
                         _tensor_dict_sha256(self.base))

    def test_duplicate_candidate_version_cannot_overwrite_existing_delta(self):
        self.candidate("v1", 4.0)
        with self.assertRaises(CheckpointConflictError):
            self.candidate("v1", 5.0)

    def test_delta_corruption_is_detected_before_reconstruction(self):
        self.candidate("v1", 4.0)
        target = Path(self.temp.name) / "versions/v1/delta.pt"
        target.write_bytes(target.read_bytes() + b"tamper")
        with self.assertRaises(CheckpointIntegrityError):
            self.sync.reconstruct_checkpoint("v1")

    def test_two_competing_candidates_cannot_both_promote(self):
        self.candidate("v1a", 4.0)
        self.candidate("v1b", 5.0)
        self.sync.validate_candidate("v1a")
        self.sync.validate_candidate("v1b")
        barrier = threading.Barrier(2)
        results = []
        lock = threading.Lock()

        def promote(version):
            barrier.wait()
            try:
                result = self.sync.promote_candidate(version, "v0")
                outcome = ("promoted", result.version)
            except CheckpointConflictError:
                outcome = ("conflict", version)
            with lock:
                results.append(outcome)

        threads = [
            threading.Thread(target=promote, args=("v1a",)),
            threading.Thread(target=promote, args=("v1b",)),
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)
        self.assertTrue(all(not thread.is_alive() for thread in threads))
        self.assertEqual(sum(kind == "promoted" for kind, _ in results), 1)
        self.assertEqual(sum(kind == "conflict" for kind, _ in results), 1)
        active = self.sync.get_active_version()
        self.assertIn(active["active_version"], ("v1a", "v1b"))
        self.assertEqual(active["generation"], 1)

    def test_rollback_uses_cas_and_monotonic_generation(self):
        self.candidate("v1", 4.0)
        self.sync.validate_candidate("v1")
        self.sync.promote_candidate("v1", "v0")
        result = self.sync.rollback_to_version("v0")
        self.assertEqual(result["active_version"], "v0")
        self.assertEqual(result["generation"], 2)
        with self.assertRaises(CheckpointConflictError):
            self.sync.promote_candidate("v1", "v0")

    def test_local_adapter_rejects_traversal(self):
        with self.assertRaises(ValueError):
            self.adapter.create_bytes("../escape", b"unsafe")
        with self.assertRaises(ValueError):
            self.adapter.read_bytes("versions/../active_pointer.json")


class DatabricksFilesApiV3Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _FilesAPIHandler.files = {}
        _FilesAPIHandler.seen = []
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _FilesAPIHandler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.host = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)

    def setUp(self):
        _FilesAPIHandler.files = {}
        _FilesAPIHandler.seen = []
        self.adapter = DatabricksVolumeStorageAdapter(
            "/Volumes/main/default/vincent-checkpoints",
            host=self.host,
            token=_FilesAPIHandler.expected_token,
            allow_insecure_localhost=True,
        )

    def test_files_api_v3_conditional_create_read_and_cas(self):
        etag = self.adapter.create_bytes("versions/v0/manifest.json", b"base")
        self.assertEqual(self.adapter.read_versioned_bytes("versions/v0/manifest.json"), (b"base", etag))
        self.assertTrue(self.adapter.exists("versions/v0/manifest.json"))
        with self.assertRaises(CheckpointConflictError):
            self.adapter.create_bytes("versions/v0/manifest.json", b"overwrite")
        new_etag = self.adapter.compare_and_swap_bytes("versions/v0/manifest.json", b"next", etag)
        self.assertNotEqual(new_etag, etag)
        with self.assertRaises(CheckpointConflictError):
            self.adapter.compare_and_swap_bytes("versions/v0/manifest.json", b"stale", etag)
        self.assertEqual(self.adapter.read_bytes("versions/v0/manifest.json"), b"next")
        self.assertTrue(all(row["authorization"] == "Bearer " + _FilesAPIHandler.expected_token
                            for row in _FilesAPIHandler.seen))
        self.assertTrue(all(row["path"].startswith("/api/3.0/fs/files/Volumes/main/default/vincent-checkpoints/")
                            for row in _FilesAPIHandler.seen))
        self.assertTrue(any(row["if_none_match"] == "*" for row in _FilesAPIHandler.seen))
        self.assertTrue(any(row["if_match"] == etag for row in _FilesAPIHandler.seen))

    def test_adapter_never_falls_back_to_inference_token(self):
        with patch.dict(os.environ, {"DATABRICKS_TOKEN": "inference-only"}, clear=True):
            adapter = DatabricksVolumeStorageAdapter(
                "/Volumes/main/default/vincent-checkpoints",
                host=self.host,
                allow_insecure_localhost=True,
            )
            with self.assertRaisesRegex(RuntimeError, "DATABRICKS_CHECKPOINT_TOKEN"):
                adapter.exists("active_pointer.json")

    def test_production_host_requires_https_and_paths_are_scoped(self):
        with self.assertRaises(ValueError):
            DatabricksVolumeStorageAdapter(
                "/Volumes/main/default/vincent-checkpoints",
                host=self.host,
                token="scoped",
            )
        with self.assertRaises(ValueError):
            self.adapter.create_bytes("../other-volume/secret", b"unsafe")
        self.assertEqual(_FilesAPIHandler.files, {})


if __name__ == "__main__":
    unittest.main()
