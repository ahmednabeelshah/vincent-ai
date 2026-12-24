from __future__ import annotations

import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from vincent.checkpoint_sync import (
    CheckpointConflictError,
    DatabricksVolumeStorageAdapter,
    IncrementalCheckpointSync,
    LocalFixtureStorageAdapter,
)


class CheckpointSyncContracts(unittest.TestCase):
    def test_local_adapter_rejects_traversal_and_sibling_prefix(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "store"
            sibling = Path(tmp) / "store-escape"
            sibling.mkdir()
            adapter = LocalFixtureStorageAdapter(root)
            for bad in ("../store-escape/secret", "/absolute/path", "a/../secret", "a//b"):
                with self.subTest(path=bad), self.assertRaises(ValueError):
                    adapter.write_bytes(bad, b"x")
            (root / "link").symlink_to(sibling, target_is_directory=True)
            with self.assertRaises(ValueError):
                adapter.write_bytes("link/secret", b"x")
            self.assertFalse((sibling / "secret").exists())

    def test_local_conditional_write_is_atomic_and_rejects_stale_etag(self):
        with tempfile.TemporaryDirectory() as tmp:
            adapter = LocalFixtureStorageAdapter(tmp)
            first = adapter.write_bytes_if_absent("manifest.json", b"one")
            self.assertEqual(adapter.read_with_etag("manifest.json"), (b"one", first))
            second = adapter.write_bytes_if_match("manifest.json", b"two", first)
            self.assertNotEqual(first, second)
            with self.assertRaises(CheckpointConflictError):
                adapter.write_bytes_if_match("manifest.json", b"lost-update", first)
            self.assertEqual(adapter.read_bytes("manifest.json"), b"two")
            with self.assertRaises(CheckpointConflictError):
                adapter.write_bytes_if_absent("manifest.json", b"duplicate")

    def test_candidate_requires_validation_and_promotion_uses_cas(self):
        with tempfile.TemporaryDirectory() as tmp:
            adapter = LocalFixtureStorageAdapter(tmp)
            sync = IncrementalCheckpointSync(adapter)
            base = {
                "w": torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
                "scale": torch.tensor(0.02),
                "bf16": torch.tensor([1.0, 2.0], dtype=torch.bfloat16),
            }
            base_manifest = sync.init_base_checkpoint("v1.0.0", base)
            candidate = {"w": torch.tensor([[5.0, 6.0], [7.0, 8.0]])}
            manifest = sync.save_delta_checkpoint(
                "v1.0.1", "v1.0.0", modified_tensors=candidate
            )
            self.assertEqual(manifest.status, "CANDIDATE")
            with self.assertRaisesRegex(RuntimeError, "independent validation"):
                sync.promote_candidate("v1.0.1", expected_active_version="v1.0.0")
            receipt = hashlib.sha256(b"independent-review-and-cpu-receipt").hexdigest()
            validated = sync.mark_candidate_validated("v1.0.1", receipt)
            self.assertEqual(validated.status, "VALIDATED")
            promoted = sync.promote_candidate("v1.0.1", expected_active_version="v1.0.0")
            self.assertEqual(promoted.status, "PROMOTED")
            self.assertEqual(sync.get_active_version()["active_version"], "v1.0.1")
            restored = sync.reconstruct_checkpoint("v1.0.1")
            self.assertTrue(torch.equal(restored["w"], candidate["w"]))
            self.assertEqual(sync.rollback_to_version("v1.0.0")["active_version"], "v1.0.0")

    def test_reconstruction_verifies_delta_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            adapter = LocalFixtureStorageAdapter(tmp)
            sync = IncrementalCheckpointSync(adapter)
            sync.init_base_checkpoint("v1", {"w": torch.ones(2)})
            sync.save_delta_checkpoint("v2", "v1", modified_tensors={"w": torch.zeros(2)})
            adapter.write_bytes("versions/v2/delta.pt", b"tampered")
            with self.assertRaisesRegex(ValueError, "Delta checkpoint digest mismatch"):
                sync.reconstruct_checkpoint("v2")

    def test_remote_adapter_requires_canonical_volume_and_https(self):
        with self.assertRaises(ValueError):
            DatabricksVolumeStorageAdapter("/Volumes/main/default")
        with self.assertRaises(ValueError):
            DatabricksVolumeStorageAdapter(
                "/Volumes/main/default/vincent_checkpoints", host="http://workspace"
            )
        adapter = DatabricksVolumeStorageAdapter(
            "/Volumes/main/default/vincent_checkpoints",
            host="https://workspace.example",
            token="not-a-real-token",
        )
        self.assertEqual(
            adapter._file_url("generation-1/weights.bin"),
            "https://workspace.example/api/3.0/fs/files/Volumes/main/default/vincent_checkpoints/generation-1/weights.bin",
        )

    def test_native_coordinator_never_seeds_remote_volume_with_synthetic_weights(self):
        from vincent.checkpoint_sync import CheckpointStorageAdapter
        from vincent.frontier_autonomy.native_coordinator import run_native_coordination_step

        class RemoteStub(CheckpointStorageAdapter):
            def read_bytes(self, rel_path):
                raise FileNotFoundError(rel_path)

            def write_bytes(self, rel_path, data):
                raise AssertionError("remote writes must not occur")

            def exists(self, rel_path):
                return False

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError, "synthetic fixture tensors"):
                run_native_coordination_step(
                    work_dir=Path(tmp),
                    parent_sha256="a" * 64,
                    hidden_dim=8,
                    adapter=RemoteStub(),
                )

    def test_remote_adapter_uses_conditional_create_header(self):
        class Response:
            status = 200
            headers = {"ETag": '"etag-1"'}

            def read(self):
                return b""

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        calls = []

        def fake_urlopen(request, timeout):
            calls.append(request)
            if request.method == "HEAD" and "/directories/" in request.full_url:
                import urllib.error
                raise urllib.error.HTTPError(request.full_url, 404, "missing", {}, io.BytesIO())
            return Response()

        adapter = DatabricksVolumeStorageAdapter(
            "/Volumes/main/default/vincent_checkpoints",
            host="https://workspace.example",
            token="not-a-real-token",
        )
        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            etag = adapter.write_bytes_if_match("generation-1/weights.bin", b"payload", None)
        self.assertEqual(etag, '"etag-1"')
        file_put = [r for r in calls if r.method == "PUT" and "/fs/files/" in r.full_url][0]
        headers = {k.lower(): v for k, v in file_put.header_items()}
        self.assertEqual(headers.get("if-none-match"), "*")
        self.assertIn("/api/3.0/fs/files/Volumes/", file_put.full_url)


if __name__ == "__main__":
    unittest.main()
