from __future__ import annotations

import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from vincent.checkpoint_sync import (
    AcceptanceReceipt,
    CASConflictError,
    DatabricksVolumeStorageAdapter,
    ImmutableVersionError,
    IncrementalCheckpointSync,
    LocalFixtureStorageAdapter,
    UnauthorizedPromotionError,
    _serialize_obj,
    _tensor_dict_sha256,
)


class CheckpointSyncV11Contracts(unittest.TestCase):
    def test_scalar_bfloat16_and_bool_tensor_hashes(self):
        values = {
            "scalar": torch.tensor(0.02),
            "bf16": torch.tensor([1.0, 2.0], dtype=torch.bfloat16),
            "mask": torch.tensor([True, False]),
        }
        self.assertEqual(len(_tensor_dict_sha256(values)), 64)

    def test_local_path_containment_and_symlink_escape(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "store"
            sibling = Path(tmp) / "store-escape"
            sibling.mkdir()
            adapter = LocalFixtureStorageAdapter(root)
            for path in ("../store-escape/secret", "/absolute/path", "a/../secret", "a//b", "a\\b"):
                with self.subTest(path=path), self.assertRaises(ValueError):
                    adapter.write_immutable_bytes(path, b"x")
            (root / "link").symlink_to(sibling, target_is_directory=True)
            with self.assertRaises(ValueError):
                adapter.write_immutable_bytes("link/secret", b"x")
            self.assertFalse((sibling / "secret").exists())

    def test_local_immutable_and_cas_writes_reject_duplicates_and_stale_etags(self):
        with tempfile.TemporaryDirectory() as tmp:
            adapter = LocalFixtureStorageAdapter(tmp)
            adapter.write_immutable_bytes("versions/v1/manifest.json", b"immutable")
            with self.assertRaises(ImmutableVersionError):
                adapter.write_immutable_bytes("versions/v1/manifest.json", b"replace")
            adapter.compare_and_swap_bytes("active_pointer.json", None, b"v1")
            raw, etag = adapter.read_with_etag("active_pointer.json")
            self.assertEqual(raw, b"v1")
            adapter.compare_and_swap_bytes("active_pointer.json", etag, b"v2")
            with self.assertRaises(CASConflictError):
                adapter.compare_and_swap_bytes("active_pointer.json", etag, b"stale")

    def test_delta_reconstruction_and_independent_promotion_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            adapter = LocalFixtureStorageAdapter(tmp)
            sync = IncrementalCheckpointSync(adapter)
            base = {
                "weight": torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
                "scale": torch.tensor(0.02),
            }
            sync.init_base_checkpoint("v1.0.0", base)
            updated = {"weight": torch.tensor([[5.0, 6.0], [7.0, 8.0]])}
            manifest = sync.save_delta_checkpoint(
                "v1.0.1",
                "v1.0.0",
                modified_tensors=updated,
                scientific_acceptance=True,
                acceptance_receipt_id="independent-cpu-review-001",
            )
            self.assertTrue(torch.equal(sync.reconstruct_checkpoint("v1.0.1")["weight"], updated["weight"]))
            signing_key = b"offline-test-signing-key"
            receipt = AcceptanceReceipt.create(
                receipt_id="independent-cpu-review-001",
                candidate_version="v1.0.1",
                candidate_reconstructed_sha256=manifest.reconstructed_sha256,
                parent_version="v1.0.0",
                parent_sha256=manifest.parent_sha256,
                heldout_gain_pp=0.0,
                retention_ce_delta=0.0,
                signing_key=signing_key,
            )
            with self.assertRaises(UnauthorizedPromotionError):
                sync.promote_candidate(
                    "v1.0.1", "v1.0.0", "chatgpt-coordinator", receipt, signing_key
                )

            enabled = IncrementalCheckpointSync(adapter, live_promotion_enabled=True)
            promoted = enabled.promote_candidate(
                "v1.0.1", "v1.0.0", "chatgpt-coordinator", receipt, signing_key
            )
            self.assertEqual(promoted.version, "v1.0.1")
            self.assertEqual(enabled.get_active_version()["active_version"], "v1.0.1")

    def test_delta_digest_mismatch_is_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            adapter = LocalFixtureStorageAdapter(root)
            sync = IncrementalCheckpointSync(adapter)
            sync.init_base_checkpoint("v1", {"w": torch.ones(2)})
            sync.save_delta_checkpoint("v2", "v1", {"w": torch.zeros(2)})
            (root / "versions" / "v2" / "delta.pt").write_bytes(_serialize_obj({"w": torch.full((2,), 9.0)}))
            with self.assertRaisesRegex(Exception, "Delta digest mismatch"):
                sync.reconstruct_checkpoint("v2")

    def test_exact_optimizer_rng_and_architecture_restore_across_sync_instances(self):
        from vincent.checkpoint_sync import capture_rng_state, restore_rng_state

        with tempfile.TemporaryDirectory() as tmp:
            torch.manual_seed(712)
            model = torch.nn.Linear(2, 1)
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
            adapter = LocalFixtureStorageAdapter(tmp)
            first_run = IncrementalCheckpointSync(adapter)
            first_run.init_base_checkpoint("v1", model.state_dict())

            x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
            loss = model(x).pow(2).mean()
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            rng = capture_rng_state()
            expected_next_random = torch.rand(3)
            architecture = {"class": "Linear", "in_features": 2, "out_features": 1}
            first_run.save_delta_checkpoint(
                "v2",
                "v1",
                modified_tensors=model.state_dict(),
                optimizer_state=optimizer.state_dict(),
                rng_state=rng,
                training_step=37,
                architecture_metadata=architecture,
            )

            # A fresh adapter/sync object simulates a separate process or later run.
            second_run = IncrementalCheckpointSync(LocalFixtureStorageAdapter(tmp))
            restored = second_run.restore_training_state("v2")
            for key, value in model.state_dict().items():
                self.assertTrue(torch.equal(restored["weights"][key], value), key)

            def assert_tree_equal(left, right):
                if isinstance(left, torch.Tensor):
                    self.assertTrue(torch.equal(left, right))
                elif isinstance(left, dict):
                    self.assertEqual(set(left), set(right))
                    for key in left:
                        assert_tree_equal(left[key], right[key])
                elif isinstance(left, (list, tuple)):
                    self.assertEqual(len(left), len(right))
                    for a, b in zip(left, right):
                        assert_tree_equal(a, b)
                else:
                    self.assertEqual(left, right)

            assert_tree_equal(restored["optimizer_state"], optimizer.state_dict())
            self.assertEqual(restored["manifest"].training_step, 37)
            self.assertEqual(restored["manifest"].architecture_metadata, architecture)
            restore_rng_state(restored["rng_state"])
            self.assertTrue(torch.equal(torch.rand(3), expected_next_random))

    def test_remote_adapter_requires_volume_and_https(self):
        with self.assertRaises(ValueError):
            DatabricksVolumeStorageAdapter("/Volumes/catalog/schema")
        with self.assertRaises(ValueError):
            DatabricksVolumeStorageAdapter(
                "/Volumes/catalog/schema/checkpoints", regional_host="http://workspace.example"
            )
        adapter = DatabricksVolumeStorageAdapter(
            "/Volumes/catalog/schema/checkpoints",
            regional_host="https://1234567890123456.storage.us-west-2.cloud.databricks.com",
            token="offline-placeholder",
        )
        self.assertIn("/api/3.0/fs/files/Volumes/", adapter._url("v1/weights.pt"))
        with self.assertRaises(ValueError):
            adapter._url("../secret")

    def test_remote_immutable_and_cas_headers_use_files_api_v3(self):
        class Response:
            status = 200
            headers = {"ETag": '"etag-v1"'}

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
            "/Volumes/catalog/schema/checkpoints",
            regional_host="https://1234567890123456.storage.us-west-2.cloud.databricks.com",
            token="offline-placeholder",
        )
        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            adapter.write_immutable_bytes("generation-1/weights.pt", b"payload")
            adapter.compare_and_swap_bytes("active_pointer.json", '"old-etag"', b"pointer")

        file_puts = [r for r in calls if r.method == "PUT" and "/fs/files/" in r.full_url]
        self.assertEqual(len(file_puts), 2)
        headers = [{k.lower(): v for k, v in r.header_items()} for r in file_puts]
        self.assertEqual(headers[0].get("if-none-match"), "*")
        self.assertEqual(headers[1].get("if-match"), '"old-etag"')
        self.assertEqual(headers[0].get("content-length"), str(len(b"payload")))
        self.assertEqual(headers[1].get("content-length"), str(len(b"pointer")))
        self.assertTrue(all("/api/3.0/fs/files/" in r.full_url for r in file_puts))


if __name__ == "__main__":
    unittest.main()
