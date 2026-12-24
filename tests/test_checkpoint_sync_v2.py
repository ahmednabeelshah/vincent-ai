"""CPU contracts for Databricks checkpoint v2 and native HMAC promotion."""
from __future__ import annotations

import hashlib
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import torch

from vincent.checkpoint_sync import (
    AcceptanceReceipt,
    CASConflictError,
    CheckpointSyncError,
    CorruptedManifestError,
    DatabricksVolumeStorageAdapter,
    ImmutableVersionError,
    IncrementalCheckpointSync,
    LocalFixtureStorageAdapter,
    UnauthorizedPromotionError,
    _serialize_obj,
    _tensor_dict_sha256,
)


class FilesApiV3Handler(BaseHTTPRequestHandler):
    files: dict[str, bytes] = {}
    directories: set[str] = set()
    seen: list[dict[str, str | None]] = []
    expected_token = "scoped-checkpoint-token"
    lock = threading.Lock()

    def log_message(self, *_args):
        return

    def _key(self):
        prefix = "/api/3.0/fs/files"
        return self.path[len(prefix):] if self.path.startswith(prefix) else None

    @staticmethod
    def _etag(data: bytes) -> str:
        return '"' + hashlib.sha256(data).hexdigest() + '"'

    def _respond(self, status: int, body: bytes = b"", etag: str | None = None):
        self.send_response(status)
        if etag:
            self.send_header("ETag", etag)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if body and self.command != "HEAD":
            self.wfile.write(body)

    def _authorized(self) -> bool:
        type(self).seen.append({
            "method": self.command,
            "path": self.path,
            "authorization": self.headers.get("Authorization"),
            "if_match": self.headers.get("If-Match"),
            "if_none_match": self.headers.get("If-None-Match"),
            "content_length": self.headers.get("Content-Length"),
        })
        return self.headers.get("Authorization") == "Bearer " + type(self).expected_token

    def do_HEAD(self):
        if not self._authorized():
            return self._respond(403)
        key = self._key()
        if key not in type(self).files:
            return self._respond(404)
        data = type(self).files[key]
        self._respond(200, etag=self._etag(data))

    def do_GET(self):
        if not self._authorized():
            return self._respond(403)
        key = self._key()
        if key not in type(self).files:
            return self._respond(404)
        data = type(self).files[key]
        self._respond(200, data, self._etag(data))

    def do_PUT(self):
        if not self._authorized():
            return self._respond(403)
        if self.path.startswith("/api/3.0/fs/directories"):
            directory = self.path[len("/api/3.0/fs/directories"):].rstrip("/")
            type(self).directories.add(directory)
            return self._respond(200)
        key = self._key()
        data = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        with type(self).lock:
            current = type(self).files.get(key)
            if self.headers.get("If-None-Match") == "*" and current is not None:
                return self._respond(412)
            if self.headers.get("If-Match") is not None:
                if current is None:
                    return self._respond(404)
                if self.headers.get("If-Match") != self._etag(current):
                    return self._respond(412)
            elif self.headers.get("If-None-Match") != "*":
                return self._respond(428)
            type(self).files[key] = data
            etag = self._etag(data)
        self._respond(200, etag=etag)


class RetryOnceAdapter(LocalFixtureStorageAdapter):
    """Inject one failure after a model delta has been written."""

    def __init__(self, root_dir):
        super().__init__(root_dir)
        self.failed = False

    def write_immutable_bytes(self, rel_path: str, data: bytes) -> None:
        if rel_path.endswith("/optimizer.pt") and not self.failed:
            self.failed = True
            raise RuntimeError("simulated interruption before optimizer write")
        return super().write_immutable_bytes(rel_path, data)


class CheckpointV2Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.adapter = LocalFixtureStorageAdapter(self.temp.name)
        self.sync = IncrementalCheckpointSync(self.adapter, live_promotion_enabled=True)
        self.base = {
            "weight": torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32),
            "bf16": torch.tensor([0.5, -1.25], dtype=torch.bfloat16),
            "scale": torch.tensor(0.02, dtype=torch.float32),
        }
        self.base_manifest = self.sync.init_base_checkpoint("v0", self.base)

    def tearDown(self):
        self.temp.cleanup()

    @staticmethod
    def optimizer_state():
        return {
            "state": {
                "step": torch.tensor(1, dtype=torch.int64),
                "exp_avg": torch.tensor([0.1, 0.2, 0.3]),
            },
            "param_groups": [{"lr": 0.001, "betas": [0.9, 0.999]}],
        }

    @staticmethod
    def rng_state():
        return {"torch_cpu": torch.tensor([1, 2, 3], dtype=torch.uint8)}

    def candidate(self, version: str, weight_value: float):
        return self.sync.save_delta_checkpoint(
            version=version,
            parent_version="v0",
            modified_tensors={"weight": torch.tensor([weight_value, 2.0, 3.0])},
            expanded_tensors={"expansion.new": torch.tensor([[0.0, 0.5]])},
            optimizer_state=self.optimizer_state(),
            rng_state=self.rng_state(),
            training_step=7,
            architecture_metadata={"bank_count": 28, "hidden_dim": 16},
            scientific_acceptance=True,
            acceptance_receipt_id=f"receipt-{version}",
            author_agent="frontier-coordinator",
        )

    def signed_receipt(self, manifest, receipt_id: str | None = None, candidate_hash: str | None = None):
        return AcceptanceReceipt.create(
            receipt_id=receipt_id or manifest.acceptance_receipt_id,
            candidate_version=manifest.version,
            candidate_reconstructed_sha256=candidate_hash or manifest.reconstructed_sha256,
            parent_version=manifest.parent_version or "",
            parent_sha256=manifest.parent_sha256,
            heldout_gain_pp=0.5,
            retention_ce_delta=0.01,
            signing_key=b"checkpoint-test-key",
        )

    def test_exact_model_optimizer_rng_restore_and_incremental_upload(self):
        manifest = self.candidate("v1", 4.0)
        restored = self.sync.restore_training_state("v1")
        self.assertEqual(restored["weights"]["weight"].tolist(), [4.0, 2.0, 3.0])
        self.assertEqual(restored["weights"]["expansion.new"].tolist(), [[0.0, 0.5]])
        self.assertTrue(torch.equal(
            restored["optimizer_state"]["state"]["exp_avg"],
            torch.tensor([0.1, 0.2, 0.3]),
        ))
        self.assertEqual(restored["optimizer_state"]["param_groups"][0]["lr"], 0.001)
        self.assertTrue(torch.equal(restored["rng_state"]["torch_cpu"], self.rng_state()["torch_cpu"]))
        self.assertEqual(manifest.training_step, 7)
        self.assertEqual(manifest.architecture_metadata["bank_count"], 28)
        self.assertTrue((Path(self.temp.name) / "versions/v0/weights.pt").is_file())
        self.assertFalse((Path(self.temp.name) / "versions/v1/weights.pt").exists())

    def test_fresh_execution_adapter_restores_exact_same_checkpoint(self):
        self.candidate("v1", 4.0)
        second_execution = IncrementalCheckpointSync(
            LocalFixtureStorageAdapter(self.temp.name),
            live_promotion_enabled=True,
        )
        restored = second_execution.restore_training_state("v1")
        self.assertEqual(_tensor_dict_sha256(restored["weights"]),
                         _tensor_dict_sha256(self.sync.reconstruct_checkpoint("v1")))
        self.assertTrue(torch.equal(
            restored["optimizer_state"]["state"]["step"], torch.tensor(1)
        ))

    def test_base_is_immutable_and_same_registration_is_idempotent(self):
        original = _tensor_dict_sha256(self.sync.reconstruct_checkpoint("v0"))
        again = self.sync.init_base_checkpoint("v0", self.base)
        self.assertEqual(again.reconstructed_sha256, self.base_manifest.reconstructed_sha256)
        with self.assertRaises(ImmutableVersionError):
            self.sync.init_base_checkpoint("new-base", {"weight": torch.tensor([99.0])})
        self.assertEqual(_tensor_dict_sha256(self.sync.reconstruct_checkpoint("v0")), original)
        self.assertEqual(self.sync.get_active_version()["active_version"], "v0")

    def test_scalar_bfloat_and_quantized_tensor_hashes_are_supported(self):
        values = {
            "scalar": torch.tensor(0.125, dtype=torch.float32),
            "bf16": torch.tensor([1.5, -0.25], dtype=torch.bfloat16),
            "quantized": torch.quantize_per_tensor(
                torch.tensor([0.5, -1.0]), scale=0.1, zero_point=0, dtype=torch.qint8
            ),
        }
        digest = _tensor_dict_sha256(values)
        self.assertEqual(len(digest), 64)
        self.assertEqual(digest, _tensor_dict_sha256(values))

    def test_interrupted_incremental_write_resumes_from_identical_delta(self):
        self.temp.cleanup()
        self.temp = tempfile.TemporaryDirectory()
        adapter = RetryOnceAdapter(self.temp.name)
        sync = IncrementalCheckpointSync(adapter, live_promotion_enabled=True)
        sync.init_base_checkpoint("v0", self.base)
        kwargs = dict(
            version="v1",
            parent_version="v0",
            modified_tensors={"weight": torch.tensor([7.0, 2.0, 3.0])},
            expanded_tensors={"expansion.new": torch.tensor([[0.5]])},
            optimizer_state=self.optimizer_state(),
            rng_state=self.rng_state(),
            scientific_acceptance=True,
            acceptance_receipt_id="receipt-v1",
        )
        with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
            sync.save_delta_checkpoint(**kwargs)
        manifest = sync.save_delta_checkpoint(**kwargs)
        self.assertEqual(manifest.status, "CANDIDATE")
        self.assertEqual(sync.reconstruct_checkpoint("v1")["weight"].tolist(), [7.0, 2.0, 3.0])
        self.assertIsNotNone(sync.restore_training_state("v1")["optimizer_state"])

    def test_different_duplicate_delta_cannot_overwrite_candidate_artifact(self):
        self.candidate("v1", 4.0)
        with self.assertRaises(ImmutableVersionError):
            self.candidate("v1", 5.0)

    def test_delta_corruption_is_detected_before_reconstruction(self):
        self.candidate("v1", 4.0)
        delta = Path(self.temp.name) / "versions/v1/delta.pt"
        delta.write_bytes(delta.read_bytes() + b"tamper")
        with self.assertRaises(CheckpointSyncError):
            self.sync.reconstruct_checkpoint("v1")

    def test_signed_hmac_receipt_promotes_exact_direct_child(self):
        manifest = self.candidate("v1", 4.0)
        receipt = self.signed_receipt(manifest)
        promoted = self.sync.promote_candidate(
            "v1", expected_active_version="v0", promoter="frontier-coordinator",
            receipt=receipt, signing_key=b"checkpoint-test-key",
        )
        self.assertEqual(promoted.status, "PROMOTED")
        active = self.sync.get_active_version()
        self.assertEqual(active["active_version"], "v1")
        self.assertEqual(active["generation"], 1)
        self.assertEqual(active["sha256"], manifest.reconstructed_sha256)

    def test_tampered_or_unbound_hmac_receipt_is_rejected(self):
        manifest = self.candidate("v1", 4.0)
        bad_hash = self.signed_receipt(manifest, candidate_hash="0" * 64)
        with self.assertRaisesRegex(UnauthorizedPromotionError, "hash binding"):
            self.sync.promote_candidate(
                "v1", "v0", "frontier-coordinator",
                receipt=bad_hash, signing_key=b"checkpoint-test-key",
            )
        wrong_id = self.signed_receipt(manifest, receipt_id="not-the-manifest-id")
        with self.assertRaisesRegex(UnauthorizedPromotionError, "hash binding"):
            self.sync.promote_candidate(
                "v1", "v0", "frontier-coordinator",
                receipt=wrong_id, signing_key=b"checkpoint-test-key",
            )
        with self.assertRaises(UnauthorizedPromotionError):
            self.sync.promote_candidate(
                "v1", "v0", "rogue-agent",
                receipt=self.signed_receipt(manifest), signing_key=b"checkpoint-test-key",
            )

    def test_two_concurrent_candidates_cannot_both_promote(self):
        candidates = [self.candidate("v1a", 4.0), self.candidate("v1b", 5.0)]
        barrier = threading.Barrier(2)
        outcomes = []
        lock = threading.Lock()

        def promote(manifest):
            receipt = self.signed_receipt(manifest)
            barrier.wait()
            try:
                value = self.sync.promote_candidate(
                    manifest.version, "v0", "frontier-coordinator",
                    receipt=receipt, signing_key=b"checkpoint-test-key",
                )
                outcome = ("promoted", value.version)
            except CASConflictError:
                outcome = ("conflict", manifest.version)
            with lock:
                outcomes.append(outcome)

        threads = [threading.Thread(target=promote, args=(m,)) for m in candidates]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)
        self.assertTrue(all(not thread.is_alive() for thread in threads))
        self.assertEqual(sum(kind == "promoted" for kind, _ in outcomes), 1)
        self.assertEqual(sum(kind == "conflict" for kind, _ in outcomes), 1)
        self.assertEqual(self.sync.get_active_version()["generation"], 1)

    def test_rollback_is_guarded_and_prevents_aba_repromotion(self):
        manifest = self.candidate("v1", 4.0)
        receipt = self.signed_receipt(manifest)
        self.sync.promote_candidate(
            "v1", "v0", "frontier-coordinator",
            receipt=receipt, signing_key=b"checkpoint-test-key",
        )
        rolled = self.sync.rollback_to_version("v0", promoter="frontier-coordinator")
        self.assertEqual(rolled["active_version"], "v0")
        self.assertEqual(rolled["generation"], 2)
        with self.assertRaises(CASConflictError):
            self.sync.promote_candidate(
                "v1", "v0", "frontier-coordinator",
                receipt=receipt, signing_key=b"checkpoint-test-key",
            )

    def test_rollback_cannot_target_an_unrelated_candidate_and_default_is_disabled(self):
        self.candidate("side", 9.0)
        with self.assertRaises(UnauthorizedPromotionError):
            self.sync.rollback_to_version("side", promoter="frontier-coordinator")
        disabled = IncrementalCheckpointSync(self.adapter)
        with self.assertRaises(UnauthorizedPromotionError):
            disabled.rollback_to_version("v0", promoter="frontier-coordinator")

    def test_corrupted_active_pointer_fails_closed(self):
        active = self.sync.get_active_version()
        self.adapter.compare_and_swap_bytes(
            self.sync.ACTIVE_POINTER, active["etag"], b"{corrupt"
        )
        with self.assertRaises(CorruptedManifestError):
            self.sync.get_active_version()

    def test_local_adapter_rejects_absolute_and_traversal_paths(self):
        for path in ("../escape", "/etc/passwd", "versions/../active_pointer.json", "versions//bad"):
            with self.assertRaises(ValueError):
                self.adapter.read_bytes(path)


class DatabricksFilesApiV3Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        FilesApiV3Handler.files = {}
        FilesApiV3Handler.directories = set()
        FilesApiV3Handler.seen = []
        FilesApiV3Handler.lock = threading.Lock()
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), FilesApiV3Handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.host = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)

    def setUp(self):
        FilesApiV3Handler.files = {}
        FilesApiV3Handler.directories = set()
        FilesApiV3Handler.seen = []
        FilesApiV3Handler.lock = threading.Lock()
        self.adapter = DatabricksVolumeStorageAdapter(
            "/Volumes/main/default/vincent-checkpoints",
            regional_host=self.host,
            token=FilesApiV3Handler.expected_token,
            allow_insecure_localhost=True,
        )

    def test_files_api_v3_immutable_create_read_and_etag_cas(self):
        self.adapter.write_immutable_bytes("versions/v0/manifest.json", b"base")
        # A second upload under the same parent verifies directory PUT is idempotent.
        self.adapter.write_immutable_bytes("versions/v0/metadata.json", b"schema-v1")
        data, etag = self.adapter.read_with_etag("versions/v0/manifest.json")
        self.assertEqual(data, b"base")
        self.assertTrue(etag)
        self.assertTrue(self.adapter.exists("versions/v0/manifest.json"))
        with self.assertRaises(ImmutableVersionError):
            self.adapter.write_immutable_bytes("versions/v0/manifest.json", b"overwrite")
        new_etag = self.adapter.compare_and_swap_bytes("versions/v0/manifest.json", etag, b"next")
        self.assertNotEqual(new_etag, etag)
        with self.assertRaises(CASConflictError):
            self.adapter.compare_and_swap_bytes("versions/v0/manifest.json", etag, b"stale")
        self.assertEqual(self.adapter.read_bytes("versions/v0/manifest.json"), b"next")
        self.assertTrue(all(
            row["authorization"] == "Bearer " + FilesApiV3Handler.expected_token
            for row in FilesApiV3Handler.seen
        ))
        self.assertTrue(all(
            row["path"].startswith("/api/3.0/fs/files/Volumes/main/default/vincent-checkpoints/")
            or row["path"].startswith("/api/3.0/fs/directories/Volumes/main/default/vincent-checkpoints/")
            for row in FilesApiV3Handler.seen
        ))
        self.assertIn(
            "/Volumes/main/default/vincent-checkpoints/versions/v0",
            FilesApiV3Handler.directories,
        )
        self.assertTrue(any(row["if_none_match"] == "*" for row in FilesApiV3Handler.seen))
        self.assertTrue(any(row["if_match"] == etag for row in FilesApiV3Handler.seen))
        with self.assertRaises(CASConflictError):
            self.adapter.compare_and_swap_bytes("versions/missing/active.json", etag, b"lost")
        self.assertTrue(all(
            row["content_length"] is not None
            for row in FilesApiV3Handler.seen
            if row["method"] == "PUT" and "/fs/files/" in row["path"]
        ))

    def test_adapter_never_falls_back_to_inference_token(self):
        with patch.dict(os.environ, {"DATABRICKS_TOKEN": "inference-only"}, clear=True):
            adapter = DatabricksVolumeStorageAdapter(
                "/Volumes/main/default/vincent-checkpoints",
                regional_host=self.host,
                allow_insecure_localhost=True,
            )
            with self.assertRaisesRegex(RuntimeError, "DATABRICKS_CHECKPOINT_TOKEN"):
                adapter.exists("active_pointer.json")

    def test_production_host_requires_regional_https_and_volume_scope_is_fixed(self):
        with self.assertRaises(ValueError):
            DatabricksVolumeStorageAdapter(
                "/Volumes/main/default/vincent-checkpoints",
                regional_host=self.host,
                token="scoped",
            )
        with self.assertRaises(ValueError):
            DatabricksVolumeStorageAdapter(
                "/Volumes/main/default/vincent-checkpoints",
                regional_host="https://example.databricks.com",
                token="scoped",
            )
        regional = DatabricksVolumeStorageAdapter(
            "/Volumes/main/default/vincent-checkpoints",
            regional_host="https://1234567890123456.storage.us-west-2.cloud.databricks.com",
            token="scoped",
        )
        self.assertIn(
            "1234567890123456.storage.us-west-2.cloud.databricks.com/api/3.0/fs/files",
            regional._url("versions/v0/manifest.json"),
        )
        with self.assertRaises(ValueError):
            regional._url("../other-volume/secret")
        self.assertEqual(FilesApiV3Handler.files, {})

    def test_http_etag_cas_allows_only_one_concurrent_writer(self):
        self.adapter.write_immutable_bytes("active_pointer.json", b"generation-0")
        _, etag = self.adapter.read_with_etag("active_pointer.json")
        barrier = threading.Barrier(2)
        results = []
        results_lock = threading.Lock()

        def write(payload):
            barrier.wait(timeout=5)
            try:
                self.adapter.compare_and_swap_bytes("active_pointer.json", etag, payload)
                result = "success"
            except CASConflictError:
                result = "412-conflict"
            with results_lock:
                results.append((payload, result))

        threads = [
            threading.Thread(target=write, args=(payload,))
            for payload in (b"writer-a", b"writer-b")
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)
        self.assertTrue(all(not thread.is_alive() for thread in threads))
        self.assertEqual(sorted(result for _, result in results), ["412-conflict", "success"])
        winner = next(payload for payload, result in results if result == "success")
        self.assertEqual(
            FilesApiV3Handler.files[
                "/Volumes/main/default/vincent-checkpoints/active_pointer.json"
            ],
            winner,
        )
        self.assertEqual(
            sum(1 for row in FilesApiV3Handler.seen
                if row["path"].endswith("/active_pointer.json")
                and row["method"] == "PUT" and row["if_match"] == etag),
            2,
        )


if __name__ == "__main__":
    unittest.main()


# Include the isolated Files API 2.0 / Delta pointer contracts in the main v2 CI lane.
from test_delta_checkpoint_store import DeltaVolumeStorageAdapterTests  # noqa: F401
