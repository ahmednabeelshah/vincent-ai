"""Offline and isolated integration contracts for DeltaVolumeStorageAdapter."""
from __future__ import annotations

import base64
import hashlib
import json
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import TestCase, main
from unittest.mock import patch

import torch

from vincent.checkpoint_sync import (
    CASConflictError,
    ImmutableVersionError,
    IncrementalCheckpointSync,
)
from vincent.delta_checkpoint_store import DeltaVolumeStorageAdapter, checkpoint_storage_from_environment


class DatabricksFilesV2Fixture(BaseHTTPRequestHandler):
    files: dict[str, bytes] = {}
    directories: set[str] = set()
    seen: list[dict[str, str]] = []
    lock = threading.Lock()
    expected_basic = "Basic " + base64.b64encode(b"checkpoint-client:checkpoint-secret").decode()
    token = "fixture-access-token"

    def log_message(self, *_args):
        return

    def _reply(self, status: int, payload: bytes = b"", content_type: str = "application/json"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        if payload and self.command != "HEAD":
            self.wfile.write(payload)

    def _authorized(self) -> bool:
        type(self).seen.append({
            "method": self.command,
            "path": self.path,
            "authorization": self.headers.get("Authorization", ""),
        })
        return self.headers.get("Authorization") == "Bearer " + type(self).token

    def do_POST(self):
        type(self).seen.append({
            "method": self.command,
            "path": self.path,
            "authorization": self.headers.get("Authorization", ""),
        })
        if self.path != "/oidc/v1/token":
            return self._reply(404)
        if self.headers.get("Authorization") != type(self).expected_basic:
            return self._reply(401)
        body = urllib.parse.parse_qs(self.rfile.read(int(self.headers.get("Content-Length", "0"))).decode())
        if body.get("scope") != ["files"] or body.get("grant_type") != ["client_credentials"]:
            return self._reply(400)
        return self._reply(200, json.dumps({
            "access_token": type(self).token,
            "token_type": "Bearer",
            "expires_in": 3600,
        }).encode())

    def _path(self):
        return urllib.parse.urlsplit(self.path).path

    def _key(self, prefix: str):
        path = self._path()
        if not path.startswith(prefix):
            return None
        return urllib.parse.unquote(path[len(prefix):])

    def do_PUT(self):
        if not self._authorized():
            return self._reply(403)
        directory = self._key("/api/2.0/fs/directories")
        if directory is not None:
            with type(self).lock:
                type(self).directories.add(directory.rstrip("/"))
            return self._reply(200)
        key = self._key("/api/2.0/fs/files")
        if key is None:
            return self._reply(404)
        payload = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        query = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
        with type(self).lock:
            if query.get("overwrite") == ["false"] and key in type(self).files:
                return self._reply(409, b'{"error_code":"RESOURCE_ALREADY_EXISTS"}')
            type(self).files[key] = payload
        return self._reply(204, b"")

    def do_GET(self):
        if not self._authorized():
            return self._reply(403)
        directory = self._key("/api/2.0/fs/directories")
        if directory is not None:
            directory = directory.rstrip("/")
            with type(self).lock:
                if directory not in type(self).directories:
                    return self._reply(404)
                files = [
                    {"path": path, "is_dir": False, "file_size": len(data)}
                    for path, data in type(self).files.items()
                    if path.rsplit("/", 1)[0] == directory
                ]
            return self._reply(200, json.dumps({"contents": files}).encode())
        key = self._key("/api/2.0/fs/files")
        with type(self).lock:
            payload = type(self).files.get(key)
        if payload is None:
            return self._reply(404)
        return self._reply(200, payload, "application/octet-stream")

    def do_HEAD(self):
        if not self._authorized():
            return self._reply(403)
        key = self._key("/api/2.0/fs/files")
        with type(self).lock:
            exists = key in type(self).files
        return self._reply(200 if exists else 404, b"")


class DeltaVolumeStorageAdapterTests(TestCase):
    @classmethod
    def setUpClass(cls):
        DatabricksFilesV2Fixture.files = {}
        DatabricksFilesV2Fixture.directories = set()
        DatabricksFilesV2Fixture.seen = []
        DatabricksFilesV2Fixture.lock = threading.Lock()
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), DatabricksFilesV2Fixture)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.host = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)

    def setUp(self):
        DatabricksFilesV2Fixture.files = {}
        DatabricksFilesV2Fixture.directories = set()
        DatabricksFilesV2Fixture.seen = []
        DatabricksFilesV2Fixture.lock = threading.Lock()
        self.adapter = DeltaVolumeStorageAdapter(
            volume_base_path="/Volumes/workspace/default/vincent_checkpoint_sync",
            host=self.host,
            client_id="checkpoint-client",
            client_secret="checkpoint-secret",
            allow_insecure_localhost=True,
        )

    def new_adapter(self):
        return DeltaVolumeStorageAdapter(
            volume_base_path="/Volumes/workspace/default/vincent_checkpoint_sync",
            host=self.host,
            client_id="checkpoint-client",
            client_secret="checkpoint-secret",
            allow_insecure_localhost=True,
        )


    def test_environment_factory_selects_remote_adapter_and_fails_closed_on_partial_config(self):
        configured = {
            "DATABRICKS_HOST": "https://workspace.example.databricks.com",
            "DATABRICKS_CHECKPOINT_CLIENT_ID": "checkpoint-client",
            "DATABRICKS_CHECKPOINT_CLIENT_SECRET": "checkpoint-secret",
            "DATABRICKS_CHECKPOINT_VOLUME": "/Volumes/workspace/default/vincent_checkpoint_sync",
        }
        with patch.dict("os.environ", configured, clear=True):
            adapter = checkpoint_storage_from_environment(__import__("pathlib").Path("/tmp/vincent"))
        self.assertIsInstance(adapter, DeltaVolumeStorageAdapter)
        with patch.dict("os.environ", {"DATABRICKS_CHECKPOINT_CLIENT_ID": "checkpoint-client"}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "Partial Databricks checkpoint configuration"):
                checkpoint_storage_from_environment(__import__("pathlib").Path("/tmp/vincent"))

    def test_oauth_is_m2m_narrowly_scoped_and_immutable_volume_writes(self):
        self.adapter.write_immutable_bytes("versions/v0/weights.pt", b"immutable-base")
        self.assertEqual(self.adapter.read_bytes("versions/v0/weights.pt"), b"immutable-base")
        with self.assertRaises(ImmutableVersionError):
            self.adapter.write_immutable_bytes("versions/v0/weights.pt", b"replacement")
        token_requests = [r for r in DatabricksFilesV2Fixture.seen if r["path"] == "/oidc/v1/token"]
        self.assertEqual(len(token_requests), 1)
        self.assertEqual(token_requests[0]["authorization"], DatabricksFilesV2Fixture.expected_basic)
        file_requests = [r for r in DatabricksFilesV2Fixture.seen if r["path"].startswith("/api/2.0/")]
        self.assertTrue(file_requests)
        self.assertTrue(all(
            r["authorization"] == "Bearer " + DatabricksFilesV2Fixture.token
            for r in file_requests
        ))

    def test_delta_log_pointer_serializes_concurrent_writers(self):
        initial = {
            "protocol_version": "2.0.0",
            "active_version": "v0",
            "sha256": "0" * 64,
            "generation": 0,
            "previous_version": None,
        }
        initial_payload = json.dumps(initial, sort_keys=True).encode()
        initial_etag = self.adapter.compare_and_swap_bytes(
            "active_pointer.json", None, initial_payload
        )
        replay_etag = self.adapter.compare_and_swap_bytes(
            "active_pointer.json", None, initial_payload
        )
        self.assertEqual(initial_etag, replay_etag)
        _, etag = self.adapter.read_with_etag("active_pointer.json")
        barrier = threading.Barrier(2)
        results = []
        result_lock = threading.Lock()

        def contender(version: str, digest: str):
            pointer = {
                "protocol_version": "2.0.0",
                "active_version": version,
                "sha256": digest,
                "generation": 1,
                "previous_version": "v0",
            }
            barrier.wait(timeout=5)
            try:
                self.adapter.compare_and_swap_bytes(
                    "active_pointer.json", etag, json.dumps(pointer, sort_keys=True).encode()
                )
                verdict = "committed"
            except CASConflictError:
                verdict = "conflict"
            with result_lock:
                results.append((version, verdict))

        workers = [
            threading.Thread(target=contender, args=("v1", "1" * 64)),
            threading.Thread(target=contender, args=("v2", "2" * 64)),
        ]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(timeout=10)
        self.assertTrue(all(not worker.is_alive() for worker in workers))
        self.assertEqual(sorted(v for _, v in results), ["committed", "conflict"])
        latest, latest_etag = self.adapter.read_with_etag("active_pointer.json")
        self.assertTrue(latest_etag)
        committed = json.loads(latest.decode())
        self.assertIn(committed["active_version"], ("v1", "v2"))
        self.assertEqual(committed["generation"], 1)
        self.assertEqual(len(self.adapter._list_delta_versions()), 2)

    def test_fresh_adapter_restores_incremental_weights_optimizer_and_rng_exactly(self):
        torch.manual_seed(1234)
        base = {
            "block.weight": torch.arange(12, dtype=torch.float32).reshape(3, 4),
            "block.bias": torch.tensor([1.0, 2.0, 3.0]),
        }
        optimizer = {
            "state": {"step": torch.tensor(7), "exp_avg": torch.arange(3, dtype=torch.float32)},
            "param_groups": [{"lr": 0.001, "betas": (0.9, 0.999)}],
        }
        rng = {"torch_cpu": torch.get_rng_state().clone()}
        writer = IncrementalCheckpointSync(self.adapter, live_promotion_enabled=False)
        writer.init_base_checkpoint("v0", base, architecture_metadata={"width": 4})
        writer.save_delta_checkpoint(
            version="v1",
            parent_version="v0",
            modified_tensors={"block.weight": base["block.weight"] + 0.25},
            expanded_tensors={"expansion.extra": torch.tensor([4.0, 5.0])},
            optimizer_state=optimizer,
            rng_state=rng,
            training_step=9,
        )

        # New adapter instance models a fresh runner/process with no in-memory cache.
        reader = IncrementalCheckpointSync(self.new_adapter(), live_promotion_enabled=False)
        restored = reader.restore_training_state("v1")
        expected = dict(base)
        expected["block.weight"] = base["block.weight"] + 0.25
        expected["expansion.extra"] = torch.tensor([4.0, 5.0])
        self.assertEqual(restored["manifest"].training_step, 9)
        self.assertEqual(set(restored["weights"]), set(expected))
        for key in expected:
            self.assertTrue(torch.equal(restored["weights"][key], expected[key]), key)
        self.assertEqual(restored["optimizer_state"]["state"]["step"].item(), 7)
        self.assertTrue(torch.equal(
            restored["optimizer_state"]["state"]["exp_avg"],
            optimizer["state"]["exp_avg"],
        ))
        self.assertTrue(torch.equal(
            restored["rng_state"]["torch_cpu"], rng["torch_cpu"]
        ))
        self.assertFalse(reader.live_promotion_enabled)


if __name__ == "__main__":
    main()
