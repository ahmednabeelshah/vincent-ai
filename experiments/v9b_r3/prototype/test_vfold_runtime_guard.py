from __future__ import annotations

import hashlib
import json
import os
import tempfile
import unittest
from unittest import mock
from pathlib import Path

from experiments.v9b_r3.prototype.vfold_runtime_guard import (
    ArtifactError,
    admitted_threads,
    c_abi_missing,
    select_backend,
    validate_request,
    verified_private_artifact,
    verify_manifest,
    write_manifest,
    load_verified_runtime,
)

TOPOLOGY = {
    "vocab_size": 777,
    "d_model": 128,
    "num_heads": 4,
    "head_dim": 32,
    "kv_latent_dim": 64,
    "num_layers": 3,
    "max_seq_len": 512,
}


class VFoldRuntimeGuardTests(unittest.TestCase):
    def test_manifest_roundtrip_and_sha256(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            artifact = root / "operators.bin"
            artifact.write_bytes(b"synthetic-only-artifact")
            manifest = root / "operators.manifest.json"
            value = write_manifest(artifact, manifest, topology=TOPOLOGY, precision="fp32")
            verified = verify_manifest(manifest)
            self.assertEqual(value["artifact"]["sha256"], hashlib.sha256(artifact.read_bytes()).hexdigest())
            self.assertEqual(verified["artifact_path"], artifact)
            self.assertEqual(verified["topology"]["max_seq_len"], 512)
            digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
            self.assertEqual(verify_manifest(manifest, expected_manifest_sha256=digest)["topology"], TOPOLOGY)
            with self.assertRaises(ArtifactError):
                verify_manifest(manifest, expected_manifest_sha256="0" * 64)

    def test_verified_private_copy_matches_manifest_and_is_private(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            artifact = root / "operators.bin"
            artifact.write_bytes(b"synthetic-private-copy")
            manifest = root / "operators.manifest.json"
            write_manifest(artifact, manifest, topology=TOPOLOGY, precision="fp32")
            trusted = hashlib.sha256(manifest.read_bytes()).hexdigest()
            with verified_private_artifact(manifest, expected_manifest_sha256=trusted) as private:
                self.assertEqual(private.read_bytes(), artifact.read_bytes())
                self.assertEqual(private.stat().st_mode & 0o777, 0o600)

    def test_digest_mismatch_fails_closed(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            artifact = root / "operators.bin"
            artifact.write_bytes(b"synthetic-only-artifact")
            manifest = root / "operators.manifest.json"
            write_manifest(artifact, manifest, topology=TOPOLOGY, precision="fp32")
            artifact.write_bytes(b"changed")
            with self.assertRaises(ArtifactError):
                verify_manifest(manifest)

    def test_path_traversal_and_symlink_fail_closed(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            artifact = root / "operators.bin"
            artifact.write_bytes(b"safe")
            manifest = root / "operators.manifest.json"
            value = write_manifest(artifact, manifest, topology=TOPOLOGY, precision="fp32")
            value["artifact"]["filename"] = "../operators.bin"
            manifest.write_text(json.dumps(value), encoding="utf-8")
            with self.assertRaises(ArtifactError):
                verify_manifest(manifest)
            manifest.unlink()
            outside = root / "outside.bin"
            outside.write_bytes(b"outside")
            artifact.unlink()
            artifact.symlink_to(outside)
            with self.assertRaises(ArtifactError):
                write_manifest(artifact, manifest, topology=TOPOLOGY, precision="fp32")

    def test_unsupported_shapes_and_request_bounds(self):
        for field, value in (("d_model", 256), ("max_seq_len", 8192), ("kv_latent_dim", 513)):
            bad = dict(TOPOLOGY)
            bad[field] = value
            with self.assertRaises(ArtifactError):
                validate_request([1, 2], topology=bad)
        with self.assertRaises(ArtifactError):
            validate_request([1, 2], topology=TOPOLOGY, max_new_tokens=511)
        with self.assertRaises(ArtifactError):
            validate_request([TOPOLOGY["vocab_size"]], topology=TOPOLOGY)
        with self.assertRaises(ArtifactError):
            validate_request([True], topology=TOPOLOGY)

    def test_isa_dispatch_prefers_best_available_portable_backend(self):
        self.assertEqual(select_backend({"avx512f", "avx512bw", "avx2"},
                                        avx512_library=True, avx2_library=True, scalar_library=True), "avx512")
        self.assertEqual(select_backend({"avx2"},
                                        avx512_library=True, avx2_library=True, scalar_library=True), "avx2")
        self.assertEqual(select_backend(set(),
                                        avx512_library=True, avx2_library=True, scalar_library=True), "scalar")
        self.assertEqual(select_backend(set(),
                                        avx512_library=True, avx2_library=False, scalar_library=False), "torch_cpu")

    def test_thread_admission_respects_process_affinity(self):
        available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
        self.assertEqual(admitted_threads(1), 1)
        with self.assertRaises(ArtifactError):
            admitted_threads(available + 1)
        with self.assertRaises(ArtifactError):
            admitted_threads(0)

    def test_native_abi_identity_is_required_and_verified(self):
        class Fn:
            def __init__(self, value):
                self.value = value
                self.restype = None
            def __call__(self, *args):
                return self.value

        class FakeLibrary:
            vf_load_checked = Fn(None)
            vf_model_free = Fn(0)
            vf_cache_new_checked = Fn(None)
            vf_cache_reset_checked = Fn(0)
            vf_cache_free_checked = Fn(0)
            vf_step_checked = Fn(0)
            vf_set_threads_checked = Fn(0)
            vf_runtime_abi_version = Fn(1)
            vf_backend_name = Fn(b"avx512")
            vf_cpu_supports_avx512 = Fn(1)

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            artifact = root / "operators.bin"
            artifact.write_bytes(b"synthetic-only-artifact")
            library = root / "libvfold.so"
            library.write_bytes(b"synthetic-library-placeholder")
            manifest = root / "operators.manifest.json"
            write_manifest(
                artifact, manifest, topology=TOPOLOGY, precision="fp32",
                backend="avx512", runtime_library=library,
            )
            trusted = hashlib.sha256(manifest.read_bytes()).hexdigest()
            with mock.patch("ctypes.CDLL", return_value=FakeLibrary()):
                with self.assertRaises(ArtifactError):
                    load_verified_runtime(
                        manifest, expected_manifest_sha256=trusted,
                        features={"avx512f", "avx512bw"},
                    )

    def test_legacy_c_abi_rejected(self):
        class Legacy:
            def vf_load(self): pass
            def vf_cache_new(self): pass
            def vf_step(self): pass
        missing = c_abi_missing(Legacy())
        self.assertIn("vf_model_free", missing)
        self.assertIn("vf_step_checked", missing)
        self.assertIn("vf_runtime_abi_version", missing)
        self.assertIn("vf_cpu_supports_avx512", missing)
        self.assertGreaterEqual(len(missing), 10)


if __name__ == "__main__":
    unittest.main()
