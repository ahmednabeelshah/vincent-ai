"""Smoke-test the checked AVX-512 runtime ABI against a synthetic exported model."""
from __future__ import annotations

import ctypes
import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np

from experiments.v9b_r3.prototype.vfold_runtime_guard import (
    cpu_features,
    load_verified_runtime,
    sha256_file,
    verified_private_artifact,
    write_manifest,
)


def main(root: str):
    work = Path(root)
    artifact = work / "v_fp32.bin"
    library_path = work / "libvfold_checked.so"
    manifest_path = work / "v_fp32.manifest.json"
    with artifact.open("rb") as stream:
        hdr = struct.unpack("<7i", stream.read(28))
    topology = {
        "vocab_size": hdr[0],
        "num_heads": hdr[1],
        "head_dim": hdr[2],
        "kv_latent_dim": hdr[3],
        "num_layers": hdr[4],
        "max_seq_len": hdr[5],
        "d_model": hdr[1] * hdr[2],
    }
    write_manifest(
        artifact, manifest_path, topology=topology, precision="fp32",
        backend="avx512", runtime_library=library_path,
    )
    trusted_manifest_sha = sha256_file(manifest_path)
    verified = load_verified_runtime(
        manifest_path, expected_manifest_sha256=trusted_manifest_sha,
        features=cpu_features(),
    )
    if verified["backend"] == "torch_cpu":
        print("VFOLD_CHECKED_CPU_FALLBACK_PASS", json.dumps({
            "runtime_backend": "torch_cpu",
            "native_library_loaded": False,
        }, sort_keys=True), flush=True)
        return
    assert verified["backend"] == "avx512"
    lib = verified["library"]
    void = ctypes.c_void_p
    lib.vf_load_checked.argtypes = [ctypes.c_char_p]
    lib.vf_load_checked.restype = void
    lib.vf_model_free.argtypes = [void]
    lib.vf_model_free.restype = ctypes.c_int
    lib.vf_cache_new_checked.argtypes = [void, ctypes.c_int]
    lib.vf_cache_new_checked.restype = void
    lib.vf_cache_reset_checked.argtypes = [void, void]
    lib.vf_cache_reset_checked.restype = ctypes.c_int
    lib.vf_cache_free_checked.argtypes = [void, void]
    lib.vf_cache_free_checked.restype = ctypes.c_int
    lib.vf_step_checked.argtypes = [void, void, ctypes.c_int, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]
    lib.vf_step_checked.restype = ctypes.c_int
    lib.vf_set_threads_checked.argtypes = [ctypes.c_int]
    lib.vf_set_threads_checked.restype = ctypes.c_int

    with verified_private_artifact(
        manifest_path, expected_manifest_sha256=trusted_manifest_sha
    ) as private_artifact:
        model = lib.vf_load_checked(str(private_artifact).encode("utf-8"))
        assert model, "checked loader rejected its private synthetic V9B export"
        cache = lib.vf_cache_new_checked(model, 8)
        assert cache, "checked cache allocation failed"
        assert lib.vf_cache_new_checked(model, 0) is None
        assert lib.vf_set_threads_checked(2) == 0
        logits = np.empty(hdr[0], dtype=np.float32)
        ptr = logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        for token in range(8):
            assert lib.vf_step_checked(model, cache, token, ptr, hdr[0]) == 0
            assert np.isfinite(logits).all()
        assert lib.vf_step_checked(model, cache, 0, ptr, hdr[0]) == -4
        assert lib.vf_step_checked(model, cache, hdr[0], ptr, hdr[0]) == -3
        assert lib.vf_step_checked(model, cache, 0, ptr, hdr[0] - 1) == -3
        assert lib.vf_step_checked(ctypes.c_void_p(1), cache, 0, ptr, hdr[0]) == -2
        assert lib.vf_model_free(model) == -2
        assert lib.vf_cache_reset_checked(model, cache) == 0
        assert lib.vf_cache_free_checked(model, cache) == 0
        assert lib.vf_cache_reset_checked(model, cache) == -2
        assert lib.vf_cache_free_checked(model, cache) == -2
        assert lib.vf_model_free(model) == 0
    print("VFOLD_CHECKED_ABI_PASS", json.dumps({
        "vocab_size": hdr[0], "max_seq_len": hdr[5],
        "capacity_guard": "pass", "owner_guard": "pass",
        "model_and_cache_destroy": "pass", "runtime_backend": verified["backend"],
    }, sort_keys=True), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
