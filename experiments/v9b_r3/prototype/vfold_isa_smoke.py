"""Check that the checked C ABI is baseline-loadable and reports its AVX-512 gate."""
from __future__ import annotations

import ctypes
import json
import sys

from experiments.v9b_r3.prototype.vfold_runtime_guard import cpu_features, c_abi_missing


def main(library_path: str) -> None:
    library = ctypes.CDLL(library_path)
    missing = c_abi_missing(library)
    if missing:
        raise SystemExit("missing hardened C ABI symbols: " + ",".join(missing))
    library.vf_runtime_abi_version.restype = ctypes.c_int
    library.vf_backend_name.restype = ctypes.c_char_p
    library.vf_cpu_supports_avx512.restype = ctypes.c_int
    library.vf_set_threads_checked.argtypes = [ctypes.c_int]
    library.vf_set_threads_checked.restype = ctypes.c_int

    version = library.vf_runtime_abi_version()
    backend = library.vf_backend_name().decode("ascii")
    native = bool(library.vf_cpu_supports_avx512())
    flags = cpu_features()
    expected = {"avx512f", "avx512bw"} <= flags
    assert version == 2, "runtime ABI version mismatch"
    assert backend == "avx512", "unexpected native backend"
    assert native == expected, "C CPUID result disagrees with Linux CPU flags"
    assert library.vf_set_threads_checked(1) == 0
    print("VFOLD_ISA_GUARD_PASS", json.dumps({
        "abi_version": version,
        "backend": backend,
        "avx512_supported": native,
        "unsupported_cpu_policy": "fail_closed",
    }, sort_keys=True), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
