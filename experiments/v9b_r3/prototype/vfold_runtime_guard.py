"""Fail-closed validation and dispatch for persisted Vincent CPU operator artifacts.

This module does not itself load private checkpoints. It validates an already exported,
versioned compiled-operator artifact before a future native C backend is opened.
The legacy E1 binary is ABI v1 and is deliberately rejected by this v2 contract.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import stat
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping

SCHEMA = "vincent.cpu_operator_manifest"
MANIFEST_VERSION = 2
RUNTIME_ABI = "vincent-vfold-2"
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_ALLOWED_PRECISIONS = {"fp32", "bf16", "int8"}


class ArtifactError(ValueError):
    """Raised when an operator artifact or execution request is unsafe."""


def _regular_file(path: Path, label: str) -> Path:
    try:
        st = path.lstat()
    except OSError as exc:
        raise ArtifactError(f"{label} is unavailable") from exc
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise ArtifactError(f"{label} must be a regular non-symlink file")
    return path


def sha256_file(path: Path, *, chunk_bytes: int = 1 << 20) -> str:
    if chunk_bytes < 4096:
        raise ValueError("chunk_bytes must be at least 4096")
    _regular_file(path, "artifact")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            chunk = stream.read(chunk_bytes)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def validate_topology(topology: Mapping[str, Any]) -> dict[str, int]:
    required = ("vocab_size", "d_model", "num_heads", "head_dim",
                "kv_latent_dim", "num_layers", "max_seq_len")
    result: dict[str, int] = {}
    for key in required:
        value = topology.get(key)
        if isinstance(value, bool) or not isinstance(value, int):
            raise ArtifactError(f"invalid topology field: {key}")
        result[key] = value
    bounds = {
        "vocab_size": (2, 1_000_000),
        "d_model": (128, 128),
        "num_heads": (1, 4),
        "head_dim": (32, 32),
        "kv_latent_dim": (1, 512),
        "num_layers": (1, 8),
        "max_seq_len": (1, 4096),
    }
    for key, (lo, hi) in bounds.items():
        if not lo <= result[key] <= hi:
            raise ArtifactError(f"unsupported {key}: {result[key]}")
    if result["num_heads"] * result["head_dim"] != result["d_model"]:
        raise ArtifactError("head topology mismatch")
    return result


def write_manifest(
    artifact_path: str | os.PathLike[str],
    manifest_path: str | os.PathLike[str],
    *,
    topology: Mapping[str, Any],
    precision: str,
    artifact_format: str = "vfold-export-raw-v1",
    runtime_abi: str = RUNTIME_ABI,
    backend: str = "torch_cpu",
    runtime_library: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    artifact = _regular_file(Path(artifact_path), "compiled operator artifact")
    target = Path(manifest_path)
    if target.resolve().parent != artifact.resolve().parent:
        raise ArtifactError("manifest and artifact must share a directory")
    if precision not in _ALLOWED_PRECISIONS:
        raise ArtifactError("unsupported precision")
    if runtime_abi != RUNTIME_ABI:
        raise ArtifactError("unsupported runtime ABI")
    if backend not in {"avx512", "avx2", "scalar", "torch_cpu"}:
        raise ArtifactError("unsupported backend")
    if backend != "torch_cpu" and runtime_library is None:
        raise ArtifactError("compiled C backend requires a runtime library")
    if target == artifact:
        raise ArtifactError("manifest path must differ from operator artifact path")
    topology_ok = validate_topology(topology)
    item: dict[str, Any] = {
        "schema": SCHEMA,
        "manifest_version": MANIFEST_VERSION,
        "runtime_abi": runtime_abi,
        "artifact_format": artifact_format,
        "precision": precision,
        "backend": backend,
        "topology": topology_ok,
        "artifact": {
            "filename": artifact.name,
            "size_bytes": artifact.stat().st_size,
            "sha256": sha256_file(artifact),
        },
    }
    if runtime_library is not None:
        lib = _regular_file(Path(runtime_library), "runtime library")
        if lib.resolve().parent != artifact.resolve().parent:
            raise ArtifactError("runtime library must be colocated with its manifest")
        item["runtime_library"] = {
            "filename": lib.name,
            "size_bytes": lib.stat().st_size,
            "sha256": sha256_file(lib),
        }
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=".manifest-", suffix=".tmp", dir=target.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(item, stream, sort_keys=True, separators=(",", ":"))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, target)
    except Exception:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise
    return item


def _verify_entry(directory: Path, entry: Any, label: str) -> Path:
    if not isinstance(entry, dict):
        raise ArtifactError(f"missing {label} metadata")
    filename = entry.get("filename")
    if not isinstance(filename, str) or not filename or Path(filename).name != filename:
        raise ArtifactError(f"invalid {label} filename")
    size = entry.get("size_bytes")
    digest = entry.get("sha256")
    if isinstance(size, bool) or not isinstance(size, int) or size < 1:
        raise ArtifactError(f"invalid {label} size")
    if not isinstance(digest, str) or not _SHA256.fullmatch(digest):
        raise ArtifactError(f"invalid {label} digest")
    path = _regular_file(directory / filename, label)
    if path.stat().st_size != size:
        raise ArtifactError(f"{label} size mismatch")
    if sha256_file(path) != digest:
        raise ArtifactError(f"{label} digest mismatch")
    return path


def verify_manifest(
    manifest_path: str | os.PathLike[str],
    *,
    expected_manifest_sha256: str | None = None,
) -> dict[str, Any]:
    manifest_file = _regular_file(Path(manifest_path), "manifest")
    if expected_manifest_sha256 is not None:
        if not _SHA256.fullmatch(expected_manifest_sha256):
            raise ArtifactError("invalid trusted manifest digest")
        if sha256_file(manifest_file) != expected_manifest_sha256:
            raise ArtifactError("manifest digest mismatch")
    try:
        data = json.loads(manifest_file.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ArtifactError("manifest is unreadable or invalid JSON") from exc
    if not isinstance(data, dict):
        raise ArtifactError("manifest must be an object")
    if data.get("schema") != SCHEMA or data.get("manifest_version") != MANIFEST_VERSION:
        raise ArtifactError("manifest schema/version mismatch")
    if data.get("runtime_abi") != RUNTIME_ABI:
        raise ArtifactError("runtime ABI mismatch")
    if data.get("precision") not in _ALLOWED_PRECISIONS:
        raise ArtifactError("unsupported precision")
    if data.get("backend") not in {"avx512", "avx2", "scalar", "torch_cpu"}:
        raise ArtifactError("unsupported backend")
    topology = validate_topology(data.get("topology", {}))
    directory = manifest_file.parent
    artifact = _verify_entry(directory, data.get("artifact"), "compiled operator artifact")
    library_entry = data.get("runtime_library")
    library = _verify_entry(directory, library_entry, "runtime library") if library_entry is not None else None
    return {
        "manifest": data,
        "topology": topology,
        "artifact_path": artifact,
        "runtime_library_path": library,
    }


def cpu_features(cpuinfo_path: str | os.PathLike[str] = "/proc/cpuinfo") -> frozenset[str]:
    """Read Linux CPU flags without importing a native library or executing ISA probes."""
    path = Path(cpuinfo_path)
    try:
        raw = path.read_text(encoding="utf-8", errors="ignore").lower()
    except OSError:
        raw = ""
    found: set[str] = set()
    for line in raw.splitlines():
        if line.startswith(("flags", "features")) and ":" in line:
            found.update(line.split(":", 1)[1].split())
    return frozenset(found)


def select_backend(
    features: Iterable[str],
    *,
    avx512_library: bool,
    avx2_library: bool,
    scalar_library: bool,
) -> str:
    flags = set(features)
    if avx512_library and {"avx512f", "avx512bw"} <= flags:
        return "avx512"
    if avx2_library and "avx2" in flags:
        return "avx2"
    if scalar_library:
        return "scalar"
    return "torch_cpu"


def admitted_threads(requested: int | None = None) -> int:
    """Admit threads against the current process CPU affinity, never host-wide CPU count."""
    if hasattr(os, "sched_getaffinity"):
        available = len(os.sched_getaffinity(0))
    else:
        available = os.cpu_count() or 1
    available = max(1, available)
    if requested is None:
        return available
    if isinstance(requested, bool) or not isinstance(requested, int) or requested < 1:
        raise ArtifactError("thread count must be a positive integer")
    if requested > available:
        raise ArtifactError(f"requested {requested} threads exceeds process affinity {available}")
    return requested


def validate_request(
    token_ids: Iterable[int],
    *,
    topology: Mapping[str, Any],
    max_new_tokens: int = 0,
) -> list[int]:
    cfg = validate_topology(topology)
    ids = list(token_ids)
    if not ids:
        raise ArtifactError("prompt must not be empty")
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 0:
        raise ArtifactError("max_new_tokens must be a non-negative integer")
    if len(ids) + max_new_tokens > cfg["max_seq_len"]:
        raise ArtifactError("prompt plus generation exceeds context capacity")
    for token in ids:
        if isinstance(token, bool) or not isinstance(token, int):
            raise ArtifactError("token IDs must be integers")
        if token < 0 or token >= cfg["vocab_size"]:
            raise ArtifactError("token ID outside vocabulary")
    return ids


@contextmanager
def verified_private_artifact(
    manifest_path: str | os.PathLike[str],
    *,
    expected_manifest_sha256: str,
) -> Iterator[Path]:
    """Yield a mode-0600 private copy independently checked against the trusted manifest."""
    verified = verify_manifest(
        manifest_path,
        expected_manifest_sha256=expected_manifest_sha256,
    )
    source = verified["artifact_path"]
    entry = verified["manifest"]["artifact"]
    expected_size = int(entry["size_bytes"])
    expected_digest = str(entry["sha256"])
    with tempfile.TemporaryDirectory(prefix="vincent-vfold-") as directory:
        target = Path(directory) / "operators.bin"
        src_fd = os.open(source, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        dst_fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        copied = 0
        digest = hashlib.sha256()
        try:
            before = os.fstat(src_fd)
            if not stat.S_ISREG(before.st_mode) or before.st_size != expected_size:
                raise ArtifactError("source operator artifact changed before private copy")
            while True:
                chunk = os.read(src_fd, 1 << 20)
                if not chunk:
                    break
                digest.update(chunk)
                copied += len(chunk)
                view = memoryview(chunk)
                offset = 0
                while offset < len(view):
                    written = os.write(dst_fd, view[offset:])
                    if written <= 0:
                        raise ArtifactError("short private artifact write")
                    offset += written
            os.fsync(dst_fd)
            after = os.fstat(src_fd)
            if (after.st_size != before.st_size or
                    after.st_mtime_ns != before.st_mtime_ns or
                    after.st_ctime_ns != before.st_ctime_ns):
                raise ArtifactError("source operator artifact changed during private copy")
            if copied != expected_size or digest.hexdigest() != expected_digest:
                raise ArtifactError("private operator artifact digest mismatch")
        finally:
            os.close(src_fd)
            os.close(dst_fd)
        yield target


def c_abi_missing(library: Any) -> list[str]:
    """Return missing hardened entry points. Legacy E1 libraries fail closed."""
    required = (
        "vf_load_checked",
        "vf_model_free",
        "vf_cache_new_checked",
        "vf_cache_reset_checked",
        "vf_cache_free_checked",
        "vf_step_checked",
        "vf_set_threads_checked",
        "vf_runtime_abi_version",
        "vf_backend_name",
        "vf_cpu_supports_avx512",
    )
    return [name for name in required if not hasattr(library, name)]


def load_verified_runtime(
    manifest_path: str | os.PathLike[str],
    *,
    expected_manifest_sha256: str,
    features: Iterable[str] | None = None,
):
    """Verify a trusted manifest, artifacts and ABI before loading any native library."""
    verified = verify_manifest(
        manifest_path,
        expected_manifest_sha256=expected_manifest_sha256,
    )
    manifest = verified["manifest"]
    library_path = verified["runtime_library_path"]
    flags = cpu_features() if features is None else frozenset(features)
    backend = select_backend(
        flags,
        avx512_library=bool(library_path and manifest.get("backend") == "avx512"),
        avx2_library=bool(library_path and manifest.get("backend") == "avx2"),
        scalar_library=bool(library_path and manifest.get("backend") == "scalar"),
    )
    if backend == "torch_cpu":
        return {"backend": backend, **verified}
    # Loading is deliberately delayed until the artifact and ISA have been admitted.
    import ctypes
    library = ctypes.CDLL(str(library_path))
    missing = c_abi_missing(library)
    if missing:
        raise ArtifactError(f"hardened runtime ABI is incomplete: {', '.join(missing)}")
    library.vf_runtime_abi_version.restype = ctypes.c_int
    library.vf_backend_name.restype = ctypes.c_char_p
    library.vf_cpu_supports_avx512.restype = ctypes.c_int
    if library.vf_runtime_abi_version() != 2:
        raise ArtifactError("native runtime ABI version mismatch")
    native_backend = library.vf_backend_name()
    if not native_backend or native_backend.decode("ascii", errors="strict") != backend:
        raise ArtifactError("native runtime backend does not match the trusted manifest")
    if backend == "avx512" and library.vf_cpu_supports_avx512() != 1:
        raise ArtifactError("native AVX-512 backend is not supported by this CPU")
    return {"backend": backend, "library": library, **verified}
