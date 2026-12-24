"""Incremental checkpoint synchronization protocol for GitHub <-> Databricks.

Compatible with ChatGPT, Claude Code, and Databricks Unity Catalog Volumes.
Saves only modified trainable tensors, newly expanded weights, optimizer
states, and metadata. Supports exact reconstruction, integrity hashes,
isolated candidate checkpoints, atomic compare-and-swap promotion, and rollback.
"""

from __future__ import annotations

import abc
import hashlib
import io
import json
import os
import re
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

PROTOCOL_VERSION = "1.0.0"


def _tensor_dict_sha256(tensors: Dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for key in sorted(tensors.keys()):
        h.update(key.encode("utf-8"))
        t = tensors[key].detach().cpu().contiguous()
        h.update(str(t.dtype).encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def _serialize_tensors(tensors: Dict[str, torch.Tensor]) -> bytes:
    buf = io.BytesIO()
    cpu_tensors = {k: v.detach().cpu().clone() for k, v in tensors.items()}
    torch.save(cpu_tensors, buf)
    return buf.getvalue()


def _deserialize_tensors(data: bytes) -> Dict[str, torch.Tensor]:
    buf = io.BytesIO(data)
    return torch.load(buf, map_location="cpu", weights_only=True)


@dataclass
class DeltaCheckpointManifest:
    """Metadata for an incremental checkpoint delta."""

    version: str
    parent_version: Optional[str]
    parent_sha256: str
    delta_sha256: str
    reconstructed_sha256: str
    modified_keys: List[str]
    expanded_keys: List[str]
    optimizer_keys: List[str]
    status: str = "CANDIDATE"  # CANDIDATE | VALIDATED | PROMOTED | ROLLED_BACK
    author_agent: str = "github-controller"
    created_at_utc: float = field(default_factory=time.time)
    protocol_version: str = PROTOCOL_VERSION
    metrics: Dict[str, Any] = field(default_factory=dict)
    optimizer_sha256: str = ""
    validation_receipt_sha256: str = ""

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, sort_keys=True)

    @classmethod
    def from_json(cls, raw: str) -> "DeltaCheckpointManifest":
        return cls(**json.loads(raw))


class CheckpointConflictError(RuntimeError):
    """A conditional checkpoint write lost its compare-and-swap race."""


def _clean_relative_path(rel_path: str) -> str:
    if not isinstance(rel_path, str) or not rel_path or "\x00" in rel_path or "\\" in rel_path:
        raise ValueError("Checkpoint path must be a non-empty relative POSIX path")
    if rel_path.startswith("/"):
        raise ValueError("Absolute checkpoint paths are not allowed")
    parts = rel_path.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise ValueError("Unsafe checkpoint path")
    return "/".join(parts)


class CheckpointStorageAdapter(abc.ABC):
    """Storage contract. CAS methods must be atomic at the storage boundary."""

    @abc.abstractmethod
    def read_bytes(self, rel_path: str) -> bytes:
        raise NotImplementedError

    @abc.abstractmethod
    def write_bytes(self, rel_path: str, data: bytes) -> None:
        raise NotImplementedError

    @abc.abstractmethod
    def exists(self, rel_path: str) -> bool:
        raise NotImplementedError

    def read_with_etag(self, rel_path: str) -> Tuple[bytes, str]:
        data = self.read_bytes(rel_path)
        return data, hashlib.sha256(data).hexdigest()

    def write_bytes_if_match(
        self, rel_path: str, data: bytes, expected_etag: Optional[str]
    ) -> str:
        raise NotImplementedError("This adapter does not provide atomic conditional writes")

    def write_bytes_if_absent(self, rel_path: str, data: bytes) -> str:
        return self.write_bytes_if_match(rel_path, data, None)


class LocalFixtureStorageAdapter(CheckpointStorageAdapter):
    """Offline fixture adapter with process-safe file locking and atomic replacement."""

    def __init__(self, root_dir: str | Path) -> None:
        self.root = Path(root_dir).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _resolve(self, rel_path: str) -> Path:
        clean = _clean_relative_path(rel_path)
        target = (self.root / clean).resolve()
        if target != self.root and self.root not in target.parents:
            raise ValueError(f"Path traversal rejected: {rel_path}")
        return target

    def read_bytes(self, rel_path: str) -> bytes:
        return self._resolve(rel_path).read_bytes()

    def read_with_etag(self, rel_path: str) -> Tuple[bytes, str]:
        data = self.read_bytes(rel_path)
        return data, hashlib.sha256(data).hexdigest()

    def write_bytes(self, rel_path: str, data: bytes) -> None:
        target = self._resolve(rel_path)
        expected = hashlib.sha256(target.read_bytes()).hexdigest() if target.is_file() else None
        self.write_bytes_if_match(rel_path, data, expected)

    def write_bytes_if_match(
        self, rel_path: str, data: bytes, expected_etag: Optional[str]
    ) -> str:
        import fcntl

        target = self._resolve(rel_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        lock_dir = self.root / ".locks"
        lock_dir.mkdir(parents=True, exist_ok=True)
        lock_name = hashlib.sha256(rel_path.encode("utf-8")).hexdigest() + ".lock"
        lock_path = lock_dir / lock_name
        fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0), 0o600)
        try:
            with os.fdopen(fd, "r+b") as lock_file:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
                current = hashlib.sha256(target.read_bytes()).hexdigest() if target.is_file() else None
                if current != expected_etag:
                    raise CheckpointConflictError(
                        f"CAS conflict for {rel_path}: expected {expected_etag!r}, found {current!r}"
                    )
                tmp_fd, tmp_name = tempfile.mkstemp(prefix=".checkpoint-", dir=str(target.parent))
                try:
                    os.fchmod(tmp_fd, 0o600)
                    with os.fdopen(tmp_fd, "wb") as tmp:
                        tmp.write(data)
                        tmp.flush()
                        os.fsync(tmp.fileno())
                    os.replace(tmp_name, target)
                    dir_fd = os.open(str(target.parent), os.O_RDONLY)
                    try:
                        os.fsync(dir_fd)
                    finally:
                        os.close(dir_fd)
                finally:
                    if os.path.exists(tmp_name):
                        os.unlink(tmp_name)
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
        finally:
            # fd is owned by fdopen after successful construction.
            pass
        return hashlib.sha256(data).hexdigest()

    def exists(self, rel_path: str) -> bool:
        return self._resolve(rel_path).is_file()


class DatabricksVolumeStorageAdapter(CheckpointStorageAdapter):
    """Unity Catalog Volume adapter using Files API 3.0 conditional ETag writes.

    Requires Files API 3.0 conditional requests to be enabled by the workspace
    administrator, plus USE_CATALOG, USE_SCHEMA, READ_VOLUME and WRITE_VOLUME.
    The adapter is deliberately inert until a valid volume path and credentials
    are supplied. It never logs credentials or checkpoint payloads.
    """

    def __init__(
        self,
        volume_base_path: str,
        host: Optional[str] = None,
        token: Optional[str] = None,
        timeout_sec: int = 30,
    ) -> None:
        from urllib.parse import urlsplit

        if not re.fullmatch(r"/Volumes/[A-Za-z0-9_-]+/[A-Za-z0-9_-]+/[A-Za-z0-9_-]+", volume_base_path):
            raise ValueError("Expected /Volumes/<catalog>/<schema>/<volume>")
        self.volume_base_path = volume_base_path
        self.host = (host or os.environ.get("DATABRICKS_HOST", "")).rstrip("/")
        self.token = token or os.environ.get("DATABRICKS_TOKEN", "")
        self.timeout_sec = timeout_sec
        parsed = urlsplit(self.host)
        if self.host and (parsed.scheme != "https" or not parsed.netloc or parsed.username or parsed.password):
            raise ValueError("DATABRICKS_HOST must be an HTTPS workspace origin")

    def _require_auth(self) -> None:
        if not self.host or not self.token:
            raise RuntimeError("Missing Databricks credentials (DATABRICKS_HOST / DATABRICKS_TOKEN)")

    def _file_url(self, rel_path: str) -> str:
        from urllib.parse import quote

        clean = _clean_relative_path(rel_path)
        encoded = "/".join(quote(part, safe="") for part in clean.split("/"))
        return f"{self.host}/api/3.0/fs/files{self.volume_base_path}/{encoded}"

    def _directory_url(self, rel_path: str) -> str:
        from urllib.parse import quote

        clean = _clean_relative_path(rel_path)
        encoded = "/".join(quote(part, safe="") for part in clean.split("/"))
        return f"{self.host}/api/3.0/fs/directories{self.volume_base_path}/{encoded}"

    def _request(self, method: str, url: str, data: Optional[bytes] = None,
                 headers: Optional[Dict[str, str]] = None, missing_ok: bool = False):
        import urllib.error
        import urllib.request

        self._require_auth()
        request_headers = {"Authorization": f"Bearer {self.token}"}
        request_headers.update(headers or {})
        req = urllib.request.Request(url, data=data, headers=request_headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as response:
                return response.status, response.read(), response.headers
        except urllib.error.HTTPError as exc:
            if exc.code == 404 and missing_ok:
                return 404, b"", exc.headers
            if exc.code == 412:
                raise CheckpointConflictError("Databricks conditional write rejected (HTTP 412)") from None
            if exc.code == 404:
                raise FileNotFoundError("Databricks checkpoint object not found") from None
            raise

    def _ensure_parent_directories(self, rel_path: str) -> None:
        parts = _clean_relative_path(rel_path).split("/")[:-1]
        current = ""
        for part in parts:
            current = f"{current}/{part}" if current else part
            url = self._directory_url(current)
            status, _, _ = self._request("HEAD", url, missing_ok=True)
            if status == 404:
                self._request("PUT", url)

    def read_with_etag(self, rel_path: str) -> Tuple[bytes, str]:
        _, data, headers = self._request("GET", self._file_url(rel_path))
        etag = headers.get("ETag")
        if not etag:
            raise RuntimeError("Databricks Files API did not return an ETag; refusing non-CAS operation")
        return data, etag

    def read_bytes(self, rel_path: str) -> bytes:
        return self.read_with_etag(rel_path)[0]

    def write_bytes_if_match(
        self, rel_path: str, data: bytes, expected_etag: Optional[str]
    ) -> str:
        self._ensure_parent_directories(rel_path)
        conditional = {"If-None-Match": "*"} if expected_etag is None else {"If-Match": expected_etag}
        status, _, headers = self._request(
            "PUT", self._file_url(rel_path), data=data,
            headers={"Content-Type": "application/octet-stream", **conditional},
        )
        etag = headers.get("ETag")
        if not etag:
            _, etag = self.read_with_etag(rel_path)
        return etag

    def write_bytes(self, rel_path: str, data: bytes) -> None:
        try:
            _, etag = self.read_with_etag(rel_path)
        except FileNotFoundError:
            etag = None
        self.write_bytes_if_match(rel_path, data, etag)

    def exists(self, rel_path: str) -> bool:
        status, _, _ = self._request("HEAD", self._file_url(rel_path), missing_ok=True)
        return status != 404


class IncrementalCheckpointSync:
    """Manages delta checkpoints, reconstruction, atomic promotion, and rollback."""

    ACTIVE_POINTER = "active_pointer.json"

    def __init__(self, adapter: CheckpointStorageAdapter) -> None:
        self.adapter = adapter

    @staticmethod
    def _validate_version(version: str) -> None:
        if not isinstance(version, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", version):
            raise ValueError("Invalid checkpoint version identifier")

    def init_base_checkpoint(
        self,
        version: str,
        base_tensors: Dict[str, torch.Tensor],
        author_agent: str = "github-controller",
    ) -> DeltaCheckpointManifest:
        """Register an immutable base checkpoint and set it as active."""
        self._validate_version(version)
        if self.adapter.exists(self.ACTIVE_POINTER):
            raise CheckpointConflictError("Base checkpoint already initialized")
        sha = _tensor_dict_sha256(base_tensors)
        payload = _serialize_tensors(base_tensors)
        self.adapter.write_bytes_if_absent(f"versions/{version}/weights.pt", payload)
        manifest = DeltaCheckpointManifest(
            version=version,
            parent_version=None,
            parent_sha256="",
            delta_sha256=sha,
            reconstructed_sha256=sha,
            modified_keys=sorted(base_tensors.keys()),
            expanded_keys=[],
            optimizer_keys=[],
            status="PROMOTED",
            author_agent=author_agent,
        )
        self.adapter.write_bytes_if_absent(
            f"versions/{version}/manifest.json", manifest.to_json().encode("utf-8")
        )
        self._write_active_pointer(version, sha, expected_etag=None)
        return manifest

    def _write_active_pointer(
        self, version: str, sha256: str, expected_etag: Optional[str]
    ) -> str:
        pointer = json.dumps(
            {"active_version": version, "sha256": sha256, "updated_at_utc": time.time()},
            indent=2,
            sort_keys=True,
        ).encode("utf-8")
        return self.adapter.write_bytes_if_match(self.ACTIVE_POINTER, pointer, expected_etag)

    def get_active_version(self) -> Dict[str, Any]:
        try:
            raw, etag = self.adapter.read_with_etag(self.ACTIVE_POINTER)
        except FileNotFoundError:
            return {"active_version": None, "sha256": None, "_etag": None}
        pointer = json.loads(raw.decode("utf-8"))
        pointer["_etag"] = etag
        return pointer

    def save_delta_checkpoint(
        self,
        version: str,
        parent_version: str,
        modified_tensors: Dict[str, torch.Tensor],
        expanded_tensors: Optional[Dict[str, torch.Tensor]] = None,
        optimizer_tensors: Optional[Dict[str, torch.Tensor]] = None,
        author_agent: str = "github-controller",
        metrics: Optional[Dict[str, Any]] = None,
    ) -> DeltaCheckpointManifest:
        """Save only modified, expanded, and optimizer tensors as a candidate."""
        self._validate_version(version)
        self._validate_version(parent_version)
        if version == parent_version:
            raise ValueError("A delta version must differ from its parent")
        expanded = expanded_tensors or {}
        optimizer = optimizer_tensors or {}

        parent_state = self.reconstruct_checkpoint(parent_version)
        parent_sha = _tensor_dict_sha256(parent_state)

        overlap = set(modified_tensors) & set(expanded)
        if overlap:
            raise ValueError(f"Modified and expanded tensor keys overlap: {sorted(overlap)}")
        delta_bundle: Dict[str, torch.Tensor] = {}
        delta_bundle.update(modified_tensors)
        delta_bundle.update(expanded)
        if not delta_bundle:
            raise ValueError("An empty checkpoint delta cannot be saved")
        delta_sha = _tensor_dict_sha256(delta_bundle)

        reconstructed = dict(parent_state)
        reconstructed.update(delta_bundle)
        reconstructed_sha = _tensor_dict_sha256(reconstructed)

        self.adapter.write_bytes_if_absent(
            f"versions/{version}/delta.pt", _serialize_tensors(delta_bundle)
        )
        if optimizer:
            self.adapter.write_bytes_if_absent(
                f"versions/{version}/optimizer.pt", _serialize_tensors(optimizer)
            )

        manifest = DeltaCheckpointManifest(
            version=version,
            parent_version=parent_version,
            parent_sha256=parent_sha,
            delta_sha256=delta_sha,
            reconstructed_sha256=reconstructed_sha,
            modified_keys=sorted(modified_tensors.keys()),
            expanded_keys=sorted(expanded.keys()),
            optimizer_keys=sorted(optimizer.keys()),
            optimizer_sha256=_tensor_dict_sha256(optimizer) if optimizer else "",
            status="CANDIDATE",
            author_agent=author_agent,
            metrics=metrics or {},
        )
        self.adapter.write_bytes_if_absent(
            f"versions/{version}/manifest.json", manifest.to_json().encode("utf-8")
        )
        return manifest

    def load_manifest(self, version: str) -> DeltaCheckpointManifest:
        self._validate_version(version)
        raw = self.adapter.read_bytes(f"versions/{version}/manifest.json").decode("utf-8")
        manifest = DeltaCheckpointManifest.from_json(raw)
        if manifest.version != version:
            raise ValueError("Checkpoint manifest version does not match its storage path")
        return manifest

    def reconstruct_checkpoint(self, version: str) -> Dict[str, torch.Tensor]:
        """Reconstruct and verify every immutable generation and parent link."""
        self._validate_version(version)
        chain: List[DeltaCheckpointManifest] = []
        seen: set[str] = set()
        cur: Optional[str] = version
        while cur is not None:
            self._validate_version(cur)
            if cur in seen or len(chain) >= 1024:
                raise ValueError("Checkpoint parent cycle or excessive generation depth")
            seen.add(cur)
            manifest = self.load_manifest(cur)
            if manifest.protocol_version != PROTOCOL_VERSION:
                raise ValueError(f"Unsupported checkpoint protocol: {manifest.protocol_version}")
            chain.append(manifest)
            cur = manifest.parent_version
        chain.reverse()

        state: Dict[str, torch.Tensor] = {}
        for manifest in chain:
            if manifest.parent_version is None:
                if manifest.parent_sha256:
                    raise ValueError(f"Base checkpoint has an unexpected parent digest at {manifest.version}")
                state = _deserialize_tensors(
                    self.adapter.read_bytes(f"versions/{manifest.version}/weights.pt")
                )
                actual = _tensor_dict_sha256(state)
                if actual != manifest.delta_sha256 or actual != manifest.reconstructed_sha256:
                    raise ValueError(f"Base checkpoint integrity mismatch at {manifest.version}")
            else:
                parent_sha = _tensor_dict_sha256(state)
                if parent_sha != manifest.parent_sha256:
                    raise ValueError(f"Parent checkpoint digest mismatch at {manifest.version}")
                delta = _deserialize_tensors(
                    self.adapter.read_bytes(f"versions/{manifest.version}/delta.pt")
                )
                if _tensor_dict_sha256(delta) != manifest.delta_sha256:
                    raise ValueError(f"Delta checkpoint digest mismatch at {manifest.version}")
                state.update(delta)
                actual = _tensor_dict_sha256(state)
                if actual != manifest.reconstructed_sha256:
                    raise ValueError(f"Reconstructed checkpoint digest mismatch at {manifest.version}")
            if manifest.optimizer_sha256:
                optimizer = _deserialize_tensors(
                    self.adapter.read_bytes(f"versions/{manifest.version}/optimizer.pt")
                )
                if _tensor_dict_sha256(optimizer) != manifest.optimizer_sha256:
                    raise ValueError(f"Optimizer checkpoint digest mismatch at {manifest.version}")
        return state

    def mark_candidate_validated(
        self, candidate_version: str, validation_receipt_sha256: str
    ) -> DeltaCheckpointManifest:
        """Record independent validation evidence before promotion is permitted."""
        self._validate_version(candidate_version)
        if not re.fullmatch(r"[0-9a-f]{64}", validation_receipt_sha256 or ""):
            raise ValueError("A SHA-256 validation receipt digest is required")
        path = f"versions/{candidate_version}/manifest.json"
        raw, etag = self.adapter.read_with_etag(path)
        manifest = DeltaCheckpointManifest.from_json(raw.decode("utf-8"))
        if manifest.status != "CANDIDATE":
            raise RuntimeError(f"Candidate is not awaiting validation: {manifest.status}")
        self.reconstruct_checkpoint(candidate_version)
        manifest.status = "VALIDATED"
        manifest.validation_receipt_sha256 = validation_receipt_sha256
        self.adapter.write_bytes_if_match(path, manifest.to_json().encode("utf-8"), etag)
        return manifest

    def promote_candidate(
        self,
        candidate_version: str,
        expected_active_version: str,
    ) -> DeltaCheckpointManifest:
        """CAS-promote only an independently validated child of the active generation."""
        self._validate_version(candidate_version)
        active = self.get_active_version()
        if active.get("active_version") != expected_active_version:
            raise CheckpointConflictError(
                f"CAS promotion conflict: expected active {expected_active_version}, "
                f"found {active.get('active_version')}"
            )
        manifest_path = f"versions/{candidate_version}/manifest.json"
        raw, manifest_etag = self.adapter.read_with_etag(manifest_path)
        manifest = DeltaCheckpointManifest.from_json(raw.decode("utf-8"))
        if manifest.status != "VALIDATED" or not manifest.validation_receipt_sha256:
            raise RuntimeError("Candidate requires an independent validation receipt before promotion")
        if manifest.parent_version != expected_active_version:
            raise RuntimeError("Candidate parent does not match the expected active generation")
        if manifest.parent_sha256 != active.get("sha256"):
            raise RuntimeError("Candidate parent digest does not match the active pointer")
        reconstructed = self.reconstruct_checkpoint(candidate_version)
        if _tensor_dict_sha256(reconstructed) != manifest.reconstructed_sha256:
            raise ValueError("Candidate reconstruction digest mismatch")
        # Advance the active pointer first. If the following manifest update is
        # interrupted, recovery can safely reconcile VALIDATED + active pointer.
        self._write_active_pointer(
            candidate_version, manifest.reconstructed_sha256, expected_etag=active.get("_etag")
        )
        manifest.status = "PROMOTED"
        self.adapter.write_bytes_if_match(
            manifest_path, manifest.to_json().encode("utf-8"), manifest_etag
        )
        return manifest

    def rollback_to_version(self, target_version: str) -> Dict[str, Any]:
        """CAS rollback to a previously verified immutable generation."""
        self._validate_version(target_version)
        active = self.get_active_version()
        manifest = self.load_manifest(target_version)
        if manifest.status != "PROMOTED":
            raise RuntimeError("Rollback target must be a previously promoted generation")
        self.reconstruct_checkpoint(target_version)
        self._write_active_pointer(
            target_version, manifest.reconstructed_sha256, expected_etag=active.get("_etag")
        )
        return self.get_active_version()
