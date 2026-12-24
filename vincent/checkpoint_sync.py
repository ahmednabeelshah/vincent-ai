"""Incremental checkpoint synchronization over conditional shared storage writes.

Protocol 2.0 stores the immutable base once and only subsequent weight/optimizer
deltas. Databricks Files API 3.0 ETags provide cross-process compare-and-swap;
the active pointer is the single authority for the latest promoted version.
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
import urllib.error
import urllib.parse
import urllib.request
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

PROTOCOL_VERSION = "2.0.0"
_SEGMENT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._=-]{0,127}$")
_SHA256 = re.compile(r"^[a-f0-9]{64}$")


class CheckpointConflictError(RuntimeError):
    """A conditional storage write lost a race or targeted an existing immutable object."""


class CheckpointIntegrityError(ValueError):
    """A checkpoint manifest, parent link, tensor payload, or hash is inconsistent."""


def _safe_segment(value: str, label: str = "path segment") -> str:
    if not isinstance(value, str) or value in (".", "..") or not _SEGMENT.fullmatch(value):
        raise ValueError(f"Invalid {label}")
    return value


def _safe_rel_path(rel_path: str) -> str:
    if (not isinstance(rel_path, str) or not rel_path or rel_path.startswith("/")
            or "\\" in rel_path or "\x00" in rel_path):
        raise ValueError("Storage path must be a non-empty relative path")
    parts = rel_path.split("/")
    if any(part in ("", ".", "..") or not _SEGMENT.fullmatch(part) for part in parts):
        raise ValueError("Storage path contains an invalid component")
    return "/".join(parts)


def _tensor_dict_sha256(tensors: Dict[str, torch.Tensor]) -> str:
    """Hash tensor identity, dtype, shape and exact dense tensor bytes, including BF16."""
    h = hashlib.sha256()
    for key in sorted(tensors):
        if not isinstance(key, str) or not isinstance(tensors[key], torch.Tensor):
            raise TypeError("Checkpoint payloads must map string keys to tensors")
        tensor = tensors[key].detach().cpu().contiguous()
        if tensor.layout != torch.strided:
            raise TypeError("Only dense strided checkpoint tensors are supported")
        h.update(key.encode("utf-8"))
        h.update(str(tensor.dtype).encode("ascii"))
        h.update(str(tuple(tensor.shape)).encode("ascii"))
        if tensor.is_quantized:
            h.update(str(tensor.qscheme()).encode("ascii"))
            if tensor.qscheme() in (torch.per_tensor_affine, torch.per_tensor_symmetric):
                h.update(repr((tensor.q_scale(), tensor.q_zero_point())).encode("ascii"))
            else:
                h.update(repr(tensor.q_per_channel_axis()).encode("ascii"))
                h.update(tensor.q_per_channel_scales().contiguous().numpy().tobytes())
                h.update(tensor.q_per_channel_zero_points().contiguous().numpy().tobytes())
            raw = tensor.int_repr()
        else:
            raw = tensor
        h.update(raw.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def _serialize_tensors(tensors: Dict[str, torch.Tensor]) -> bytes:
    """Serialize tensor-only payloads. Deserialization is restricted to weights_only=True."""
    if not isinstance(tensors, dict):
        raise TypeError("Checkpoint tensor payload must be a dictionary")
    cpu_tensors = {}
    for key, value in tensors.items():
        if not isinstance(key, str) or not isinstance(value, torch.Tensor):
            raise TypeError("Checkpoint payloads must map string keys to tensors")
        cpu_tensors[key] = value.detach().cpu().contiguous().clone()
    buf = io.BytesIO()
    torch.save(cpu_tensors, buf)
    return buf.getvalue()


def _deserialize_tensors(data: bytes) -> Dict[str, torch.Tensor]:
    try:
        value = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    except Exception:
        raise CheckpointIntegrityError("Stored tensor payload could not be safely decoded") from None
    if not isinstance(value, dict) or any(
        not isinstance(key, str) or not isinstance(tensor, torch.Tensor)
        for key, tensor in value.items()
    ):
        raise CheckpointIntegrityError("Stored payload is not a tensor-only mapping")
    return value


def _etag(data: bytes) -> str:
    return '"' + hashlib.sha256(data).hexdigest() + '"'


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
    status: str = "CANDIDATE"
    author_agent: str = "github-controller"
    created_at_utc: float = field(default_factory=time.time)
    protocol_version: str = PROTOCOL_VERSION
    metrics: Dict[str, Any] = field(default_factory=dict)
    parent_optimizer_sha256: str = ""
    optimizer_sha256: str = ""
    optimizer_reconstructed_sha256: str = ""
    parent_generation: int = -1

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, sort_keys=True, allow_nan=False)

    @classmethod
    def from_json(cls, raw: str) -> "DeltaCheckpointManifest":
        try:
            value = json.loads(raw)
            if not isinstance(value, dict):
                raise TypeError
            return cls(**value)
        except (ValueError, TypeError, KeyError):
            raise CheckpointIntegrityError("Checkpoint manifest is malformed or has an unsupported schema") from None


class CheckpointStorageAdapter(abc.ABC):
    """Storage interface with create-only writes and atomic conditional replacement."""

    @abc.abstractmethod
    def read_versioned_bytes(self, rel_path: str) -> Tuple[bytes, str]:
        """Return exact bytes and an opaque current ETag."""
        raise NotImplementedError

    @abc.abstractmethod
    def create_bytes(self, rel_path: str, data: bytes) -> str:
        """Create an immutable object only when the path does not already exist."""
        raise NotImplementedError

    @abc.abstractmethod
    def compare_and_swap_bytes(self, rel_path: str, data: bytes, expected_etag: str) -> str:
        """Replace an object only if its current ETag still equals expected_etag."""
        raise NotImplementedError

    @abc.abstractmethod
    def exists(self, rel_path: str) -> bool:
        raise NotImplementedError

    def read_bytes(self, rel_path: str) -> bytes:
        return self.read_versioned_bytes(rel_path)[0]

    def write_bytes(self, rel_path: str, data: bytes) -> None:
        # Kept for source compatibility, but intentionally create-only.
        self.create_bytes(rel_path, data)


class LocalFixtureStorageAdapter(CheckpointStorageAdapter):
    """Filesystem fixture adapter with process-safe conditional writes."""

    def __init__(self, root_dir: str | Path) -> None:
        self.root = Path(root_dir).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _resolve(self, rel_path: str) -> Path:
        clean = _safe_rel_path(rel_path)
        target = (self.root / clean).resolve()
        if os.path.commonpath((str(self.root), str(target))) != str(self.root):
            raise ValueError("Path traversal rejected")
        return target

    @contextmanager
    def _exclusive(self, rel_path: str):
        lock_dir = self.root / ".locks"
        lock_dir.mkdir(parents=True, exist_ok=True)
        lock_name = hashlib.sha256(_safe_rel_path(rel_path).encode("utf-8")).hexdigest() + ".lock"
        with (lock_dir / lock_name).open("a+b") as handle:
            try:
                import fcntl
            except ImportError:
                raise RuntimeError("Process-safe fixture locks require POSIX fcntl") from None
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    @staticmethod
    def _atomic_replace(target: Path, data: bytes) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, temp_name = tempfile.mkstemp(prefix=".checkpoint-", dir=str(target.parent))
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_name, target)
            dir_fd = os.open(str(target.parent), os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        finally:
            if os.path.exists(temp_name):
                os.unlink(temp_name)

    def read_versioned_bytes(self, rel_path: str) -> Tuple[bytes, str]:
        data = self._resolve(rel_path).read_bytes()
        return data, _etag(data)

    def create_bytes(self, rel_path: str, data: bytes) -> str:
        target = self._resolve(rel_path)
        with self._exclusive(rel_path):
            if target.exists():
                raise CheckpointConflictError("Immutable checkpoint object already exists")
            self._atomic_replace(target, data)
        return _etag(data)

    def compare_and_swap_bytes(self, rel_path: str, data: bytes, expected_etag: str) -> str:
        if not isinstance(expected_etag, str) or not expected_etag:
            raise ValueError("A non-empty expected ETag is required")
        target = self._resolve(rel_path)
        with self._exclusive(rel_path):
            try:
                current = target.read_bytes()
            except FileNotFoundError:
                raise CheckpointConflictError("Conditional checkpoint target no longer exists") from None
            if _etag(current) != expected_etag:
                raise CheckpointConflictError("Stale checkpoint ETag; concurrent update rejected")
            self._atomic_replace(target, data)
        return _etag(data)

    def exists(self, rel_path: str) -> bool:
        return self._resolve(rel_path).is_file()


class DatabricksVolumeStorageAdapter(CheckpointStorageAdapter):
    """Unity Catalog Volume adapter using Files API 3.0 ETag conditional writes.

    Supply a dedicated least-privilege DATABRICKS_CHECKPOINT_TOKEN. It deliberately
    does not fall back to DATABRICKS_TOKEN, which may be the separate inference token.
    """

    API_PREFIX = "/api/3.0/fs/files"

    def __init__(
        self,
        volume_base_path: str,
        host: Optional[str] = None,
        token: Optional[str] = None,
        timeout_sec: int = 30,
        *,
        allow_insecure_localhost: bool = False,
    ) -> None:
        self.volume_base_path = str(volume_base_path).rstrip("/")
        self.host = (host or os.environ.get("DATABRICKS_HOST", "")).rstrip("/")
        self.token = token if token is not None else os.environ.get("DATABRICKS_CHECKPOINT_TOKEN", "")
        self.timeout_sec = max(1, int(timeout_sec))
        volume_parts = self.volume_base_path.split("/")
        if (len(volume_parts) != 5 or volume_parts[0] != "" or volume_parts[1] != "Volumes"
                or any(not _SEGMENT.fullmatch(part) for part in volume_parts[2:])):
            raise ValueError("Volume path must be /Volumes/<catalog>/<schema>/<volume>")
        parsed = urllib.parse.urlsplit(self.host)
        local_http = allow_insecure_localhost and parsed.hostname in ("127.0.0.1", "::1", "localhost")
        if (not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment
                or parsed.path not in ("", "/") or (parsed.scheme != "https" and not local_http)):
            raise ValueError("Databricks host must be an HTTPS workspace origin")
        self.host = self.host.rstrip("/")

    def _url(self, rel_path: str) -> str:
        clean = _safe_rel_path(rel_path)
        encoded = "/".join(urllib.parse.quote(part, safe="-._~=") for part in clean.split("/"))
        return self.host + self.API_PREFIX + self.volume_base_path + "/" + encoded

    def _request(self, method: str, rel_path: str, *, data: Optional[bytes] = None,
                 conditional: Optional[Dict[str, str]] = None):
        if not self.token:
            raise RuntimeError("Dedicated DATABRICKS_CHECKPOINT_TOKEN is not configured")
        headers = {
            "Authorization": "Bearer " + self.token,
            "Accept": "application/octet-stream",
            "User-Agent": "vincent-checkpoint-sync/2",
        }
        if data is not None:
            headers["Content-Type"] = "application/octet-stream"
        if conditional:
            headers.update(conditional)
        request = urllib.request.Request(self._url(rel_path), data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_sec) as response:
                return response.status, response.read(), response.headers.get("ETag")
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                raise FileNotFoundError(_safe_rel_path(rel_path)) from None
            if exc.code == 412:
                raise CheckpointConflictError("Databricks rejected a stale conditional write (HTTP 412)") from None
            if exc.code in (401, 403):
                raise PermissionError("Databricks checkpoint storage access denied") from None
            raise RuntimeError(f"Databricks Files API request failed (HTTP {exc.code})") from None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise RuntimeError(f"Databricks Files API transport failed ({type(exc).__name__})") from None

    @staticmethod
    def _require_etag(etag: Optional[str]) -> str:
        if not isinstance(etag, str) or not etag:
            raise CheckpointIntegrityError("Databricks Files API response omitted its ETag")
        return etag

    def read_versioned_bytes(self, rel_path: str) -> Tuple[bytes, str]:
        _, data, etag = self._request("GET", rel_path)
        return data, self._require_etag(etag)

    def create_bytes(self, rel_path: str, data: bytes) -> str:
        _, _, etag = self._request("PUT", rel_path, data=data, conditional={"If-None-Match": "*"})
        return self._require_etag(etag)

    def compare_and_swap_bytes(self, rel_path: str, data: bytes, expected_etag: str) -> str:
        if not isinstance(expected_etag, str) or not expected_etag:
            raise ValueError("A non-empty expected ETag is required")
        _, _, etag = self._request("PUT", rel_path, data=data, conditional={"If-Match": expected_etag})
        return self._require_etag(etag)

    def exists(self, rel_path: str) -> bool:
        try:
            self._request("HEAD", rel_path)
            return True
        except FileNotFoundError:
            return False


class IncrementalCheckpointSync:
    """Versioned checkpoint store. Immutable objects plus one ETag-CAS active pointer."""

    ACTIVE_POINTER = "active_pointer.json"

    def __init__(self, adapter: CheckpointStorageAdapter) -> None:
        self.adapter = adapter

    @staticmethod
    def _version(version: str) -> str:
        return _safe_segment(version, "checkpoint version")

    @staticmethod
    def _manifest_path(version: str) -> str:
        return f"versions/{IncrementalCheckpointSync._version(version)}/manifest.json"

    def _write_immutable(self, rel_path: str, data: bytes) -> str:
        try:
            return self.adapter.create_bytes(rel_path, data)
        except CheckpointConflictError:
            existing, etag = self.adapter.read_versioned_bytes(rel_path)
            if hashlib.sha256(existing).digest() != hashlib.sha256(data).digest():
                raise CheckpointConflictError("Immutable checkpoint object conflicts with existing bytes") from None
            return etag

    def _read_manifest_versioned(self, version: str) -> Tuple[DeltaCheckpointManifest, str]:
        raw, etag = self.adapter.read_versioned_bytes(self._manifest_path(version))
        manifest = DeltaCheckpointManifest.from_json(raw.decode("utf-8"))
        if manifest.version != version:
            raise CheckpointIntegrityError("Manifest version does not match its storage path")
        self._version(manifest.version)
        if manifest.parent_version is not None:
            self._version(manifest.parent_version)
        return manifest, etag

    def load_manifest(self, version: str) -> DeltaCheckpointManifest:
        return self._read_manifest_versioned(version)[0]

    def _load_chain(self, version: str) -> List[DeltaCheckpointManifest]:
        version = self._version(version)
        chain: List[DeltaCheckpointManifest] = []
        seen = set()
        current: Optional[str] = version
        while current is not None:
            if current in seen:
                raise CheckpointIntegrityError("Checkpoint parent cycle detected")
            seen.add(current)
            manifest = self.load_manifest(current)
            chain.append(manifest)
            current = manifest.parent_version
        chain.reverse()
        if not chain or chain[0].parent_version is not None:
            raise CheckpointIntegrityError("Checkpoint lineage has no immutable base")
        for parent, child in zip(chain, chain[1:]):
            if child.parent_version != parent.version:
                raise CheckpointIntegrityError("Checkpoint parent link is inconsistent")
        return chain

    def init_base_checkpoint(
        self,
        version: str,
        base_tensors: Dict[str, torch.Tensor],
        author_agent: str = "github-controller",
    ) -> DeltaCheckpointManifest:
        """Register one immutable base. Existing bytes are verified, never overwritten."""
        version = self._version(version)
        sha = _tensor_dict_sha256(base_tensors)
        base_payload = _serialize_tensors(base_tensors)
        base_path = f"versions/{version}/weights.pt"
        try:
            self.adapter.create_bytes(base_path, base_payload)
        except CheckpointConflictError:
            existing = _deserialize_tensors(self.adapter.read_bytes(base_path))
            if _tensor_dict_sha256(existing) != sha:
                raise CheckpointConflictError("Immutable base checkpoint version already contains different weights") from None

        manifest = DeltaCheckpointManifest(
            version=version,
            parent_version=None,
            parent_sha256="",
            delta_sha256=sha,
            reconstructed_sha256=sha,
            modified_keys=sorted(base_tensors),
            expanded_keys=[],
            optimizer_keys=[],
            status="PROMOTED",
            author_agent=author_agent,
            parent_optimizer_sha256=_tensor_dict_sha256({}),
            optimizer_sha256=_tensor_dict_sha256({}),
            optimizer_reconstructed_sha256=_tensor_dict_sha256({}),
        )
        try:
            self.adapter.create_bytes(self._manifest_path(version), manifest.to_json().encode("utf-8"))
        except CheckpointConflictError:
            existing = self.load_manifest(version)
            if (existing.parent_version is not None
                    or existing.reconstructed_sha256 != sha
                    or existing.delta_sha256 != sha
                    or existing.modified_keys != sorted(base_tensors)):
                raise CheckpointConflictError("Existing immutable base manifest conflicts with requested base") from None

        active = self.get_active_version()
        if active.get("active_version") is None:
            pointer = self._pointer_payload(version, sha, generation=0, previous_version=None)
            try:
                self.adapter.create_bytes(self.ACTIVE_POINTER, pointer)
            except CheckpointConflictError:
                active = self.get_active_version()
                if active.get("active_version") != version or active.get("sha256") != sha:
                    raise CheckpointConflictError("Another base checkpoint was initialized concurrently") from None
        elif active.get("active_version") != version or active.get("sha256") != sha:
            raise CheckpointConflictError("An active checkpoint already exists; base initialization cannot replace it")
        return self.load_manifest(version)

    @staticmethod
    def _pointer_payload(version: str, sha256: str, generation: int, previous_version: Optional[str]) -> bytes:
        value = {
            "protocol_version": PROTOCOL_VERSION,
            "active_version": version,
            "sha256": sha256,
            "generation": int(generation),
            "previous_version": previous_version,
            "updated_at_utc": time.time(),
        }
        return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")

    def get_active_version(self) -> Dict[str, Any]:
        try:
            raw, etag = self.adapter.read_versioned_bytes(self.ACTIVE_POINTER)
        except FileNotFoundError:
            return {"active_version": None, "sha256": None, "generation": 0, "etag": None}
        try:
            value = json.loads(raw.decode("utf-8"))
            if not isinstance(value, dict):
                raise TypeError
            version = self._version(value.get("active_version"))
            sha = value.get("sha256")
            generation = value.get("generation", 0)
            if not isinstance(sha, str) or not _SHA256.fullmatch(sha):
                raise ValueError
            if not isinstance(generation, int) or generation < 0:
                raise ValueError
        except (ValueError, TypeError):
            raise CheckpointIntegrityError("Active checkpoint pointer is malformed") from None
        return {**value, "active_version": version, "sha256": sha, "generation": generation, "etag": etag}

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
        """Persist only new model/optimizer tensors and an immutable parent-linked manifest."""
        version = self._version(version)
        parent_version = self._version(parent_version)
        if version == parent_version:
            raise ValueError("Candidate version must differ from its parent")
        modified = dict(modified_tensors or {})
        expanded = dict(expanded_tensors or {})
        optimizer = dict(optimizer_tensors or {})
        if set(modified) & set(expanded):
            raise ValueError("Modified and expanded tensor keys must be disjoint")
        delta_bundle = {**modified, **expanded}
        if not delta_bundle:
            raise ValueError("A checkpoint delta must contain at least one model tensor")

        parent_state = self.reconstruct_checkpoint(parent_version)
        parent_sha = _tensor_dict_sha256(parent_state)
        parent_optimizer = self.reconstruct_optimizer_state(parent_version)
        parent_optimizer_sha = _tensor_dict_sha256(parent_optimizer)
        active_parent = self.get_active_version()
        parent_generation = (
            int(active_parent.get("generation", 0))
            if active_parent.get("active_version") == parent_version
            and active_parent.get("sha256") == parent_sha
            else -1
        )
        delta_sha = _tensor_dict_sha256(delta_bundle)
        reconstructed = dict(parent_state)
        reconstructed.update(delta_bundle)
        reconstructed_sha = _tensor_dict_sha256(reconstructed)
        optimizer_sha = _tensor_dict_sha256(optimizer)
        reconstructed_optimizer = dict(parent_optimizer)
        reconstructed_optimizer.update(optimizer)
        reconstructed_optimizer_sha = _tensor_dict_sha256(reconstructed_optimizer)

        base = f"versions/{version}"
        self._write_immutable(f"{base}/delta.pt", _serialize_tensors(delta_bundle))
        if optimizer:
            self._write_immutable(f"{base}/optimizer.pt", _serialize_tensors(optimizer))
        manifest = DeltaCheckpointManifest(
            version=version,
            parent_version=parent_version,
            parent_sha256=parent_sha,
            delta_sha256=delta_sha,
            reconstructed_sha256=reconstructed_sha,
            modified_keys=sorted(modified),
            expanded_keys=sorted(expanded),
            optimizer_keys=sorted(optimizer),
            status="CANDIDATE",
            author_agent=author_agent,
            metrics=metrics or {},
            parent_optimizer_sha256=parent_optimizer_sha,
            optimizer_sha256=optimizer_sha,
            optimizer_reconstructed_sha256=reconstructed_optimizer_sha,
            parent_generation=parent_generation,
        )
        self._write_immutable(self._manifest_path(version), manifest.to_json().encode("utf-8"))
        return self.load_manifest(version)

    def reconstruct_checkpoint(self, version: str) -> Dict[str, torch.Tensor]:
        """Reconstruct exact model state and verify every delta and parent hash."""
        chain = self._load_chain(version)
        state: Dict[str, torch.Tensor] = {}
        for index, manifest in enumerate(chain):
            if index == 0:
                state = _deserialize_tensors(
                    self.adapter.read_bytes(f"versions/{manifest.version}/weights.pt")
                )
                actual = _tensor_dict_sha256(state)
                if actual != manifest.delta_sha256 or actual != manifest.reconstructed_sha256:
                    raise CheckpointIntegrityError("Immutable base tensor hash mismatch")
                if set(state) != set(manifest.modified_keys):
                    raise CheckpointIntegrityError("Base manifest key inventory mismatch")
                continue

            parent_sha = _tensor_dict_sha256(state)
            if parent_sha != manifest.parent_sha256:
                raise CheckpointIntegrityError("Checkpoint parent hash mismatch")
            delta = _deserialize_tensors(
                self.adapter.read_bytes(f"versions/{manifest.version}/delta.pt")
            )
            if _tensor_dict_sha256(delta) != manifest.delta_sha256:
                raise CheckpointIntegrityError("Checkpoint delta hash mismatch")
            modified = set(manifest.modified_keys)
            expanded = set(manifest.expanded_keys)
            if modified & expanded or modified | expanded != set(delta):
                raise CheckpointIntegrityError("Checkpoint delta key inventory mismatch")
            state.update(delta)
            if _tensor_dict_sha256(state) != manifest.reconstructed_sha256:
                raise CheckpointIntegrityError("Reconstructed checkpoint hash mismatch")
        return state

    def reconstruct_optimizer_state(self, version: str) -> Dict[str, torch.Tensor]:
        """Rebuild optimizer tensor state through the same verified parent chain."""
        chain = self._load_chain(version)
        state: Dict[str, torch.Tensor] = {}
        for index, manifest in enumerate(chain):
            if index == 0:
                expected = manifest.optimizer_reconstructed_sha256
                if expected and _tensor_dict_sha256(state) != expected:
                    raise CheckpointIntegrityError("Base optimizer state hash mismatch")
                continue
            parent_sha = _tensor_dict_sha256(state)
            if manifest.parent_optimizer_sha256 and parent_sha != manifest.parent_optimizer_sha256:
                raise CheckpointIntegrityError("Optimizer parent hash mismatch")
            if manifest.optimizer_keys:
                delta = _deserialize_tensors(
                    self.adapter.read_bytes(f"versions/{manifest.version}/optimizer.pt")
                )
                if _tensor_dict_sha256(delta) != manifest.optimizer_sha256:
                    raise CheckpointIntegrityError("Optimizer delta hash mismatch")
                if set(delta) != set(manifest.optimizer_keys):
                    raise CheckpointIntegrityError("Optimizer key inventory mismatch")
                state.update(delta)
            elif manifest.optimizer_sha256 and manifest.optimizer_sha256 != _tensor_dict_sha256({}):
                raise CheckpointIntegrityError("Optimizer payload is missing")
            expected = manifest.optimizer_reconstructed_sha256
            if expected and _tensor_dict_sha256(state) != expected:
                raise CheckpointIntegrityError("Reconstructed optimizer state hash mismatch")
        return state

    def validate_candidate(self, candidate_version: str) -> DeltaCheckpointManifest:
        """Validate exact model and optimizer reconstruction before a promotion attempt."""
        manifest, etag = self._read_manifest_versioned(candidate_version)
        if manifest.status in ("VALIDATED", "PROMOTED"):
            self.reconstruct_checkpoint(candidate_version)
            self.reconstruct_optimizer_state(candidate_version)
            return manifest
        if manifest.status != "CANDIDATE":
            raise CheckpointConflictError("Checkpoint candidate is not eligible for validation")
        self.reconstruct_checkpoint(candidate_version)
        self.reconstruct_optimizer_state(candidate_version)
        manifest.status = "VALIDATED"
        try:
            self.adapter.compare_and_swap_bytes(
                self._manifest_path(candidate_version),
                manifest.to_json().encode("utf-8"),
                etag,
            )
        except CheckpointConflictError:
            current = self.load_manifest(candidate_version)
            if current.status not in ("VALIDATED", "PROMOTED"):
                raise
            manifest = current
        return manifest

    def promote_candidate(
        self,
        candidate_version: str,
        expected_active_version: str,
    ) -> DeltaCheckpointManifest:
        """Promote a validated direct child using an atomic ETag compare-and-swap."""
        expected_active_version = self._version(expected_active_version)
        active = self.get_active_version()
        if active.get("active_version") != expected_active_version or not active.get("etag"):
            raise CheckpointConflictError(
                f"CAS promotion conflict: expected {expected_active_version}, found {active.get('active_version')}"
            )
        manifest = self.validate_candidate(candidate_version)
        if manifest.parent_version != expected_active_version or manifest.parent_sha256 != active.get("sha256"):
            raise CheckpointConflictError("Candidate is not a direct child of the current active checkpoint")
        if manifest.parent_generation != int(active.get("generation", 0)):
            raise CheckpointConflictError("Candidate was created against a stale active generation (ABA protection)")
        reconstructed_sha = _tensor_dict_sha256(self.reconstruct_checkpoint(candidate_version))
        if reconstructed_sha != manifest.reconstructed_sha256:
            raise CheckpointIntegrityError("Candidate changed between validation and promotion")
        next_pointer = self._pointer_payload(
            candidate_version,
            reconstructed_sha,
            generation=int(active.get("generation", 0)) + 1,
            previous_version=expected_active_version,
        )
        self.adapter.compare_and_swap_bytes(self.ACTIVE_POINTER, next_pointer, active["etag"])
        # The pointer is authoritative. A failure to update this convenience status
        # cannot roll back or invalidate the already-committed CAS pointer.
        try:
            current, manifest_etag = self._read_manifest_versioned(candidate_version)
            current.status = "PROMOTED"
            self.adapter.compare_and_swap_bytes(
                self._manifest_path(candidate_version),
                current.to_json().encode("utf-8"),
                manifest_etag,
            )
            return current
        except (CheckpointConflictError, OSError, RuntimeError):
            return self.load_manifest(candidate_version)

    def rollback_to_version(self, target_version: str) -> Dict[str, Any]:
        """CAS rollback with a monotonic pointer generation; stale writers cannot win."""
        target_version = self._version(target_version)
        target = self.load_manifest(target_version)
        state = self.reconstruct_checkpoint(target_version)
        self.reconstruct_optimizer_state(target_version)
        target_sha = _tensor_dict_sha256(state)
        if target_sha != target.reconstructed_sha256:
            raise CheckpointIntegrityError("Rollback target integrity verification failed")
        active = self.get_active_version()
        if active.get("active_version") is None or not active.get("etag"):
            raise CheckpointConflictError("No active checkpoint is available for rollback")
        payload = self._pointer_payload(
            target_version,
            target_sha,
            generation=int(active.get("generation", 0)) + 1,
            previous_version=active["active_version"],
        )
        self.adapter.compare_and_swap_bytes(self.ACTIVE_POINTER, payload, active["etag"])
        return self.get_active_version()
