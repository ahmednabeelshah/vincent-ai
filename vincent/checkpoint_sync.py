"""Hardened incremental checkpoint synchronization protocol (v1.1.0).

Implements:
- Immutable versioned storage (no overwrites of published artifacts).
- Transactional CAS promotion via file-locked atomic rename (local) or
  HTTP ETag If-Match (Databricks Unity Catalog Volumes).
- Independent scientific acceptance, parent validation, and authorized promoter gates.
- Complete optimizer state, architecture metadata, and RNG state restoration.
- Strict path/version validation, cyclic history detection, and corrupted manifest guards.
"""

from __future__ import annotations

import abc
import fcntl
import hashlib
import io
import json
import os
import re
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple

import torch

PROTOCOL_VERSION = "1.1.0"
VALID_VERSION_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")
ALLOWED_PROMOTERS = frozenset(
    {"frontier-coordinator", "chatgpt-coordinator", "claude-controller", "github-controller"}
)


class CheckpointSyncError(RuntimeError):
    """Base error for checkpoint synchronization failures."""


class CASConflictError(CheckpointSyncError):
    """Raised when atomic compare-and-swap promotion detects a concurrent write."""


class ImmutableVersionError(CheckpointSyncError):
    """Raised when attempting to overwrite an immutable checkpoint artifact."""


class CorruptedManifestError(CheckpointSyncError):
    """Raised when a manifest is unreadable or fails schema validation."""


class CyclicCheckpointError(CheckpointSyncError):
    """Raised when checkpoint parent references form a cycle."""


class UnauthorizedPromotionError(CheckpointSyncError):
    """Raised when promotion lacks scientific acceptance or authorized promoter."""


def _validate_version(version: str) -> str:
    if not version or not VALID_VERSION_RE.match(version) or ".." in version:
        raise ValueError(f"Invalid checkpoint version identifier: {version!r}")
    return version


def _tensor_dict_sha256(tensors: Dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for key in sorted(tensors.keys()):
        h.update(key.encode("utf-8"))
        t = tensors[key].detach().cpu().contiguous()
        h.update(str(t.dtype).encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def _bytes_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _clean_relative_path(rel_path: str) -> str:
    """Validate an untrusted storage key as a strict relative POSIX path."""
    if not isinstance(rel_path, str) or not rel_path or "\x00" in rel_path or "\\" in rel_path:
        raise ValueError("Checkpoint path must be a non-empty relative POSIX path")
    if rel_path.startswith("/"):
        raise ValueError("Absolute checkpoint paths are not allowed")
    parts = rel_path.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise ValueError("Unsafe checkpoint path")
    return "/".join(parts)


def _serialize_obj(obj: Any) -> bytes:
    buf = io.BytesIO()
    torch.save(obj, buf)
    return buf.getvalue()


def _deserialize_obj(data: bytes) -> Any:
    buf = io.BytesIO(data)
    try:
        return torch.load(buf, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise CheckpointSyncError("Checkpoint payload could not be safely deserialized") from exc


def capture_rng_state() -> Dict[str, Any]:
    """Capture CPU (and CUDA if available) RNG state for exact continuation."""
    state: Dict[str, Any] = {"torch_cpu": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["torch_cuda_all"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: Dict[str, Any]) -> None:
    """Restore CPU (and CUDA if available) RNG state."""
    if "torch_cpu" in state:
        torch.set_rng_state(state["torch_cpu"])
    if "torch_cuda_all" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["torch_cuda_all"])


@dataclass
class DeltaCheckpointManifest:
    """Metadata for an immutable incremental checkpoint delta."""

    version: str
    parent_version: Optional[str]
    parent_sha256: str
    delta_sha256: str
    reconstructed_sha256: str
    modified_keys: List[str]
    expanded_keys: List[str]
    optimizer_keys: List[str]
    optimizer_sha256: str = ""
    rng_state_sha256: str = ""
    training_step: int = 0
    architecture_metadata: Dict[str, Any] = field(default_factory=dict)
    scientific_acceptance: bool = False
    acceptance_receipt_id: str = ""
    status: str = "CANDIDATE"  # CANDIDATE | VALIDATED | PROMOTED | ROLLED_BACK
    author_agent: str = "frontier-coordinator"
    created_at_utc: float = field(default_factory=time.time)
    protocol_version: str = PROTOCOL_VERSION
    metrics: Dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, sort_keys=True)

    @classmethod
    def from_json(cls, raw: str) -> "DeltaCheckpointManifest":
        try:
            data = json.loads(raw)
            if not isinstance(data, dict):
                raise CorruptedManifestError("Manifest JSON root must be an object")
            return cls(**data)
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            raise CorruptedManifestError(f"Corrupted manifest: {exc}") from exc


class CheckpointStorageAdapter(abc.ABC):
    """Abstract storage interface with immutability and CAS primitives."""

    @abc.abstractmethod
    def read_bytes(self, rel_path: str) -> bytes:
        raise NotImplementedError

    @abc.abstractmethod
    def write_immutable_bytes(self, rel_path: str, data: bytes) -> None:
        raise NotImplementedError

    @abc.abstractmethod
    def read_with_etag(self, rel_path: str) -> Tuple[Optional[bytes], Optional[str]]:
        raise NotImplementedError

    @abc.abstractmethod
    def compare_and_swap_bytes(
        self, rel_path: str, expected_etag: Optional[str], data: bytes
    ) -> str:
        raise NotImplementedError

    @abc.abstractmethod
    def exists(self, rel_path: str) -> bool:
        raise NotImplementedError


class LocalFixtureStorageAdapter(CheckpointStorageAdapter):
    """Local filesystem adapter with fcntl locking and atomic os.replace."""

    def __init__(self, root_dir: str | Path) -> None:
        self.root = Path(root_dir).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _resolve(self, rel_path: str) -> Path:
        clean = _clean_relative_path(rel_path)
        target = (self.root / clean).resolve()
        if target != self.root and self.root not in target.parents:
            raise ValueError(f"Path traversal rejected: {rel_path}")
        return target

    @contextmanager
    def _lock(self, name: str) -> Iterator[None]:
        lock_path = self.root / f".{name}.lock"
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with open(lock_path, "w", encoding="utf-8") as fh:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

    def _atomic_write(self, target: Path, data: bytes) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f".{target.name}.tmp.{os.getpid()}.{uuid.uuid4().hex}")
        try:
            with open(tmp, "wb") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, target)
            dir_fd = os.open(str(target.parent), os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        finally:
            if tmp.exists():
                tmp.unlink(missing_ok=True)

    def read_bytes(self, rel_path: str) -> bytes:
        return self._resolve(rel_path).read_bytes()

    def write_immutable_bytes(self, rel_path: str, data: bytes) -> None:
        target = self._resolve(rel_path)
        with self._lock("immutable_write"):
            if target.exists():
                raise ImmutableVersionError(f"Immutable artifact already exists: {rel_path}")
            self._atomic_write(target, data)

    def read_with_etag(self, rel_path: str) -> Tuple[Optional[bytes], Optional[str]]:
        target = self._resolve(rel_path)
        with self._lock("cas_pointer"):
            if not target.exists():
                return None, None
            data = target.read_bytes()
            return data, _bytes_sha256(data)

    def compare_and_swap_bytes(
        self, rel_path: str, expected_etag: Optional[str], data: bytes
    ) -> str:
        target = self._resolve(rel_path)
        with self._lock("cas_pointer"):
            current_etag: Optional[str] = None
            if target.exists():
                current_etag = _bytes_sha256(target.read_bytes())
            if current_etag != expected_etag:
                raise CASConflictError(
                    f"CAS conflict on {rel_path}: expected {expected_etag}, found {current_etag}"
                )
            self._atomic_write(target, data)
            return _bytes_sha256(data)

    def exists(self, rel_path: str) -> bool:
        return self._resolve(rel_path).exists()


class DatabricksVolumeStorageAdapter(CheckpointStorageAdapter):
    """Unity Catalog Volume adapter using Files API 3.0 conditional ETags.

    Files API 3.0 conditional requests are a workspace-admin-enabled beta.
    The caller must have USE_CATALOG, USE_SCHEMA, READ_VOLUME and WRITE_VOLUME.
    """

    def __init__(
        self,
        volume_base_path: str,
        regional_host: Optional[str] = None,
        token: Optional[str] = None,
        timeout_sec: int = 30,
    ) -> None:
        from urllib.parse import urlsplit

        if not re.fullmatch(
            r"/Volumes/[A-Za-z0-9_-]+/[A-Za-z0-9_-]+/[A-Za-z0-9_-]+",
            volume_base_path or "",
        ):
            raise ValueError("Expected /Volumes/<catalog>/<schema>/<volume>")
        self.volume_base_path = volume_base_path
        # Use a separate setting: Files API 3.0 requires the regional storage
        # hostname, not the ordinary workspace DATABRICKS_HOST.
        self.host = (regional_host or os.environ.get("DATABRICKS_FILES_API_HOST", "")).rstrip("/")
        self.token = token or os.environ.get("DATABRICKS_TOKEN", "")
        self.timeout_sec = timeout_sec
        parsed = urlsplit(self.host)
        if self.host and (
            parsed.scheme != "https" or not parsed.netloc or parsed.username
            or parsed.password or parsed.path not in ("", "/")
            or ".storage." not in parsed.netloc
        ):
            raise ValueError(
                "Files API 3.0 requires the regional hostname via DATABRICKS_FILES_API_HOST"
            )

    def _require_auth(self) -> None:
        if not self.host or not self.token:
            raise RuntimeError("Missing Databricks credentials (DATABRICKS_HOST / DATABRICKS_TOKEN)")

    def _encoded_path(self, rel_path: str) -> str:
        from urllib.parse import quote

        clean = _clean_relative_path(rel_path)
        return "/".join(quote(part, safe="") for part in clean.split("/"))

    def _url(self, rel_path: str) -> str:
        return (
            f"{self.host}/api/3.0/fs/files{self.volume_base_path}/"
            f"{self._encoded_path(rel_path)}"
        )

    def _directory_url(self, rel_path: str) -> str:
        return (
            f"{self.host}/api/3.0/fs/directories{self.volume_base_path}/"
            f"{self._encoded_path(rel_path)}/"
        )

    def _request(
        self,
        method: str,
        url: str,
        data: Optional[bytes] = None,
        headers: Optional[Dict[str, str]] = None,
    ):
        import urllib.request

        self._require_auth()
        request_headers = {"Authorization": f"Bearer {self.token}"}
        request_headers.update(headers or {})
        req = urllib.request.Request(url, data=data, headers=request_headers, method=method)
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as response:
            return response.status, response.read(), response.headers

    def _ensure_parent_directories(self, rel_path: str) -> None:
        import urllib.error
        import urllib.request

        parts = _clean_relative_path(rel_path).split("/")[:-1]
        current = ""
        for part in parts:
            current = f"{current}/{part}" if current else part
            url = self._directory_url(current)
            req = urllib.request.Request(
                url, headers={"Authorization": f"Bearer {self.token}"}, method="HEAD"
            )
            self._require_auth()
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_sec):
                    continue
            except urllib.error.HTTPError as exc:
                if exc.code != 404:
                    raise
            create = urllib.request.Request(
                url, headers={"Authorization": f"Bearer {self.token}"}, method="PUT"
            )
            try:
                with urllib.request.urlopen(create, timeout=self.timeout_sec):
                    pass
            except urllib.error.HTTPError as exc:
                # A concurrent creator may win; all other errors remain fatal.
                if exc.code not in (409, 412):
                    raise

    def read_bytes(self, rel_path: str) -> bytes:
        data, etag = self.read_with_etag(rel_path)
        if data is None:
            raise FileNotFoundError(rel_path)
        return data

    def write_immutable_bytes(self, rel_path: str, data: bytes) -> None:
        import urllib.error
        import urllib.request

        self._ensure_parent_directories(rel_path)
        req = urllib.request.Request(
            self._url(rel_path),
            data=data,
            headers={
                "Authorization": f"Bearer {self.token}",
                "Content-Type": "application/octet-stream",
                "Content-Length": str(len(data)),
                "If-None-Match": "*",
            },
            method="PUT",
        )
        self._require_auth()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                if resp.status not in (200, 201, 204):
                    raise RuntimeError(f"Databricks immutable upload failed: HTTP {resp.status}")
        except urllib.error.HTTPError as exc:
            if exc.code in (409, 412):
                raise ImmutableVersionError(f"Immutable artifact exists: {rel_path}") from exc
            raise

    def read_with_etag(self, rel_path: str) -> Tuple[Optional[bytes], Optional[str]]:
        import urllib.error
        import urllib.request

        self._require_auth()
        req = urllib.request.Request(
            self._url(rel_path),
            headers={"Authorization": f"Bearer {self.token}"},
            method="GET",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                data = resp.read()
                etag = resp.headers.get("ETag")
                if not etag:
                    raise CheckpointSyncError(
                        "Files API 3.0 response omitted ETag; refusing unsafe CAS"
                    )
                return data, etag
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None, None
            raise

    def compare_and_swap_bytes(
        self, rel_path: str, expected_etag: Optional[str], data: bytes
    ) -> str:
        import urllib.error
        import urllib.request

        self._ensure_parent_directories(rel_path)
        headers = {
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/octet-stream",
            "Content-Length": str(len(data)),
        }
        if expected_etag is None:
            headers["If-None-Match"] = "*"
        else:
            headers["If-Match"] = expected_etag
        req = urllib.request.Request(
            self._url(rel_path), data=data, headers=headers, method="PUT"
        )
        self._require_auth()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                etag = resp.headers.get("ETag")
                if etag:
                    return etag
            _, etag = self.read_with_etag(rel_path)
            if not etag:
                raise CheckpointSyncError("CAS write succeeded but no ETag was returned")
            return etag
        except urllib.error.HTTPError as exc:
            if exc.code in (404, 409, 412):
                raise CASConflictError(f"Databricks CAS conflict on {rel_path}") from exc
            raise

    def exists(self, rel_path: str) -> bool:
        import urllib.error
        import urllib.request

        self._require_auth()
        req = urllib.request.Request(
            self._url(rel_path),
            headers={"Authorization": f"Bearer {self.token}"},
            method="HEAD",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                return resp.status == 200
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return False
            raise


class IncrementalCheckpointSync:
    """Manages immutable delta checkpoints, reconstruction, CAS promotion, and rollback."""

    ACTIVE_POINTER = "active_pointer.json"

    def __init__(
        self,
        adapter: CheckpointStorageAdapter,
        live_promotion_enabled: bool = False,
    ) -> None:
        self.adapter = adapter
        self.live_promotion_enabled = live_promotion_enabled

    def init_base_checkpoint(
        self,
        version: str,
        base_tensors: Dict[str, torch.Tensor],
        architecture_metadata: Optional[Dict[str, Any]] = None,
        author_agent: str = "frontier-coordinator",
    ) -> DeltaCheckpointManifest:
        _validate_version(version)
        sha = _tensor_dict_sha256(base_tensors)
        payload = _serialize_obj({k: v.detach().cpu().clone() for k, v in base_tensors.items()})
        self.adapter.write_immutable_bytes(f"versions/{version}/weights.pt", payload)

        manifest = DeltaCheckpointManifest(
            version=version,
            parent_version=None,
            parent_sha256="",
            delta_sha256=sha,
            reconstructed_sha256=sha,
            modified_keys=sorted(base_tensors.keys()),
            expanded_keys=[],
            optimizer_keys=[],
            architecture_metadata=architecture_metadata or {},
            scientific_acceptance=True,
            acceptance_receipt_id="base-immutable-init",
            status="PROMOTED",
            author_agent=author_agent,
        )
        self.adapter.write_immutable_bytes(
            f"versions/{version}/manifest.json", manifest.to_json().encode("utf-8")
        )
        _, etag = self.adapter.read_with_etag(self.ACTIVE_POINTER)
        pointer = json.dumps(
            {"active_version": version, "sha256": sha, "updated_at_utc": time.time()},
            indent=2,
        ).encode("utf-8")
        self.adapter.compare_and_swap_bytes(self.ACTIVE_POINTER, etag, pointer)
        return manifest

    def get_active_version(self) -> Dict[str, Any]:
        raw, etag = self.adapter.read_with_etag(self.ACTIVE_POINTER)
        if raw is None:
            return {"active_version": None, "sha256": None, "etag": None}
        data = json.loads(raw.decode("utf-8"))
        data["etag"] = etag
        return data

    def save_delta_checkpoint(
        self,
        version: str,
        parent_version: str,
        modified_tensors: Dict[str, torch.Tensor],
        expanded_tensors: Optional[Dict[str, torch.Tensor]] = None,
        optimizer_state: Optional[Dict[str, Any]] = None,
        rng_state: Optional[Dict[str, Any]] = None,
        training_step: int = 0,
        architecture_metadata: Optional[Dict[str, Any]] = None,
        scientific_acceptance: bool = False,
        acceptance_receipt_id: str = "",
        author_agent: str = "frontier-coordinator",
        metrics: Optional[Dict[str, Any]] = None,
    ) -> DeltaCheckpointManifest:
        _validate_version(version)
        _validate_version(parent_version)
        if self.adapter.exists(f"versions/{version}/manifest.json"):
            raise ImmutableVersionError(f"Version {version} already exists")

        parent_manifest = self.load_manifest(parent_version)
        if parent_manifest.status not in ("PROMOTED", "VALIDATED"):
            raise CheckpointSyncError(
                f"Parent {parent_version} has invalid status {parent_manifest.status}"
            )

        parent_state = self.reconstruct_checkpoint(parent_version)
        parent_sha = _tensor_dict_sha256(parent_state)

        expanded = expanded_tensors or {}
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

        self.adapter.write_immutable_bytes(
            f"versions/{version}/delta.pt",
            _serialize_obj({k: v.detach().cpu().clone() for k, v in delta_bundle.items()}),
        )

        opt_sha = ""
        opt_keys: List[str] = []
        if optimizer_state:
            opt_bytes = _serialize_obj(optimizer_state)
            opt_sha = _bytes_sha256(opt_bytes)
            opt_keys = sorted(optimizer_state.keys())
            self.adapter.write_immutable_bytes(
                f"versions/{version}/optimizer.pt", opt_bytes
            )

        rng_sha = ""
        if rng_state:
            rng_bytes = _serialize_obj(rng_state)
            rng_sha = _bytes_sha256(rng_bytes)
            self.adapter.write_immutable_bytes(f"versions/{version}/rng_state.pt", rng_bytes)

        manifest = DeltaCheckpointManifest(
            version=version,
            parent_version=parent_version,
            parent_sha256=parent_sha,
            delta_sha256=delta_sha,
            reconstructed_sha256=reconstructed_sha,
            modified_keys=sorted(modified_tensors.keys()),
            expanded_keys=sorted(expanded.keys()),
            optimizer_keys=opt_keys,
            optimizer_sha256=opt_sha,
            rng_state_sha256=rng_sha,
            training_step=training_step,
            architecture_metadata=architecture_metadata or {},
            scientific_acceptance=scientific_acceptance,
            acceptance_receipt_id=acceptance_receipt_id,
            status="CANDIDATE",
            author_agent=author_agent,
            metrics=metrics or {},
        )
        self.adapter.write_immutable_bytes(
            f"versions/{version}/manifest.json", manifest.to_json().encode("utf-8")
        )
        return manifest

    def load_manifest(self, version: str) -> DeltaCheckpointManifest:
        _validate_version(version)
        raw = self.adapter.read_bytes(f"versions/{version}/manifest.json").decode("utf-8")
        manifest = DeltaCheckpointManifest.from_json(raw)
        if manifest.version != version:
            raise CorruptedManifestError("Manifest version does not match its storage path")
        return manifest

    def reconstruct_checkpoint(self, version: str) -> Dict[str, torch.Tensor]:
        _validate_version(version)
        chain: List[DeltaCheckpointManifest] = []
        visited: Set[str] = set()
        cur: Optional[str] = version
        while cur is not None:
            if cur in visited:
                raise CyclicCheckpointError(f"Cycle detected at checkpoint {cur}")
            visited.add(cur)
            m = self.load_manifest(cur)
            chain.append(m)
            cur = m.parent_version
        chain.reverse()

        state: Dict[str, torch.Tensor] = {}
        for m in chain:
            if m.parent_version is None:
                if m.parent_sha256:
                    raise CorruptedManifestError(f"Base checkpoint has parent digest at {m.version}")
                state = _deserialize_obj(
                    self.adapter.read_bytes(f"versions/{m.version}/weights.pt")
                )
                actual_sha = _tensor_dict_sha256(state)
                if actual_sha != m.delta_sha256 or actual_sha != m.reconstructed_sha256:
                    raise CheckpointSyncError(f"Base checkpoint integrity mismatch at {m.version}")
            else:
                parent_sha = _tensor_dict_sha256(state)
                if parent_sha != m.parent_sha256:
                    raise CheckpointSyncError(f"Parent digest mismatch at {m.version}")
                delta = _deserialize_obj(
                    self.adapter.read_bytes(f"versions/{m.version}/delta.pt")
                )
                if _tensor_dict_sha256(delta) != m.delta_sha256:
                    raise CheckpointSyncError(f"Delta digest mismatch at {m.version}")
                state.update(delta)
                actual_sha = _tensor_dict_sha256(state)
                if actual_sha != m.reconstructed_sha256:
                    raise CheckpointSyncError(
                        f"Integrity hash mismatch at {m.version}: "
                        f"expected {m.reconstructed_sha256}, got {actual_sha}"
                    )
        return state

    def restore_training_state(self, version: str) -> Dict[str, Any]:
        """Restore weights, optimizer state, RNG state, and manifest for continuation."""
        manifest = self.load_manifest(version)
        weights = self.reconstruct_checkpoint(version)
        optimizer_state = None
        if manifest.optimizer_sha256:
            opt_bytes = self.adapter.read_bytes(f"versions/{version}/optimizer.pt")
            if _bytes_sha256(opt_bytes) != manifest.optimizer_sha256:
                raise CheckpointSyncError(f"Optimizer hash mismatch at {version}")
            optimizer_state = _deserialize_obj(opt_bytes)

        rng_state = None
        if manifest.rng_state_sha256:
            rng_bytes = self.adapter.read_bytes(f"versions/{version}/rng_state.pt")
            if _bytes_sha256(rng_bytes) != manifest.rng_state_sha256:
                raise CheckpointSyncError(f"RNG state hash mismatch at {version}")
            rng_state = _deserialize_obj(rng_bytes)

        return {
            "manifest": manifest,
            "weights": weights,
            "optimizer_state": optimizer_state,
            "rng_state": rng_state,
        }

    def promote_candidate(
        self,
        candidate_version: str,
        expected_active_version: str,
        promoter: str,
    ) -> DeltaCheckpointManifest:
        """Transactional CAS promotion gated by acceptance, authority, and live flag."""
        if not self.live_promotion_enabled:
            raise UnauthorizedPromotionError(
                "Live checkpoint promotion is disabled pending independent verification"
            )
        if promoter not in ALLOWED_PROMOTERS:
            raise UnauthorizedPromotionError(f"Unauthorized promoter: {promoter}")

        manifest = self.load_manifest(candidate_version)
        if not manifest.scientific_acceptance or not manifest.acceptance_receipt_id:
            raise UnauthorizedPromotionError(
                f"Candidate {candidate_version} lacks independent scientific acceptance receipt"
            )

        active = self.get_active_version()
        if active.get("active_version") != expected_active_version:
            raise CASConflictError(
                f"Expected active {expected_active_version}, found {active.get('active_version')}"
            )
        if manifest.parent_version != expected_active_version:
            raise UnauthorizedPromotionError("Candidate parent does not match active generation")
        if manifest.parent_sha256 != active.get("sha256"):
            raise UnauthorizedPromotionError("Candidate parent digest does not match active pointer")

        self.reconstruct_checkpoint(candidate_version)
        pointer = json.dumps(
            {
                "active_version": candidate_version,
                "sha256": manifest.reconstructed_sha256,
                "promoted_by": promoter,
                "acceptance_receipt_id": manifest.acceptance_receipt_id,
                "updated_at_utc": time.time(),
            },
            indent=2,
        ).encode("utf-8")
        self.adapter.compare_and_swap_bytes(self.ACTIVE_POINTER, active.get("etag"), pointer)
        return manifest

    def rollback_to_version(self, target_version: str, promoter: str) -> Dict[str, Any]:
        if promoter not in ALLOWED_PROMOTERS:
            raise UnauthorizedPromotionError(f"Unauthorized promoter: {promoter}")
        manifest = self.load_manifest(target_version)
        self.reconstruct_checkpoint(target_version)
        active = self.get_active_version()
        pointer = json.dumps(
            {
                "active_version": target_version,
                "sha256": manifest.reconstructed_sha256,
                "rolled_back_by": promoter,
                "updated_at_utc": time.time(),
            },
            indent=2,
        ).encode("utf-8")
        self.adapter.compare_and_swap_bytes(self.ACTIVE_POINTER, active.get("etag"), pointer)
        return self.get_active_version()
