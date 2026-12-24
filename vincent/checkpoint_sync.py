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
import hmac
import io
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple

import torch

PROTOCOL_VERSION = "2.0.0"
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


def _safe_rel_path(rel_path: str) -> str:
    """Require a relative, normalized path below the configured Volume root."""
    if (not isinstance(rel_path, str) or not rel_path or rel_path.startswith("/")
            or "\\" in rel_path or "\x00" in rel_path):
        raise ValueError("Checkpoint storage path must be relative")
    parts = rel_path.split("/")
    if any(part in ("", ".", "..") or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._=-]{0,127}", part)
           for part in parts):
        raise ValueError("Checkpoint storage path contains an invalid component")
    return "/".join(parts)


def _tensor_dict_sha256(tensors: Dict[str, torch.Tensor]) -> str:
    """Hash tensor names, dtype, shape, quantization metadata and exact bytes."""
    h = hashlib.sha256()
    for key in sorted(tensors.keys()):
        tensor = tensors[key]
        if not isinstance(key, str) or not isinstance(tensor, torch.Tensor):
            raise TypeError("Checkpoint tensor state must map string names to tensors")
        t = tensor.detach().cpu().contiguous()
        if t.layout != torch.strided:
            raise TypeError("Only dense strided checkpoint tensors are supported")
        h.update(key.encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        raw = t
        if t.is_quantized:
            h.update(str(t.qscheme()).encode("ascii"))
            if t.qscheme() in (torch.per_tensor_affine, torch.per_tensor_symmetric):
                h.update(repr((t.q_scale(), t.q_zero_point())).encode("ascii"))
            else:
                h.update(repr(t.q_per_channel_axis()).encode("ascii"))
                h.update(t.q_per_channel_scales().contiguous().numpy().tobytes())
                h.update(t.q_per_channel_zero_points().contiguous().numpy().tobytes())
            raw = t.int_repr()
        h.update(raw.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def _bytes_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _serialize_obj(obj: Any) -> bytes:
    buf = io.BytesIO()
    torch.save(obj, buf)
    return buf.getvalue()


def _deserialize_obj(data: bytes) -> Any:
    buf = io.BytesIO(data)
    return torch.load(buf, map_location="cpu", weights_only=True)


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


@dataclass(frozen=True)
class AcceptanceReceipt:
    """Independently authenticated acceptance receipt bound to exact hashes."""

    receipt_id: str
    candidate_version: str
    candidate_reconstructed_sha256: str
    parent_version: str
    parent_sha256: str
    heldout_gain_pp: float
    retention_ce_delta: float
    signature: str

    @classmethod
    def create(
        cls,
        *,
        receipt_id: str,
        candidate_version: str,
        candidate_reconstructed_sha256: str,
        parent_version: str,
        parent_sha256: str,
        heldout_gain_pp: float,
        retention_ce_delta: float,
        signing_key: bytes,
    ) -> "AcceptanceReceipt":
        payload = (
            f"{receipt_id}:{candidate_version}:{candidate_reconstructed_sha256}:"
            f"{parent_version}:{parent_sha256}:{heldout_gain_pp:.6f}:{retention_ce_delta:.6f}"
        ).encode("utf-8")
        sig = hmac.new(signing_key, payload, hashlib.sha256).hexdigest()
        return cls(
            receipt_id=receipt_id,
            candidate_version=candidate_version,
            candidate_reconstructed_sha256=candidate_reconstructed_sha256,
            parent_version=parent_version,
            parent_sha256=parent_sha256,
            heldout_gain_pp=heldout_gain_pp,
            retention_ce_delta=retention_ce_delta,
            signature=sig,
        )

    def verify(self, signing_key: bytes) -> bool:
        payload = (
            f"{self.receipt_id}:{self.candidate_version}:{self.candidate_reconstructed_sha256}:"
            f"{self.parent_version}:{self.parent_sha256}:{self.heldout_gain_pp:.6f}:{self.retention_ce_delta:.6f}"
        ).encode("utf-8")
        expected = hmac.new(signing_key, payload, hashlib.sha256).hexdigest()
        return hmac.compare_digest(self.signature, expected)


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
    parent_generation: int = -1
    base_blob_sha256: str = ""
    delta_blob_sha256: str = ""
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
            # Protocol 1.1 manifests remain readable; newly written manifests carry
            # an explicit protocol version and parent-generation fence.
            data.setdefault("protocol_version", "1.1.0")
            data.setdefault("parent_generation", -1)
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
        clean = _safe_rel_path(rel_path)
        target = (self.root / clean).resolve()
        if os.path.commonpath((str(self.root), str(target))) != str(self.root):
            raise ValueError("Path traversal rejected")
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
    """Unity Catalog Volume adapter using Files API 3.0 ETag conditional writes.

    Use a dedicated, least-privilege DATABRICKS_CHECKPOINT_TOKEN. The inference
    credential is never reused for checkpoint reads or writes.
    """

    API_PREFIX = "/api/3.0/fs/files"

    def __init__(
        self,
        volume_base_path: str,
        regional_host: Optional[str] = None,
        token: Optional[str] = None,
        timeout_sec: int = 30,
        *,
        allow_insecure_localhost: bool = False,
    ) -> None:
        self.volume_base_path = str(volume_base_path).rstrip("/")
        # Files API 3.0 uses the regional storage hostname, not the standard
        # workspace host used by Jobs and Model Serving APIs.
        self.host = (
            regional_host or os.environ.get("DATABRICKS_FILES_API_HOST", "")
        ).rstrip("/")
        self.token = token if token is not None else os.environ.get("DATABRICKS_CHECKPOINT_TOKEN", "")
        self.timeout_sec = max(1, int(timeout_sec))
        parts = self.volume_base_path.split("/")
        if (len(parts) != 5 or parts[0] != "" or parts[1] != "Volumes"
                or any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._=-]{0,127}", p) for p in parts[2:])):
            raise ValueError("Volume path must be /Volumes/<catalog>/<schema>/<volume>")
        parsed = urllib.parse.urlsplit(self.host)
        local_http = allow_insecure_localhost and parsed.hostname in ("localhost", "127.0.0.1", "::1")
        if (not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment
                or parsed.path not in ("", "/") or (parsed.scheme != "https" and not local_http)):
            raise ValueError("Databricks regional host must use HTTPS")
        if not local_http and ".storage." not in parsed.hostname:
            raise ValueError(
                "Files API 3.0 requires the regional storage hostname via DATABRICKS_FILES_API_HOST"
            )
        self.host = self.host.rstrip("/")

    def _url(self, rel_path: str) -> str:
        clean = _safe_rel_path(rel_path)
        encoded = "/".join(urllib.parse.quote(part, safe="-._~=") for part in clean.split("/"))
        return self.host + self.API_PREFIX + self.volume_base_path + "/" + encoded

    def _directory_url(self, rel_path: str) -> str:
        clean = _safe_rel_path(rel_path)
        encoded = "/".join(urllib.parse.quote(part, safe="-._~=") for part in clean.split("/"))
        return (
            self.host + "/api/3.0/fs/directories" + self.volume_base_path
            + "/" + encoded.rstrip("/") + "/"
        )

    def _ensure_parent_directory(self, rel_path: str) -> None:
        parent = str(Path(_safe_rel_path(rel_path)).parent)
        if parent == ".":
            return
        try:
            self._request("PUT", parent, directory=True)
        except ImmutableVersionError as exc:
            raise CheckpointSyncError(
                "Checkpoint parent directory path is occupied by a file"
            ) from exc

    def _require_auth(self) -> None:
        if not self.token:
            raise RuntimeError("Dedicated DATABRICKS_CHECKPOINT_TOKEN is not configured")

    def _request(
        self,
        method: str,
        rel_path: str,
        *,
        data: Optional[bytes] = None,
        conditional: Optional[Dict[str, str]] = None,
        directory: bool = False,
    ):
        self._require_auth()
        headers = {
            "Authorization": "Bearer " + self.token,
            "Accept": "application/octet-stream",
            "User-Agent": "vincent-checkpoint-sync/2",
        }
        if data is not None:
            headers["Content-Type"] = "application/octet-stream"
            headers["Content-Length"] = str(len(data))
        if conditional:
            headers.update(conditional)
        url = self._directory_url(rel_path) if directory else self._url(rel_path)
        request = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_sec) as response:
                return response.status, response.read(), response.headers.get("ETag")
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                if conditional and "If-Match" in conditional:
                    raise CASConflictError("Databricks CAS target disappeared before conditional write (HTTP 404)") from None
                raise FileNotFoundError(_safe_rel_path(rel_path)) from None
            if exc.code == 412:
                raise CASConflictError("Databricks rejected a stale conditional write (HTTP 412)") from None
            if exc.code == 409:
                raise ImmutableVersionError("Databricks immutable checkpoint artifact already exists") from None
            if exc.code in (401, 403):
                raise PermissionError("Databricks checkpoint storage access denied") from None
            raise CheckpointSyncError(f"Databricks Files API request failed (HTTP {exc.code})") from None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise CheckpointSyncError(
                f"Databricks Files API transport failed ({type(exc).__name__})"
            ) from None

    @staticmethod
    def _require_etag(etag: Optional[str]) -> str:
        if not isinstance(etag, str) or not etag:
            raise CheckpointSyncError("Databricks Files API response omitted its ETag")
        return etag

    def read_bytes(self, rel_path: str) -> bytes:
        _, data, _ = self._request("GET", rel_path)
        return data

    def write_immutable_bytes(self, rel_path: str, data: bytes) -> None:
        self._ensure_parent_directory(rel_path)
        try:
            self._request("PUT", rel_path, data=data, conditional={"If-None-Match": "*"})
        except CASConflictError:
            raise ImmutableVersionError(
                "Databricks immutable checkpoint artifact already exists"
            ) from None

    def read_with_etag(self, rel_path: str) -> Tuple[Optional[bytes], Optional[str]]:
        try:
            _, data, etag = self._request("GET", rel_path)
        except FileNotFoundError:
            return None, None
        return data, self._require_etag(etag)

    def compare_and_swap_bytes(
        self, rel_path: str, expected_etag: Optional[str], data: bytes
    ) -> str:
        self._ensure_parent_directory(rel_path)
        conditional = (
            {"If-None-Match": "*"}
            if expected_etag is None
            else {"If-Match": expected_etag}
        )
        _, _, etag = self._request("PUT", rel_path, data=data, conditional=conditional)
        return self._require_etag(etag)

    def exists(self, rel_path: str) -> bool:
        try:
            self._request("HEAD", rel_path)
            return True
        except FileNotFoundError:
            return False


class IncrementalCheckpointSync:
    """Manages immutable delta checkpoints, reconstruction, CAS promotion, and rollback."""

    ACTIVE_POINTER = "active_pointer.json"
    WRITER_LEASE_POINTER = "writer_lease.json"

    def __init__(
        self,
        adapter: CheckpointStorageAdapter,
        live_promotion_enabled: bool = False,
    ) -> None:
        self.adapter = adapter
        self.live_promotion_enabled = live_promotion_enabled

    def acquire_writer_lease(self, owner_id: str, ttl_sec: float = 900.0) -> Dict[str, Any]:
        """Acquire sole-writer durable lease with unique token and monotonic fencing generation."""
        now = time.time()
        raw, etag = self.adapter.read_with_etag(self.WRITER_LEASE_POINTER)
        prev_gen = 0
        if raw is not None:
            cur = json.loads(raw.decode("utf-8"))
            prev_gen = int(cur.get("fencing_generation", 0))
            if cur.get("owner_id") and cur.get("owner_id") != owner_id and float(cur.get("expires_at_utc", 0.0)) > now:
                raise CASConflictError(
                    f"Sole-writer lease held by {cur.get('owner_id')} until {cur.get('expires_at_utc')}"
                )
        lease = {
            "owner_id": owner_id,
            "lease_token": uuid.uuid4().hex,
            "fencing_generation": prev_gen + 1,
            "acquired_at_utc": now,
            "expires_at_utc": now + ttl_sec,
        }
        self.adapter.compare_and_swap_bytes(
            self.WRITER_LEASE_POINTER, etag, json.dumps(lease, indent=2).encode("utf-8")
        )
        return lease

    def validate_writer_lease(
        self, owner_id: str, lease_token: str, fencing_generation: int
    ) -> None:
        """Reject stale, expired, or mismatched writers at checkpoint commit time."""
        raw, _ = self.adapter.read_with_etag(self.WRITER_LEASE_POINTER)
        if raw is None:
            raise UnauthorizedPromotionError("No active writer lease")
        cur = json.loads(raw.decode("utf-8"))
        if cur.get("owner_id") != owner_id or cur.get("lease_token") != lease_token:
            raise UnauthorizedPromotionError("Stale or mismatched writer lease token")
        if int(cur.get("fencing_generation", 0)) != int(fencing_generation):
            raise CASConflictError(
                f"Stale fencing generation {fencing_generation} != {cur.get('fencing_generation')}"
            )
        if time.time() > float(cur.get("expires_at_utc", 0.0)):
            raise UnauthorizedPromotionError("Writer lease expired")

    def renew_writer_lease(
        self, owner_id: str, lease_token: str, fencing_generation: int, ttl_sec: float = 900.0
    ) -> Dict[str, Any]:
        """Atomically renew an active sole-writer lease via CAS."""
        raw, etag = self.adapter.read_with_etag(self.WRITER_LEASE_POINTER)
        if raw is None:
            raise UnauthorizedPromotionError("No active writer lease to renew")
        cur = json.loads(raw.decode("utf-8"))
        if cur.get("owner_id") != owner_id or cur.get("lease_token") != lease_token:
            raise UnauthorizedPromotionError("Cannot renew lease with mismatched owner or token")
        if int(cur.get("fencing_generation", 0)) != int(fencing_generation):
            raise CASConflictError("Cannot renew lease with stale fencing generation")
        now = time.time()
        if now > float(cur.get("expires_at_utc", 0.0)):
            raise UnauthorizedPromotionError("Cannot renew expired writer lease")
        cur["expires_at_utc"] = now + ttl_sec
        self.adapter.compare_and_swap_bytes(
            self.WRITER_LEASE_POINTER, etag, json.dumps(cur, indent=2).encode("utf-8")
        )
        return cur

    def release_writer_lease(self, owner_id: str, lease_token: str) -> None:
        """Release sole-writer lease only with matching owner_id and lease_token."""
        if not lease_token:
            raise UnauthorizedPromotionError("lease_token is required to release writer lease")
        raw, etag = self.adapter.read_with_etag(self.WRITER_LEASE_POINTER)
        if raw is None:
            return
        cur = json.loads(raw.decode("utf-8"))
        if cur.get("owner_id") != owner_id:
            raise UnauthorizedPromotionError(
                f"Cannot release lease owned by {cur.get('owner_id')}"
            )
        if cur.get("lease_token") != lease_token:
            raise UnauthorizedPromotionError("Cannot release lease with mismatched token")
        cleared = {
            "owner_id": None,
            "lease_token": None,
            "fencing_generation": int(cur.get("fencing_generation", 0)),
            "acquired_at_utc": 0.0,
            "expires_at_utc": 0.0,
        }
        self.adapter.compare_and_swap_bytes(
            self.WRITER_LEASE_POINTER, etag, json.dumps(cleared, indent=2).encode("utf-8")
        )

    def _write_immutable_or_verify(
        self, rel_path: str, data: bytes, expected_tensor_sha256: Optional[str] = None
    ) -> None:
        """Resume an interrupted write only when existing bytes prove identical content."""
        try:
            self.adapter.write_immutable_bytes(rel_path, data)
            return
        except ImmutableVersionError:
            existing = self.adapter.read_bytes(rel_path)
        if _bytes_sha256(existing) == _bytes_sha256(data):
            return
        if expected_tensor_sha256 is not None:
            try:
                existing_tensors = _deserialize_obj(existing)
                if _tensor_dict_sha256(existing_tensors) == expected_tensor_sha256:
                    return
            except (TypeError, ValueError, CheckpointSyncError):
                pass
        raise ImmutableVersionError(
            f"Interrupted immutable write conflicts with existing artifact: {rel_path}"
        ) from None

    def init_base_checkpoint(
        self,
        version: str,
        base_tensors: Dict[str, torch.Tensor],
        architecture_metadata: Optional[Dict[str, Any]] = None,
        author_agent: str = "frontier-coordinator",
    ) -> DeltaCheckpointManifest:
        _validate_version(version)
        if author_agent not in ALLOWED_PROMOTERS:
            raise UnauthorizedPromotionError(f"Unauthorized initializer: {author_agent}")
        active_before = self.get_active_version()
        sha = _tensor_dict_sha256(base_tensors)
        if active_before.get("active_version") is not None:
            if (active_before.get("active_version") == version
                    and active_before.get("sha256") == sha):
                return self.load_manifest(version)
            raise ImmutableVersionError("An active immutable base already exists and cannot be replaced")
        payload = _serialize_obj({k: v.detach().cpu().clone() for k, v in base_tensors.items()})
        self._write_immutable_or_verify(
            f"versions/{version}/weights.pt", payload, expected_tensor_sha256=sha
        )

        manifest = DeltaCheckpointManifest(
            version=version,
            parent_version=None,
            parent_sha256="",
            delta_sha256=sha,
            reconstructed_sha256=sha,
            modified_keys=sorted(base_tensors.keys()),
            expanded_keys=[],
            optimizer_keys=[],
            base_blob_sha256=_bytes_sha256(payload),
            architecture_metadata=architecture_metadata or {},
            scientific_acceptance=True,
            acceptance_receipt_id="base-immutable-init",
            status="PROMOTED",
            author_agent=author_agent,
        )
        manifest_path = f"versions/{version}/manifest.json"
        manifest_bytes = manifest.to_json().encode("utf-8")
        try:
            self.adapter.write_immutable_bytes(manifest_path, manifest_bytes)
        except ImmutableVersionError:
            existing = self.load_manifest(version)
            if (existing.parent_version is not None
                    or existing.reconstructed_sha256 != sha
                    or existing.delta_sha256 != sha
                    or existing.modified_keys != sorted(base_tensors.keys())
                    or existing.architecture_metadata != (architecture_metadata or {})):
                raise ImmutableVersionError("Existing base manifest conflicts with requested immutable base") from None
        _, etag = self.adapter.read_with_etag(self.ACTIVE_POINTER)
        if etag is not None:
            raise ImmutableVersionError("Active checkpoint pointer already exists; base cannot replace it")
        pointer = json.dumps(
            {
                "protocol_version": PROTOCOL_VERSION, "active_version": version,
                "sha256": sha, "generation": 0, "previous_version": None,
                "updated_at_utc": time.time(),
            },
            indent=2, sort_keys=True,
        ).encode("utf-8")
        self.adapter.compare_and_swap_bytes(self.ACTIVE_POINTER, etag, pointer)
        return manifest

    def get_active_version(self) -> Dict[str, Any]:
        raw, etag = self.adapter.read_with_etag(self.ACTIVE_POINTER)
        if raw is None:
            return {
                "active_version": None, "sha256": None, "etag": None,
                "generation": 0, "protocol_version": PROTOCOL_VERSION,
            }
        if not etag:
            raise CorruptedManifestError("Active checkpoint pointer has no storage ETag")
        try:
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict) or not isinstance(data.get("active_version"), str):
                raise ValueError
            _validate_version(data["active_version"])
            if not isinstance(data.get("sha256"), str) or not re.fullmatch(r"[a-f0-9]{64}", data["sha256"]):
                raise ValueError
            generation = data.get("generation", 0)
            if not isinstance(generation, int) or generation < 0:
                raise ValueError
        except (UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError):
            raise CorruptedManifestError("Active checkpoint pointer is malformed") from None
        data["generation"] = generation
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
        if parent_manifest.status not in ("PROMOTED", "VALIDATED", "CANDIDATE"):
            raise CheckpointSyncError(
                f"Parent {parent_version} has invalid status {parent_manifest.status}"
            )

        parent_state = self.reconstruct_checkpoint(parent_version)
        parent_sha = _tensor_dict_sha256(parent_state)
        active_parent = self.get_active_version()
        parent_generation = (
            int(active_parent.get("generation", 0))
            if active_parent.get("active_version") == parent_version
            and active_parent.get("sha256") == parent_sha
            else -1
        )

        expanded = expanded_tensors or {}
        if set(modified_tensors) & set(expanded):
            raise CheckpointSyncError("Modified and expanded tensor keys must be disjoint")
        if not modified_tensors and not expanded:
            raise CheckpointSyncError("Checkpoint delta must contain at least one model tensor")
        delta_bundle: Dict[str, torch.Tensor] = {}
        delta_bundle.update(modified_tensors)
        delta_bundle.update(expanded)
        delta_sha = _tensor_dict_sha256(delta_bundle)

        reconstructed = dict(parent_state)
        reconstructed.update(delta_bundle)
        reconstructed_sha = _tensor_dict_sha256(reconstructed)

        delta_bytes = _serialize_obj({k: v.detach().cpu().clone() for k, v in delta_bundle.items()})
        self._write_immutable_or_verify(
            f"versions/{version}/delta.pt", delta_bytes, expected_tensor_sha256=delta_sha
        )

        opt_sha = ""
        opt_keys: List[str] = []
        if optimizer_state:
            opt_bytes = _serialize_obj(optimizer_state)
            opt_sha = _bytes_sha256(opt_bytes)
            opt_keys = sorted(optimizer_state.keys())
            self._write_immutable_or_verify(f"versions/{version}/optimizer.pt", opt_bytes)

        rng_sha = ""
        if rng_state:
            rng_bytes = _serialize_obj(rng_state)
            rng_sha = _bytes_sha256(rng_bytes)
            self._write_immutable_or_verify(f"versions/{version}/rng_state.pt", rng_bytes)

        manifest = DeltaCheckpointManifest(
            version=version,
            parent_version=parent_version,
            parent_sha256=parent_sha,
            delta_sha256=delta_sha,
            reconstructed_sha256=reconstructed_sha,
            modified_keys=sorted(modified_tensors.keys()),
            expanded_keys=sorted(expanded.keys()),
            optimizer_keys=opt_keys,
            parent_generation=parent_generation,
            delta_blob_sha256=_bytes_sha256(delta_bytes),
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
        return DeltaCheckpointManifest.from_json(raw)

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
        for index, m in enumerate(chain):
            if m.parent_version is None:
                if index != 0:
                    raise CheckpointSyncError("Immutable base must be the first checkpoint in the chain")
                base_bytes = self.adapter.read_bytes(f"versions/{m.version}/weights.pt")
                if m.base_blob_sha256 and _bytes_sha256(base_bytes) != m.base_blob_sha256:
                    raise CheckpointSyncError(f"Immutable base artifact byte hash mismatch at {m.version}")
                state = _deserialize_obj(base_bytes)
                if not isinstance(state, dict) or any(
                    not isinstance(k, str) or not isinstance(v, torch.Tensor) for k, v in state.items()
                ):
                    raise CheckpointSyncError(f"Invalid immutable base tensor payload at {m.version}")
                if set(state) != set(m.modified_keys) or _tensor_dict_sha256(state) != m.delta_sha256:
                    raise CheckpointSyncError(f"Base tensor inventory/hash mismatch at {m.version}")
            else:
                parent_sha = _tensor_dict_sha256(state)
                if parent_sha != m.parent_sha256:
                    raise CheckpointSyncError(f"Parent hash mismatch at {m.version}")
                delta_bytes = self.adapter.read_bytes(f"versions/{m.version}/delta.pt")
                if m.delta_blob_sha256 and _bytes_sha256(delta_bytes) != m.delta_blob_sha256:
                    raise CheckpointSyncError(f"Delta artifact byte hash mismatch at {m.version}")
                delta = _deserialize_obj(delta_bytes)
                if not isinstance(delta, dict) or any(
                    not isinstance(k, str) or not isinstance(v, torch.Tensor) for k, v in delta.items()
                ):
                    raise CheckpointSyncError(f"Invalid checkpoint delta tensor payload at {m.version}")
                if _tensor_dict_sha256(delta) != m.delta_sha256:
                    raise CheckpointSyncError(f"Delta tensor hash mismatch at {m.version}")
                if (set(m.modified_keys) & set(m.expanded_keys)
                        or set(m.modified_keys) | set(m.expanded_keys) != set(delta)):
                    raise CheckpointSyncError(f"Delta tensor inventory mismatch at {m.version}")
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
        receipt: AcceptanceReceipt,
        signing_key: bytes,
    ) -> DeltaCheckpointManifest:
        """Transactional CAS promotion gated by mandatory signed receipt, authority, and live flag."""
        if not self.live_promotion_enabled:
            raise UnauthorizedPromotionError(
                "Live checkpoint promotion is disabled pending independent verification"
            )
        if promoter not in ALLOWED_PROMOTERS:
            raise UnauthorizedPromotionError(f"Unauthorized promoter: {promoter}")
        if receipt is None or not signing_key:
            raise UnauthorizedPromotionError("Mandatory acceptance receipt and signing key required")

        manifest = self.load_manifest(candidate_version)
        if manifest.parent_version != expected_active_version:
            raise CASConflictError(
                f"Stale-parent promotion rejected: candidate parent {manifest.parent_version} "
                f"!= expected active {expected_active_version}"
            )

        if not manifest.scientific_acceptance or not manifest.acceptance_receipt_id:
            raise UnauthorizedPromotionError(
                f"Candidate {candidate_version} lacks independent scientific acceptance receipt"
            )

        if not receipt.verify(signing_key):
            raise UnauthorizedPromotionError("Acceptance receipt signature verification failed")
        if (
                receipt.receipt_id != manifest.acceptance_receipt_id
                or receipt.candidate_version != candidate_version
                or receipt.candidate_reconstructed_sha256 != manifest.reconstructed_sha256
                or receipt.parent_version != (manifest.parent_version or "")
                or receipt.parent_sha256 != manifest.parent_sha256
            ):
                raise UnauthorizedPromotionError("Acceptance receipt hash binding mismatch")

        active = self.get_active_version()
        if (active.get("active_version") != expected_active_version
                or not active.get("etag") or active.get("sha256") != manifest.parent_sha256):
            raise CASConflictError(
                f"Expected active {expected_active_version}, found {active.get('active_version')}"
            )
        if manifest.parent_generation != int(active.get("generation", 0)):
            raise CASConflictError("Stale-parent generation rejected (ABA protection)")

        self.reconstruct_checkpoint(candidate_version)
        self.restore_training_state(candidate_version)
        pointer = json.dumps(
            {
                "protocol_version": PROTOCOL_VERSION,
                "active_version": candidate_version,
                "sha256": manifest.reconstructed_sha256,
                "generation": int(active.get("generation", 0)) + 1,
                "previous_version": expected_active_version,
                "promoted_by": promoter,
                "acceptance_receipt_id": manifest.acceptance_receipt_id,
                "updated_at_utc": time.time(),
            },
            indent=2,
            sort_keys=True,
        ).encode("utf-8")
        self.adapter.compare_and_swap_bytes(self.ACTIVE_POINTER, active.get("etag"), pointer)
        self.adapter.write_immutable_bytes(
            f"versions/{candidate_version}/promoted.json",
            json.dumps({"status": "PROMOTED", "promoted_by": promoter, "ts": time.time()}).encode("utf-8"),
        )
        manifest.status = "PROMOTED"
        return manifest

    def rollback_to_version(self, target_version: str, promoter: str) -> Dict[str, Any]:
        if not self.live_promotion_enabled:
            raise UnauthorizedPromotionError("Live checkpoint rollback is disabled pending independent verification")
        if promoter not in ALLOWED_PROMOTERS:
            raise UnauthorizedPromotionError(f"Unauthorized promoter: {promoter}")
        manifest = self.load_manifest(target_version)
        self.reconstruct_checkpoint(target_version)
        self.restore_training_state(target_version)
        active = self.get_active_version()
        if not active.get("active_version") or not active.get("etag"):
            raise CASConflictError("No active checkpoint is available for rollback")
        ancestor = active["active_version"]
        seen: Set[str] = set()
        allowed = False
        while ancestor is not None:
            if ancestor in seen:
                raise CyclicCheckpointError(f"Cycle detected while checking rollback ancestry at {ancestor}")
            seen.add(ancestor)
            if ancestor == target_version:
                allowed = True
                break
            ancestor = self.load_manifest(ancestor).parent_version
        if not allowed:
            raise UnauthorizedPromotionError("Rollback target is not an ancestor of the active checkpoint")
        pointer = json.dumps(
            {
                "protocol_version": PROTOCOL_VERSION,
                "active_version": target_version,
                "sha256": manifest.reconstructed_sha256,
                "generation": int(active.get("generation", 0)) + 1,
                "previous_version": active["active_version"],
                "rolled_back_by": promoter,
                "updated_at_utc": time.time(),
            },
            indent=2,
            sort_keys=True,
        ).encode("utf-8")
        self.adapter.compare_and_swap_bytes(self.ACTIVE_POINTER, active.get("etag"), pointer)
        return self.get_active_version()

def create_configured_storage_adapter(fallback_dir: Path) -> CheckpointStorageAdapter:
    """Select only a complete dedicated remote boundary; never reuse inference credentials.

    Files API 3.0 is selected only with its regional host, dedicated checkpoint
    token and explicitly scoped Volume path. Otherwise the separately configured
    Delta M2M adapter is selected; an incomplete remote configuration fails closed.
    """
    regional_host = os.environ.get("DATABRICKS_FILES_API_HOST", "").strip()
    checkpoint_token = os.environ.get("DATABRICKS_CHECKPOINT_TOKEN", "").strip()
    volume_path = os.environ.get("VINCENT_CHECKPOINT_VOLUME_PATH", "").strip()
    if regional_host or checkpoint_token or volume_path:
        if not (regional_host and checkpoint_token and volume_path):
            raise RuntimeError("Incomplete Files API 3.0 checkpoint configuration; refusing fallback")
        return DatabricksVolumeStorageAdapter(
            volume_base_path=volume_path,
            regional_host=regional_host,
            token=checkpoint_token,
        )
    from vincent.delta_checkpoint_store import checkpoint_storage_from_environment
    return checkpoint_storage_from_environment(fallback_dir)
