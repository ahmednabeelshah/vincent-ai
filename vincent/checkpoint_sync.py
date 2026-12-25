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
import random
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


def _serialize_obj(obj: Any) -> bytes:
    buf = io.BytesIO()
    torch.save(obj, buf)
    return buf.getvalue()


def _deserialize_obj(data: bytes) -> Any:
    buf = io.BytesIO(data)
    return torch.load(buf, map_location="cpu", weights_only=True)


def capture_rng_state() -> Dict[str, Any]:
    """Capture Python, NumPy and Torch RNG states for durable CPU continuation."""
    state: Dict[str, Any] = {"torch_cpu": torch.get_rng_state(), "python_random": random.getstate()}
    try:
        import numpy as np
        name, keys, pos, has_gauss, cached = np.random.get_state()
        state["numpy_random"] = {
            "algorithm": name,
            "keys": torch.as_tensor(keys.astype("int64")),
            "position": int(pos),
            "has_gauss": int(has_gauss),
            "cached_gaussian": float(cached),
        }
    except ImportError:
        state["numpy_random"] = None
    if torch.cuda.is_available():
        state["torch_cuda_all"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: Dict[str, Any]) -> None:
    """Restore Python, NumPy and Torch RNG states when present."""
    if "python_random" in state:
        random.setstate(tuple(state["python_random"]))
    numpy_state = state.get("numpy_random")
    if numpy_state:
        try:
            import numpy as np
            np.random.set_state((
                str(numpy_state["algorithm"]),
                numpy_state["keys"].cpu().numpy().astype("uint32"),
                int(numpy_state["position"]),
                int(numpy_state["has_gauss"]),
                float(numpy_state["cached_gaussian"]),
            ))
        except ImportError:
            raise RuntimeError("NumPy RNG state exists but NumPy is unavailable")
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
        clean = rel_path.lstrip("/")
        if ".." in Path(clean).parts:
            raise ValueError(f"Path traversal rejected: {rel_path}")
        target = (self.root / clean).resolve()
        if not str(target).startswith(str(self.root) + os.sep) and target != self.root:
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
    """REST adapter for Databricks Unity Catalog Volumes (/api/2.0/fs/files)."""

    def __init__(
        self,
        volume_base_path: str,
        host: Optional[str] = None,
        token: Optional[str] = None,
        timeout_sec: int = 30,
    ) -> None:
        self.volume_base_path = volume_base_path.rstrip("/")
        self.host = (host or os.environ.get("DATABRICKS_HOST", "")).rstrip("/")
        self.token = token or os.environ.get("DATABRICKS_TOKEN", "")
        self.timeout_sec = timeout_sec

    def _require_auth(self) -> None:
        if not self.host or not self.token:
            raise RuntimeError(
                "Missing Databricks credentials (DATABRICKS_HOST / DATABRICKS_TOKEN)"
            )

    def _url(self, rel_path: str) -> str:
        clean = rel_path.lstrip("/")
        if ".." in Path(clean).parts:
            raise ValueError(f"Path traversal rejected: {rel_path}")
        return f"{self.host}/api/2.0/fs/files{self.volume_base_path}/{clean}"

    def read_bytes(self, rel_path: str) -> bytes:
        import urllib.request

        self._require_auth()
        req = urllib.request.Request(
            self._url(rel_path),
            headers={"Authorization": f"Bearer {self.token}"},
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            return resp.read()

    def write_immutable_bytes(self, rel_path: str, data: bytes) -> None:
        import urllib.error
        import urllib.request

        self._require_auth()
        req = urllib.request.Request(
            self._url(rel_path),
            data=data,
            headers={
                "Authorization": f"Bearer {self.token}",
                "Content-Type": "application/octet-stream",
                "If-None-Match": "*",
            },
            method="PUT",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                if resp.status not in (200, 201, 204):
                    raise RuntimeError(f"Databricks volume PUT failed: HTTP {resp.status}")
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
                etag = resp.headers.get("ETag") or _bytes_sha256(data)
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

        self._require_auth()
        headers = {
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/octet-stream",
        }
        if expected_etag is None:
            headers["If-None-Match"] = "*"
        else:
            headers["If-Match"] = expected_etag

        req = urllib.request.Request(
            self._url(rel_path),
            data=data,
            headers=headers,
            method="PUT",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                return resp.headers.get("ETag") or _bytes_sha256(data)
        except urllib.error.HTTPError as exc:
            if exc.code in (409, 412):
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
        lease_token: Optional[str] = None,
        fencing_generation: Optional[int] = None,
    ) -> DeltaCheckpointManifest:
        _validate_version(version)
        _validate_version(parent_version)
        is_remote = isinstance(self.adapter, DatabricksVolumeStorageAdapter)
        if is_remote or lease_token is not None or fencing_generation is not None:
            if not lease_token or fencing_generation is None:
                raise UnauthorizedPromotionError("Both lease_token and fencing_generation are required")
            self.validate_writer_lease(author_agent, lease_token, fencing_generation)
        if self.adapter.exists(f"versions/{version}/manifest.json"):
            raise ImmutableVersionError(f"Version {version} already exists")

        parent_manifest = self.load_manifest(parent_version)
        if parent_manifest.status not in ("PROMOTED", "VALIDATED", "CANDIDATE"):
            raise CheckpointSyncError(
                f"Parent {parent_version} has invalid status {parent_manifest.status}"
            )

        parent_state = self.reconstruct_checkpoint(parent_version)
        parent_sha = _tensor_dict_sha256(parent_state)

        expanded = expanded_tensors or {}
        delta_bundle: Dict[str, torch.Tensor] = {}
        delta_bundle.update(modified_tensors)
        delta_bundle.update(expanded)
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
        for m in chain:
            if m.parent_version is None:
                state = _deserialize_obj(
                    self.adapter.read_bytes(f"versions/{m.version}/weights.pt")
                )
            else:
                delta = _deserialize_obj(
                    self.adapter.read_bytes(f"versions/{m.version}/delta.pt")
                )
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

        if receipt is not None:
            if signing_key is None or not receipt.verify(signing_key):
                raise UnauthorizedPromotionError("Acceptance receipt signature verification failed")
            if (
                receipt.candidate_version != candidate_version
                or receipt.candidate_reconstructed_sha256 != manifest.reconstructed_sha256
                or receipt.parent_version != (manifest.parent_version or "")
                or receipt.parent_sha256 != manifest.parent_sha256
            ):
                raise UnauthorizedPromotionError("Acceptance receipt hash binding mismatch")

        active = self.get_active_version()
        if active.get("active_version") != expected_active_version:
            raise CASConflictError(
                f"Expected active {expected_active_version}, found {active.get('active_version')}"
            )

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
        self.adapter.write_immutable_bytes(
            f"versions/{candidate_version}/promoted.json",
            json.dumps({"status": "PROMOTED", "promoted_by": promoter, "ts": time.time()}).encode("utf-8"),
        )
        manifest.status = "PROMOTED"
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


def create_configured_storage_adapter(fallback_dir: Path) -> CheckpointStorageAdapter:
    """Select DatabricksVolumeStorageAdapter when remote config is present, else local."""
    host = os.environ.get("DATABRICKS_HOST", "").strip()
    volume_path = os.environ.get("VINCENT_CHECKPOINT_VOLUME_PATH", "").strip()
    if host and volume_path:
        return DatabricksVolumeStorageAdapter(volume_base_path=volume_path, host=host)
    return LocalFixtureStorageAdapter(fallback_dir)
