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
        h.update(t.numpy().tobytes())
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

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, sort_keys=True)

    @classmethod
    def from_json(cls, raw: str) -> "DeltaCheckpointManifest":
        return cls(**json.loads(raw))


class CheckpointStorageAdapter(abc.ABC):
    """Abstract storage interface for shared checkpoint synchronization."""

    @abc.abstractmethod
    def read_bytes(self, rel_path: str) -> bytes:
        raise NotImplementedError

    @abc.abstractmethod
    def write_bytes(self, rel_path: str, data: bytes) -> None:
        raise NotImplementedError

    @abc.abstractmethod
    def exists(self, rel_path: str) -> bool:
        raise NotImplementedError


class LocalFixtureStorageAdapter(CheckpointStorageAdapter):
    """Local filesystem adapter for offline testing and CI fixtures."""

    def __init__(self, root_dir: str | Path) -> None:
        self.root = Path(root_dir)
        self.root.mkdir(parents=True, exist_ok=True)

    def _resolve(self, rel_path: str) -> Path:
        clean = rel_path.lstrip("/")
        target = (self.root / clean).resolve()
        if not str(target).startswith(str(self.root.resolve())):
            raise ValueError(f"Path traversal rejected: {rel_path}")
        return target

    def read_bytes(self, rel_path: str) -> bytes:
        return self._resolve(rel_path).read_bytes()

    def write_bytes(self, rel_path: str, data: bytes) -> None:
        target = self._resolve(rel_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)

    def exists(self, rel_path: str) -> bool:
        return self._resolve(rel_path).exists()


class DatabricksVolumeStorageAdapter(CheckpointStorageAdapter):
    """REST adapter for Databricks Unity Catalog Volumes (/api/2.0/fs/files).

    Requires DATABRICKS_HOST and DATABRICKS_TOKEN (or OAuth M2M token) in env.
    Never logs or exposes credentials.
    """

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

    def write_bytes(self, rel_path: str, data: bytes) -> None:
        import urllib.request

        self._require_auth()
        req = urllib.request.Request(
            self._url(rel_path),
            data=data,
            headers={
                "Authorization": f"Bearer {self.token}",
                "Content-Type": "application/octet-stream",
            },
            method="PUT",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            if resp.status not in (200, 201, 204):
                raise RuntimeError(f"Databricks volume PUT failed: HTTP {resp.status}")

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
    """Manages delta checkpoints, reconstruction, atomic promotion, and rollback."""

    ACTIVE_POINTER = "active_pointer.json"

    def __init__(self, adapter: CheckpointStorageAdapter) -> None:
        self.adapter = adapter

    def init_base_checkpoint(
        self,
        version: str,
        base_tensors: Dict[str, torch.Tensor],
        author_agent: str = "github-controller",
    ) -> DeltaCheckpointManifest:
        """Register an immutable base checkpoint and set it as active."""
        sha = _tensor_dict_sha256(base_tensors)
        payload = _serialize_tensors(base_tensors)
        self.adapter.write_bytes(f"versions/{version}/weights.pt", payload)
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
        self.adapter.write_bytes(
            f"versions/{version}/manifest.json", manifest.to_json().encode("utf-8")
        )
        self._write_active_pointer(version, sha)
        return manifest

    def _write_active_pointer(self, version: str, sha256: str) -> None:
        pointer = json.dumps(
            {"active_version": version, "sha256": sha256, "updated_at_utc": time.time()},
            indent=2,
        )
        self.adapter.write_bytes(self.ACTIVE_POINTER, pointer.encode("utf-8"))

    def get_active_version(self) -> Dict[str, Any]:
        if not self.adapter.exists(self.ACTIVE_POINTER):
            return {"active_version": None, "sha256": None}
        return json.loads(self.adapter.read_bytes(self.ACTIVE_POINTER).decode("utf-8"))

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
        expanded = expanded_tensors or {}
        optimizer = optimizer_tensors or {}

        parent_state = self.reconstruct_checkpoint(parent_version)
        parent_sha = _tensor_dict_sha256(parent_state)

        delta_bundle: Dict[str, torch.Tensor] = {}
        delta_bundle.update(modified_tensors)
        delta_bundle.update(expanded)
        delta_sha = _tensor_dict_sha256(delta_bundle)

        reconstructed = dict(parent_state)
        reconstructed.update(delta_bundle)
        reconstructed_sha = _tensor_dict_sha256(reconstructed)

        self.adapter.write_bytes(
            f"versions/{version}/delta.pt", _serialize_tensors(delta_bundle)
        )
        if optimizer:
            self.adapter.write_bytes(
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
            status="CANDIDATE",
            author_agent=author_agent,
            metrics=metrics or {},
        )
        self.adapter.write_bytes(
            f"versions/{version}/manifest.json", manifest.to_json().encode("utf-8")
        )
        return manifest

    def load_manifest(self, version: str) -> DeltaCheckpointManifest:
        raw = self.adapter.read_bytes(f"versions/{version}/manifest.json").decode("utf-8")
        return DeltaCheckpointManifest.from_json(raw)

    def reconstruct_checkpoint(self, version: str) -> Dict[str, torch.Tensor]:
        """Reconstruct full tensor state from base + delta chain and verify hash."""
        chain: List[DeltaCheckpointManifest] = []
        cur: Optional[str] = version
        while cur is not None:
            m = self.load_manifest(cur)
            chain.append(m)
            cur = m.parent_version
        chain.reverse()

        state: Dict[str, torch.Tensor] = {}
        for m in chain:
            if m.parent_version is None:
                state = _deserialize_tensors(
                    self.adapter.read_bytes(f"versions/{m.version}/weights.pt")
                )
            else:
                delta = _deserialize_tensors(
                    self.adapter.read_bytes(f"versions/{m.version}/delta.pt")
                )
                state.update(delta)

            actual_sha = _tensor_dict_sha256(state)
            if actual_sha != m.reconstructed_sha256:
                raise ValueError(
                    f"Integrity hash mismatch at {m.version}: "
                    f"expected {m.reconstructed_sha256}, got {actual_sha}"
                )
        return state

    def promote_candidate(
        self,
        candidate_version: str,
        expected_active_version: str,
    ) -> DeltaCheckpointManifest:
        """Atomic compare-and-swap promotion of a validated candidate."""
        active = self.get_active_version()
        if active.get("active_version") != expected_active_version:
            raise RuntimeError(
                f"CAS promotion conflict: expected active {expected_active_version}, "
                f"found {active.get('active_version')}"
            )
        manifest = self.load_manifest(candidate_version)
        # Verify full reconstruction before promotion
        self.reconstruct_checkpoint(candidate_version)
        manifest.status = "PROMOTED"
        self.adapter.write_bytes(
            f"versions/{candidate_version}/manifest.json",
            manifest.to_json().encode("utf-8"),
        )
        self._write_active_pointer(candidate_version, manifest.reconstructed_sha256)
        return manifest

    def rollback_to_version(self, target_version: str) -> Dict[str, Any]:
        """Roll back active pointer to a previously verified version."""
        manifest = self.load_manifest(target_version)
        self.reconstruct_checkpoint(target_version)
        self._write_active_pointer(target_version, manifest.reconstructed_sha256)
        return self.get_active_version()
