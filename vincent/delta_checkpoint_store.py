"""Files API 2.0 + Delta transaction-log checkpoint adapter.

Immutable payloads live in a dedicated Unity Catalog Volume. The active pointer
is carried in a Delta table's metadata configuration and advanced by atomically
creating the next immutable Delta transaction-log version. No SQL warehouse,
Jobs API, inference credential, or Files API 3.0 preview is required.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from vincent.checkpoint_sync import (
    CASConflictError,
    CheckpointStorageAdapter,
    CheckpointSyncError,
    CorruptedManifestError,
    ImmutableVersionError,
    _safe_rel_path,
)

_DELTA_LOG = "_delta_pointer/_delta_log"
_POINTER_PROPERTY = "vincent.active_pointer_json"
_REQUEST_PROPERTY = "vincent.request_sha256"
_COMMIT_RE = re.compile(r"^(\d{20})\.json$")
_SCHEMA = {
    "type": "struct",
    "fields": [{
        "name": "pointer_marker",
        "type": "string",
        "nullable": True,
        "metadata": {},
    }],
}


class _DatabricksM2MToken:
    """Short-lived, narrowly scoped workspace OAuth token provider."""

    def __init__(self, host: str, client_id: str, client_secret: str, timeout_sec: int):
        self.host = host.rstrip("/")
        self.client_id = client_id
        self.client_secret = client_secret
        self.timeout_sec = max(1, int(timeout_sec))
        self._token = ""
        self._expires_at = 0.0

    def get(self) -> str:
        if self._token and time.monotonic() < self._expires_at - 60:
            return self._token
        credentials = base64.b64encode(
            f"{self.client_id}:{self.client_secret}".encode("utf-8")
        ).decode("ascii")
        body = urllib.parse.urlencode({
            "grant_type": "client_credentials",
            "scope": "files",
        }).encode("ascii")
        request = urllib.request.Request(
            self.host + "/oidc/v1/token",
            data=body,
            headers={
                "Authorization": "Basic " + credentials,
                "Content-Type": "application/x-www-form-urlencoded",
                "Accept": "application/json",
                "User-Agent": "vincent-delta-checkpoint/1",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_sec) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError, ValueError):
            raise CheckpointSyncError("Databricks checkpoint OAuth token request failed") from None
        token = payload.get("access_token")
        expires = payload.get("expires_in", 3600)
        if not isinstance(token, str) or not token or not isinstance(expires, (int, float)):
            raise CheckpointSyncError("Databricks OAuth response is malformed")
        self._token = token
        self._expires_at = time.monotonic() + max(60, float(expires))
        return self._token


class DeltaVolumeStorageAdapter(CheckpointStorageAdapter):
    """Volume-backed immutable objects with a Delta-log transactional pointer.

    Files API 2.0 create-only PUT is used for every object and Delta commit.
    The Delta log's monotonically increasing version filename is the atomic
    serialization point. The adapter never overwrites an object or commit.
    """

    def __init__(
        self,
        volume_base_path: Optional[str] = None,
        host: Optional[str] = None,
        client_id: Optional[str] = None,
        client_secret: Optional[str] = None,
        timeout_sec: int = 30,
        namespace: str = "",
        *,
        allow_insecure_localhost: bool = False,
    ):
        self.volume_base_path = (
            volume_base_path or os.environ.get("DATABRICKS_CHECKPOINT_VOLUME", "")
        ).rstrip("/")
        self.host = (host or os.environ.get("DATABRICKS_HOST", "")).rstrip("/")
        client_id = client_id or os.environ.get("DATABRICKS_CHECKPOINT_CLIENT_ID", "")
        client_secret = client_secret or os.environ.get("DATABRICKS_CHECKPOINT_CLIENT_SECRET", "")
        parts = self.volume_base_path.split("/")
        if (
            len(parts) != 5 or parts[0] != "" or parts[1] != "Volumes"
            or any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._=-]{0,127}", p) for p in parts[2:])
        ):
            raise ValueError("Checkpoint Volume must be /Volumes/<catalog>/<schema>/<volume>")
        parsed = urllib.parse.urlsplit(self.host)
        local_http = allow_insecure_localhost and parsed.hostname in ("localhost", "127.0.0.1", "::1")
        if (
            (parsed.scheme != "https" and not local_http) or not parsed.hostname or parsed.username
            or parsed.password or parsed.query or parsed.fragment or parsed.path not in ("", "/")
        ):
            raise ValueError("DATABRICKS_HOST must be an HTTPS workspace origin")
        if not client_id or not client_secret:
            raise RuntimeError(
                "DATABRICKS_CHECKPOINT_CLIENT_ID and DATABRICKS_CHECKPOINT_CLIENT_SECRET are required"
            )
        self._token_provider = _DatabricksM2MToken(
            self.host, client_id, client_secret, timeout_sec
        )
        self.timeout_sec = max(1, int(timeout_sec))
        self.namespace = _safe_rel_path(namespace) if namespace else ""
        self.delta_log_path = _DELTA_LOG

    @classmethod
    def from_environment(cls) -> "DeltaVolumeStorageAdapter":
        return cls()

    @classmethod
    def from_environment_with_namespace(cls, namespace: str) -> "DeltaVolumeStorageAdapter":
        return cls(namespace=namespace)

    @staticmethod
    def _safe_storage_path(rel_path: str) -> str:
        # Delta Lake reserves underscore-prefixed transaction-log directories.
        # Permit only these two exact internal components; user paths remain strict.
        raw = str(rel_path).replace("\\", "/").strip("/")
        parts = raw.split("/")
        if not raw or any(
            part in ("", ".", "..")
            or (
                part not in ("_delta_pointer", "_delta_log")
                and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._=-]{0,127}", part)
            )
            for part in parts
        ):
            raise ValueError("Checkpoint storage path contains an invalid component")
        return "/".join(parts)

    def _absolute(self, rel_path: str) -> str:
        clean = self._safe_storage_path(rel_path)
        if self.namespace:
            clean = self.namespace + "/" + clean
        return self.volume_base_path + "/" + clean

    @staticmethod
    def _encoded_path(path: str) -> str:
        return urllib.parse.quote(path, safe="/-._~=")

    def _request(
        self,
        method: str,
        endpoint: str,
        *,
        data: Optional[bytes] = None,
        headers: Optional[Dict[str, str]] = None,
        expected: Tuple[int, ...] = (200,),
    ) -> Tuple[int, bytes, Dict[str, str]]:
        request_headers = {
            "Authorization": "Bearer " + self._token_provider.get(),
            "Accept": "application/json, application/octet-stream",
            "User-Agent": "vincent-delta-checkpoint/1",
        }
        if data is not None:
            request_headers["Content-Type"] = "application/octet-stream"
            request_headers["Content-Length"] = str(len(data))
        if headers:
            request_headers.update(headers)
        request = urllib.request.Request(
            self.host + endpoint, data=data, headers=request_headers, method=method
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_sec) as response:
                payload = response.read()
                if response.status not in expected:
                    raise CheckpointSyncError(
                        f"Unexpected Databricks Files API status {response.status}"
                    )
                return response.status, payload, dict(response.headers.items())
        except urllib.error.HTTPError as exc:
            detail = b""
            try:
                detail = exc.read(4096)
            except OSError:
                pass
            if exc.code == 404:
                raise FileNotFoundError(endpoint) from None
            if exc.code in (409, 412):
                raise ImmutableVersionError("Databricks create-only object already exists") from None
            if exc.code in (401, 403):
                raise PermissionError("Databricks checkpoint Volume access denied") from None
            if exc.code == 400 and b"RESOURCE_ALREADY_EXISTS" in detail:
                raise ImmutableVersionError("Databricks create-only object already exists") from None
            raise CheckpointSyncError(
                f"Databricks Files API request failed (HTTP {exc.code})"
            ) from None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise CheckpointSyncError(
                f"Databricks Files API transport failed ({type(exc).__name__})"
            ) from None

    def _file_endpoint(self, absolute_path: str) -> str:
        return "/api/2.0/fs/files" + self._encoded_path(absolute_path)

    def _directory_endpoint(self, absolute_path: str) -> str:
        return "/api/2.0/fs/directories" + self._encoded_path(absolute_path.rstrip("/") + "/")

    def _ensure_directory(self, absolute_path: str) -> None:
        try:
            self._request("PUT", self._directory_endpoint(absolute_path), expected=(200, 201, 204))
        except ImmutableVersionError:
            # Directory PUT is documented as idempotent; tolerate an API
            # implementation that reports already-exists as a conflict.
            return

    def _ensure_parent(self, absolute_path: str) -> None:
        relative = absolute_path[len(self.volume_base_path):].strip("/")
        parts = relative.split("/")[:-1]
        for index in range(1, len(parts) + 1):
            self._ensure_directory(self.volume_base_path + "/" + "/".join(parts[:index]))

    def read_bytes(self, rel_path: str) -> bytes:
        _, payload, _ = self._request("GET", self._file_endpoint(self._absolute(rel_path)))
        return payload

    def write_immutable_bytes(self, rel_path: str, data: bytes) -> None:
        absolute = self._absolute(rel_path)
        self._ensure_parent(absolute)
        endpoint = self._file_endpoint(absolute) + "?overwrite=false"
        try:
            self._request("PUT", endpoint, data=data, expected=(200, 201, 204))
        except ImmutableVersionError:
            raise ImmutableVersionError(
                f"Immutable checkpoint object already exists: {rel_path}"
            ) from None

    def exists(self, rel_path: str) -> bool:
        try:
            self._request("HEAD", self._file_endpoint(self._absolute(rel_path)))
            return True
        except FileNotFoundError:
            return False

    def _list_delta_versions(self) -> List[int]:
        absolute = self._absolute(self.delta_log_path)
        endpoint = self._directory_endpoint(absolute)
        page_token: Optional[str] = None
        versions: set[int] = set()
        while True:
            url = endpoint
            if page_token:
                url += "?page_token=" + urllib.parse.quote(page_token, safe="")
            try:
                _, payload, _ = self._request("GET", url)
            except FileNotFoundError:
                return []
            try:
                listing = json.loads(payload.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                raise CorruptedManifestError("Delta transaction-log directory listing is malformed") from None
            for item in listing.get("contents", []):
                name = str(item.get("path", "")).rstrip("/").rsplit("/", 1)[-1]
                match = _COMMIT_RE.fullmatch(name)
                if match:
                    versions.add(int(match.group(1)))
            page_token = listing.get("next_page_token")
            if not page_token:
                break
        ordered = sorted(versions)
        if ordered and ordered != list(range(ordered[-1] + 1)):
            raise CorruptedManifestError("Delta transaction log has a missing commit version")
        return ordered

    @staticmethod
    def _parse_commit(raw: bytes) -> Dict[str, Any]:
        metadata: Optional[Dict[str, Any]] = None
        try:
            for line in raw.decode("utf-8").splitlines():
                if not line.strip():
                    continue
                action = json.loads(line)
                if "metaData" in action:
                    metadata = action["metaData"]
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise CorruptedManifestError("Delta transaction-log commit is malformed") from None
        if not isinstance(metadata, dict) or not isinstance(metadata.get("configuration"), dict):
            raise CorruptedManifestError("Delta transaction-log commit has no metadata configuration")
        return metadata

    def _latest_snapshot(self) -> Optional[Tuple[Dict[str, Any], bytes, int]]:
        versions = self._list_delta_versions()
        if not versions:
            return None
        version = versions[-1]
        rel = f"{self.delta_log_path}/{version:020d}.json"
        raw = self.read_bytes(rel)
        return self._parse_commit(raw), raw, version

    @staticmethod
    def _pointer_from_metadata(metadata: Dict[str, Any]) -> bytes:
        raw = metadata["configuration"].get(_POINTER_PROPERTY)
        if not isinstance(raw, str):
            raise CorruptedManifestError("Delta checkpoint pointer property is missing")
        expected_request_hash = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        if metadata["configuration"].get(_REQUEST_PROPERTY) != expected_request_hash:
            raise CorruptedManifestError("Delta checkpoint pointer request hash mismatch")
        table_format = metadata.get("format")
        if not isinstance(table_format, dict) or table_format.get("provider") != "delta":
            raise CorruptedManifestError("Checkpoint pointer log is not a Delta table")
        if metadata.get("schemaString") != json.dumps(_SCHEMA, sort_keys=True, separators=(",", ":")):
            raise CorruptedManifestError("Delta checkpoint pointer schema is incompatible")
        try:
            pointer = json.loads(raw)
        except json.JSONDecodeError:
            raise CorruptedManifestError("Delta checkpoint pointer property is malformed") from None
        if not isinstance(pointer, dict):
            raise CorruptedManifestError("Delta checkpoint pointer is not an object")
        return raw.encode("utf-8")

    def read_with_etag(self, rel_path: str) -> Tuple[Optional[bytes], Optional[str]]:
        if _safe_rel_path(rel_path) != "active_pointer.json":
            try:
                return self.read_bytes(rel_path), None
            except FileNotFoundError:
                return None, None
        snapshot = self._latest_snapshot()
        if snapshot is None:
            return None, None
        metadata, commit_bytes, _ = snapshot
        pointer = self._pointer_from_metadata(metadata)
        return pointer, hashlib.sha256(commit_bytes).hexdigest()

    def _new_metadata(
        self, pointer: Dict[str, Any], previous: Optional[Dict[str, Any]]
    ) -> Dict[str, Any]:
        pointer_json = json.dumps(pointer, sort_keys=True, separators=(",", ":"))
        configuration = dict(previous.get("configuration", {})) if previous else {}
        configuration[_POINTER_PROPERTY] = pointer_json
        configuration[_REQUEST_PROPERTY] = hashlib.sha256(pointer_json.encode("utf-8")).hexdigest()
        if previous:
            metadata = dict(previous)
            metadata["configuration"] = configuration
            return metadata
        return {
            "id": str(uuid.uuid4()),
            "name": "vincent_checkpoint_pointer",
            "description": "Vincent immutable checkpoint pointer; payloads are stored beside this Delta log.",
            "format": {"provider": "delta", "options": {}},
            "schemaString": json.dumps(_SCHEMA, sort_keys=True, separators=(",", ":")),
            "partitionColumns": [],
            "configuration": configuration,
            "createdTime": int(time.time() * 1000),
        }

    @staticmethod
    def _commit_bytes(metadata: Dict[str, Any], pointer: Dict[str, Any], initial: bool) -> bytes:
        now_ms = int(time.time() * 1000)
        actions: List[Dict[str, Any]] = []
        if initial:
            actions.append({"protocol": {"minReaderVersion": 1, "minWriterVersion": 2}})
        actions.append({"metaData": metadata})
        actions.append({
            "commitInfo": {
                "timestamp": now_ms,
                "operation": "SET TBLPROPERTIES",
                "operationParameters": {"properties": json.dumps({
                    _POINTER_PROPERTY: metadata["configuration"][_POINTER_PROPERTY],
                    _REQUEST_PROPERTY: metadata["configuration"][_REQUEST_PROPERTY],
                }, sort_keys=True)},
                "isBlindAppend": False,
                "engineInfo": "VincentDeltaCheckpoint/1",
                "userMetadata": json.dumps(pointer, sort_keys=True, separators=(",", ":")),
            }
        })
        return ("\n".join(json.dumps(a, sort_keys=True, separators=(",", ":")) for a in actions) + "\n").encode("utf-8")

    def compare_and_swap_bytes(
        self, rel_path: str, expected_etag: Optional[str], data: bytes
    ) -> str:
        if _safe_rel_path(rel_path) != "active_pointer.json":
            raise CheckpointSyncError("Delta transaction adapter only CAS-writes active_pointer.json")
        try:
            pointer = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise CorruptedManifestError("Requested checkpoint pointer is malformed") from None
        if not isinstance(pointer, dict):
            raise CorruptedManifestError("Requested checkpoint pointer must be an object")

        canonical_pointer = json.dumps(pointer, sort_keys=True, separators=(",", ":")).encode("utf-8")
        snapshot = self._latest_snapshot()
        if snapshot is None:
            if expected_etag is not None:
                raise CASConflictError("Delta pointer disappeared before commit")
            previous_metadata = None
            next_version = 0
            expected_generation = 0
        else:
            previous_metadata, current_commit, latest_version = snapshot
            current_etag = hashlib.sha256(current_commit).hexdigest()
            current_pointer = json.loads(self._pointer_from_metadata(previous_metadata).decode("utf-8"))
            if current_etag != expected_etag:
                if self._pointer_from_metadata(previous_metadata) == canonical_pointer:
                    return current_etag
                raise CASConflictError("Delta pointer changed since the expected generation")
            next_version = latest_version + 1
            expected_generation = int(current_pointer.get("generation", -1)) + 1
            if pointer.get("previous_version") != current_pointer.get("active_version"):
                raise CASConflictError("Delta pointer parent does not match the committed active version")
        if pointer.get("generation") != expected_generation:
            raise CASConflictError("Delta pointer generation is stale or non-consecutive")
        metadata = self._new_metadata(pointer, previous_metadata)
        commit = self._commit_bytes(metadata, pointer, initial=(snapshot is None))
        rel_commit = f"{self.delta_log_path}/{next_version:020d}.json"
        try:
            self.write_immutable_bytes(rel_commit, commit)
        except (ImmutableVersionError, CheckpointSyncError):
            # Reconcile a competing create-only commit and ambiguous transport
            # response. Only the exact requested pointer is idempotent.
            latest = self._latest_snapshot()
            if latest is not None:
                latest_metadata, latest_commit, _ = latest
                try:
                    committed_pointer = self._pointer_from_metadata(latest_metadata)
                except CorruptedManifestError:
                    committed_pointer = b""
                if committed_pointer == canonical_pointer:
                    return hashlib.sha256(latest_commit).hexdigest()
                raise CASConflictError("Another writer committed this Delta version first") from None
            raise
        return hashlib.sha256(commit).hexdigest()


def checkpoint_storage_from_environment(work_dir: Path) -> CheckpointStorageAdapter:
    """Select remote Delta storage only when its complete checkpoint boundary is present."""
    checkpoint_names = (
        "DATABRICKS_CHECKPOINT_CLIENT_ID",
        "DATABRICKS_CHECKPOINT_CLIENT_SECRET",
        "DATABRICKS_CHECKPOINT_VOLUME",
    )
    present = [bool(os.environ.get(name)) for name in checkpoint_names]
    if not any(present):
        from vincent.checkpoint_sync import LocalFixtureStorageAdapter
        return LocalFixtureStorageAdapter(work_dir / "checkpoint_sync_store")
    if not all(present):
        raise RuntimeError("Partial Databricks checkpoint configuration; refusing local fallback")
    if not os.environ.get("DATABRICKS_HOST"):
        raise RuntimeError("DATABRICKS_HOST is required for Databricks checkpoint OAuth")
    return DeltaVolumeStorageAdapter.from_environment()
