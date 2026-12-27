"""Storage-only Databricks Unity Catalog Volumes client (zero compute).

Uses ONLY the Databricks Files REST API (`/api/2.0/fs/`). Never submits jobs,
clusters, SQL statements, or any compute workload. Never prints or logs tokens.

Authentication precedence:
  1. OAuth M2M via `DATABRICKS_CHECKPOINT_CLIENT_ID` + `DATABRICKS_CHECKPOINT_CLIENT_SECRET`
  2. OAuth M2M via `DATABRICKS_CLIENT_ID` + `DATABRICKS_CLIENT_SECRET`
  3. Bearer token via `DATABRICKS_TOKEN`
"""
from __future__ import annotations

import hashlib
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_CANDIDATE_VOLUME = "/Volumes/workspace/default/vincent_checkpoint_sync/candidate-four-source-pr146-cbecca1"
PINNED_CANDIDATE_MANIFEST_SHA256 = "55b00b1b17d6c2a81502cac80b7bd6e61b7c3a52328ad63b7a1ffc2bf641171c"
EXPECTED_TOTAL_COEFFICIENTS = 617_426_443
EXPECTED_TRAINABLE_COEFFICIENTS = 73_586_059
EXPECTED_FROZEN_COEFFICIENTS = 543_840_384
EXPECTED_PHYSICAL_ELEMENTS = 617_604_400
EXPECTED_TENSOR_COUNT = 645
EXPECTED_PEER_COUNT = 27

# Immutable/protected Volume prefixes that must never be written to.
_PROTECTED_SUBPATHS = (
    "/candidate-four-source-pr146-cbecca1",
    "/_staging",
    "/verification",
)


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _oauth_m2m_token(host: str, client_id: str, client_secret: str) -> str:
    url = f"{host}/oidc/v1/token"
    body = urllib.parse.urlencode(
        {"grant_type": "client_credentials", "scope": "all-apis"}
    ).encode("utf-8")
    import base64

    basic = base64.b64encode(f"{client_id}:{client_secret}".encode("utf-8")).decode("ascii")
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Authorization": f"Basic {basic}",
            "Content-Type": "application/x-www-form-urlencoded",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    tok = payload.get("access_token")
    if not tok:
        raise RuntimeError("OAuth M2M token response omitted access_token")
    return str(tok)


def resolve_storage_auth() -> Tuple[str, str, str]:
    """Return ``(host, bearer_token, auth_mode)`` without logging secrets."""
    host = (os.environ.get("DATABRICKS_HOST") or "").strip().rstrip("/")
    if not host.startswith("https://"):
        raise RuntimeError("DATABRICKS_HOST (https://...) is required")

    ckpt_id = (os.environ.get("DATABRICKS_CHECKPOINT_CLIENT_ID") or "").strip()
    ckpt_sec = (os.environ.get("DATABRICKS_CHECKPOINT_CLIENT_SECRET") or "").strip()
    if ckpt_id and ckpt_sec:
        try:
            tok = _oauth_m2m_token(host, ckpt_id, ckpt_sec)
            return host, tok, "oauth_m2m_checkpoint"
        except Exception:
            pass

    cid = (os.environ.get("DATABRICKS_CLIENT_ID") or "").strip()
    csec = (os.environ.get("DATABRICKS_CLIENT_SECRET") or "").strip()
    if cid and csec:
        try:
            tok = _oauth_m2m_token(host, cid, csec)
            return host, tok, "oauth_m2m_default"
        except Exception:
            pass

    pat = (os.environ.get("DATABRICKS_TOKEN") or "").strip()
    if pat:
        return host, pat, "bearer_token"

    raise RuntimeError("No usable Databricks storage credentials configured")


def _is_retryable_error(exc: BaseException) -> bool:
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code in (429, 500, 502, 503, 504)
    if isinstance(exc, (urllib.error.URLError, TimeoutError, ConnectionError, OSError)):
        return True
    return False


def _retry_sleep(attempt: int, base_delay: float = 1.0, max_delay: float = 16.0) -> None:
    import random
    import time

    delay = min(max_delay, base_delay * (2 ** attempt)) * (0.5 + 0.5 * random.random())
    time.sleep(delay)


class DatabricksVolumeStorageClient:
    """Strict Files-API-only client for Unity Catalog Volumes."""

    def __init__(self, host: str, token: str, auth_mode: str, *, max_retries: int = 3) -> None:
        self.host = host.rstrip("/")
        self._token = token
        self.auth_mode = auth_mode
        self.max_retries = max(0, int(max_retries))

    @classmethod
    def from_env(cls) -> "DatabricksVolumeStorageClient":
        host, tok, mode = resolve_storage_auth()
        return cls(host, tok, mode)

    def _headers(self, extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
        h = {"Authorization": f"Bearer {self._token}"}
        if extra:
            h.update(extra)
        return h

    def _assert_writable_path(self, volume_path: str) -> None:
        if not volume_path.startswith("/Volumes/"):
            raise ValueError("Path must start with /Volumes/")
        norm = volume_path.rstrip("/")
        for protected in _PROTECTED_SUBPATHS:
            if protected in norm:
                raise PermissionError(f"Refusing to write to protected volume path: {protected}")

    def list_dir(self, volume_path: str) -> List[Dict[str, Any]]:
        url = f"{self.host}/api/2.0/fs/directories{volume_path}"
        last_exc: Optional[BaseException] = None
        for attempt in range(self.max_retries + 1):
            try:
                req = urllib.request.Request(url, headers=self._headers(), method="GET")
                with urllib.request.urlopen(req, timeout=30) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                return list(data.get("contents", []))
            except BaseException as exc:
                last_exc = exc
                if attempt >= self.max_retries or not _is_retryable_error(exc):
                    raise
                _retry_sleep(attempt)
        raise last_exc  # type: ignore[misc]

    def download_file(self, volume_path: str, dest: Path, expected_sha256: Optional[str] = None) -> str:
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        url = f"{self.host}/api/2.0/fs/files{volume_path}"
        last_exc: Optional[BaseException] = None
        for attempt in range(self.max_retries + 1):
            try:
                req = urllib.request.Request(url, headers=self._headers(), method="GET")
                h = hashlib.sha256()
                with urllib.request.urlopen(req, timeout=300) as resp, tmp.open("wb") as out:
                    for chunk in iter(lambda: resp.read(4 * 1024 * 1024), b""):
                        out.write(chunk)
                        h.update(chunk)
                sha = h.hexdigest()
                if expected_sha256 and sha != expected_sha256:
                    tmp.unlink(missing_ok=True)
                    raise ValueError(
                        f"SHA-256 mismatch for {volume_path}: expected {expected_sha256}, got {sha}"
                    )
                os.replace(tmp, dest)
                return sha
            except BaseException as exc:
                last_exc = exc
                if isinstance(exc, ValueError):
                    raise
                if attempt >= self.max_retries or not _is_retryable_error(exc):
                    tmp.unlink(missing_ok=True)
                    raise
                _retry_sleep(attempt)
        raise last_exc  # type: ignore[misc]

    def download_file_if_exists(self, volume_path: str, dest: Path) -> bool:
        try:
            self.download_file(volume_path, dest)
            return True
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return False
            raise

    def upload_file(self, local_path: Path, volume_path: str, *, overwrite: bool = True) -> None:
        self._assert_writable_path(volume_path)
        data = local_path.read_bytes()
        q = "?overwrite=true" if overwrite else "?overwrite=false"
        url = f"{self.host}/api/2.0/fs/files{volume_path}{q}"
        last_exc: Optional[BaseException] = None
        for attempt in range(self.max_retries + 1):
            try:
                req = urllib.request.Request(
                    url,
                    data=data,
                    headers=self._headers({"Content-Type": "application/octet-stream"}),
                    method="PUT",
                )
                with urllib.request.urlopen(req, timeout=300) as resp:
                    _ = resp.read()
                return
            except BaseException as exc:
                last_exc = exc
                if attempt >= self.max_retries or not _is_retryable_error(exc):
                    raise
                _retry_sleep(attempt)
        raise last_exc  # type: ignore[misc]

    def upload_json_atomic(self, payload: Dict[str, Any], volume_path: str) -> str:
        """Upload canonical JSON atomically and return its SHA-256 hex digest."""
        import tempfile

        self._assert_writable_path(volume_path)
        raw = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
        sha = hashlib.sha256(raw).hexdigest()
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
            tf.write(raw)
            tf.flush()
            os.fsync(tf.fileno())
            tmp_path = Path(tf.name)
        try:
            self.upload_file(tmp_path, volume_path, overwrite=True)
        finally:
            tmp_path.unlink(missing_ok=True)
        return sha

    def download_candidate_checkpoint(
        self,
        dest_dir: Path,
        *,
        volume_path: str = DEFAULT_CANDIDATE_VOLUME,
        expected_manifest_sha256: str = PINNED_CANDIDATE_MANIFEST_SHA256,
    ) -> Dict[str, Any]:
        """Download and cryptographically verify the four-source candidate checkpoint."""
        dest_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = dest_dir / "provenance_manifest.json"
        manifest_sha = self.download_file(
            f"{volume_path.rstrip('/')}/provenance_manifest.json",
            manifest_path,
            expected_sha256=expected_manifest_sha256,
        )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        # Verify expected metadata files and pinned hashes.
        meta_checks = [
            ("config.json", manifest["config_sha256"]),
            ("model.safetensors.index.json", manifest["index_sha256"]),
            ("tokenizer.json", manifest["tokenizer_file_sha256"]),
        ]
        downloaded: Dict[str, str] = {"provenance_manifest.json": manifest_sha}
        for name, expected_sha in meta_checks:
            downloaded[name] = self.download_file(
                f"{volume_path.rstrip('/')}/{name}",
                dest_dir / name,
                expected_sha256=expected_sha,
            )

        # Optional receipt metadata (best effort).
        for opt in ("migration_receipt.json", "stage_receipt.json"):
            self.download_file_if_exists(f"{volume_path.rstrip('/')}/{opt}", dest_dir / opt)

        # Download and verify every safetensors shard.
        total_bytes = 0
        for shard_name, expected_sha in sorted(manifest["shard_sha256"].items()):
            shard_dest = dest_dir / shard_name
            if shard_dest.is_file() and _file_sha256(shard_dest) == expected_sha:
                downloaded[shard_name] = expected_sha
            else:
                downloaded[shard_name] = self.download_file(
                    f"{volume_path.rstrip('/')}/{shard_name}",
                    shard_dest,
                    expected_sha256=expected_sha,
                )
            total_bytes += shard_dest.stat().st_size

        counts = manifest.get("expected_counts", {})
        if (
            int(counts.get("total", -1)) != EXPECTED_TOTAL_COEFFICIENTS
            or int(counts.get("trainable", -1)) != EXPECTED_TRAINABLE_COEFFICIENTS
            or int(counts.get("frozen", -1)) != EXPECTED_FROZEN_COEFFICIENTS
            or int(manifest.get("expected_physical_elements", -1)) != EXPECTED_PHYSICAL_ELEMENTS
            or int(manifest.get("tensor_count", -1)) != EXPECTED_TENSOR_COUNT
            or int(manifest.get("peer_count", -1)) != EXPECTED_PEER_COUNT
        ):
            raise ValueError("Candidate manifest coefficient/inventory mismatch")

        return {
            "auth_mode": self.auth_mode,
            "volume_path": volume_path,
            "manifest_sha256": manifest_sha,
            "shard_count": len(manifest["shard_sha256"]),
            "total_shard_bytes": total_bytes,
            "tensor_count": int(manifest["tensor_count"]),
            "peer_count": int(manifest["peer_count"]),
            "expected_counts": counts,
            "expected_physical_elements": int(manifest["expected_physical_elements"]),
            "files_verified": len(downloaded),
            "storage_only_no_compute": True,
        }
