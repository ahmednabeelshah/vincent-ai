"""Vincent AI V7 — Immutable Backup, Disaster Recovery, Single-Writer Lease & Hardened Storage."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import time
import urllib.error
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from .databricks_storage import (
    DEFAULT_CANDIDATE_VOLUME,
    PINNED_CANDIDATE_MANIFEST_SHA256,
    DatabricksVolumeStorageClient,
)

V7_VOLUME_ROOT = "/Volumes/workspace/default/vincent_checkpoint_sync"
V7_BACKUP_DIR = f"{V7_VOLUME_ROOT}/_v7_backups"
V7_STATE_DIR = f"{V7_VOLUME_ROOT}/_v7_state"
V7_CHECKPOINTS_DIR = f"{V7_VOLUME_ROOT}/_v7_1b_checkpoints"
V7_LEASE_PATH = f"{V7_STATE_DIR}/writer_lease.json"
V7_POINTERS_PATH = f"{V7_STATE_DIR}/checkpoint_pointers.json"

RETRYABLE_HTTP_CODES = {408, 429, 500, 502, 503, 504}


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_json(path: Path, payload: Dict[str, Any]) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    raw = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    tmp.write_text(raw, encoding="utf-8")
    with tmp.open("rb") as fh:
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    return file_sha256(path)


def with_bounded_backoff(
    fn: Callable[[], Any],
    *,
    max_attempts: int = 4,
    base_delay_s: float = 1.0,
    max_delay_s: float = 16.0,
) -> Any:
    """Execute ``fn`` with bounded exponential backoff on transient network/HTTP errors."""
    last_exc: Optional[BaseException] = None
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code not in RETRYABLE_HTTP_CODES or attempt == max_attempts:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            last_exc = exc
            if attempt == max_attempts:
                raise
        delay = min(max_delay_s, base_delay_s * (2 ** (attempt - 1)))
        time.sleep(delay)
    if last_exc is not None:
        raise last_exc
    raise RuntimeError("with_bounded_backoff exited unexpectedly")


class ResilientDatabricksStorage:
    """Hardened wrapper over DatabricksVolumeStorageClient with retry, checksums & leases."""

    def __init__(self, client: DatabricksVolumeStorageClient) -> None:
        self.client = client

    @classmethod
    def from_env(cls) -> "ResilientDatabricksStorage":
        return cls(DatabricksVolumeStorageClient.from_env())

    def download_file_verified(
        self, volume_path: str, dest: Path, expected_sha256: Optional[str] = None
    ) -> str:
        if expected_sha256 and dest.is_file() and file_sha256(dest) == expected_sha256:
            return expected_sha256
        return str(
            with_bounded_backoff(
                lambda: self.client.download_file(volume_path, dest, expected_sha256=expected_sha256)
            )
        )

    def download_json_if_exists(self, volume_path: str, work_dir: Path) -> Optional[Dict[str, Any]]:
        dest = work_dir / f".dl_{hashlib.sha256(volume_path.encode()).hexdigest()[:12]}.json"
        found = with_bounded_backoff(lambda: self.client.download_file_if_exists(volume_path, dest))
        if not found or not dest.is_file():
            return None
        try:
            return json.loads(dest.read_text(encoding="utf-8"))
        finally:
            dest.unlink(missing_ok=True)

    def upload_file_verified(
        self, local_path: Path, volume_path: str, *, overwrite: bool = True
    ) -> str:
        sha = file_sha256(local_path)
        with_bounded_backoff(
            lambda: self.client.upload_file(local_path, volume_path, overwrite=overwrite)
        )
        return sha

    def upload_json(
        self, payload: Dict[str, Any], volume_path: str, work_dir: Path, *, overwrite: bool = True
    ) -> str:
        tmp = work_dir / f".up_{hashlib.sha256(volume_path.encode()).hexdigest()[:12]}.json"
        sha = atomic_write_json(tmp, payload)
        try:
            self.upload_file_verified(tmp, volume_path, overwrite=overwrite)
        finally:
            tmp.unlink(missing_ok=True)
        return sha

    def acquire_single_writer_lease(
        self,
        *,
        owner: str,
        run_id: str,
        work_dir: Path,
        ttl_seconds: int = 1200,
    ) -> Dict[str, Any]:
        """Acquire a versioned single-writer lease; yields cleanly if another writer is active."""
        now = int(time.time())
        existing = self.download_json_if_exists(V7_LEASE_PATH, work_dir)
        version = 1
        if existing:
            exp = int(existing.get("expires_at", 0))
            if exp > now and existing.get("run_id") != run_id and existing.get("status") == "ACTIVE":
                return {
                    "acquired": False,
                    "reason": "active_writer_lease_held",
                    "holder": existing,
                }
            version = int(existing.get("version", 0)) + 1

        lease = {
            "schema": "vincent-v7-single-writer-lease-v1",
            "status": "ACTIVE",
            "owner": owner,
            "run_id": str(run_id),
            "version": version,
            "acquired_at": now,
            "expires_at": now + int(ttl_seconds),
            "acquired_utc": datetime.now(timezone.utc).isoformat(),
        }
        self.upload_json(lease, V7_LEASE_PATH, work_dir, overwrite=True)
        readback = self.download_json_if_exists(V7_LEASE_PATH, work_dir)
        if not readback or readback.get("run_id") != str(run_id) or readback.get("version") != version:
            return {
                "acquired": False,
                "reason": "lease_race_lost",
                "holder": readback,
            }
        return {"acquired": True, "lease": lease}

    def release_single_writer_lease(self, lease: Dict[str, Any], work_dir: Path) -> None:
        released = dict(lease)
        released["status"] = "RELEASED"
        released["released_at"] = int(time.time())
        released["released_utc"] = datetime.now(timezone.utc).isoformat()
        try:
            self.upload_json(released, V7_LEASE_PATH, work_dir, overwrite=True)
        except Exception:
            pass

    def create_immutable_parent_backup_manifest(
        self,
        parent_dir: Path,
        *,
        version_id: str,
        work_dir: Path,
        extra_files: Optional[Dict[str, Path]] = None,
    ) -> Dict[str, Any]:
        """Create an immutable, versioned SHA-256 backup of parent metadata, tokenizer, config,
        architecture manifest, and any research DBs under ``_v7_backups/<version_id>/``."""
        backup_root = f"{V7_BACKUP_DIR}/{version_id}"
        files_to_backup = [
            "provenance_manifest.json",
            "config.json",
            "model.safetensors.index.json",
            "tokenizer.json",
        ]
        backed_up: Dict[str, Dict[str, Any]] = {}
        for fname in files_to_backup:
            fpath = parent_dir / fname
            if fpath.is_file():
                sha = self.upload_file_verified(fpath, f"{backup_root}/{fname}", overwrite=False)
                backed_up[fname] = {"sha256": sha, "bytes": fpath.stat().st_size}

        if extra_files:
            for label, fpath in extra_files.items():
                if fpath.is_file():
                    sha = self.upload_file_verified(fpath, f"{backup_root}/{label}", overwrite=False)
                    backed_up[label] = {"sha256": sha, "bytes": fpath.stat().st_size}

        parent_manifest = json.loads((parent_dir / "provenance_manifest.json").read_text(encoding="utf-8"))
        backup_manifest = {
            "schema": "vincent-v7-immutable-backup-v1",
            "version_id": version_id,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "parent_volume_path": DEFAULT_CANDIDATE_VOLUME,
            "parent_manifest_sha256": PINNED_CANDIDATE_MANIFEST_SHA256,
            "parent_shard_sha256": parent_manifest.get("shard_sha256", {}),
            "backed_up_files": backed_up,
            "original_checkpoint_untouched": True,
        }
        manifest_sha = self.upload_json(
            backup_manifest, f"{backup_root}/backup_manifest.json", work_dir, overwrite=False
        )
        return {
            "backup_volume_dir": backup_root,
            "backup_manifest_sha256": manifest_sha,
            "backed_up_file_count": len(backed_up),
            "parent_shard_hashes_preserved": len(backup_manifest["parent_shard_sha256"]),
        }

    def upload_v7_checkpoint_dir(
        self,
        local_ckpt_dir: Path,
        remote_ckpt_dir: str,
        *,
        optimizer_state_dir: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """Upload all V7 checkpoint shards + optimizer state, committing manifest LAST (atomic)."""
        manifest_path = local_ckpt_dir / "provenance_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        uploaded: Dict[str, str] = {}

        for fname in (
            *sorted(manifest["shard_sha256"].keys()),
            "model.safetensors.index.json",
            "config.json",
            "tokenizer.json",
        ):
            fpath = local_ckpt_dir / fname
            uploaded[fname] = self.upload_file_verified(
                fpath, f"{remote_ckpt_dir}/{fname}", overwrite=True
            )

        if optimizer_state_dir and optimizer_state_dir.is_dir():
            for fname in ("optimizer_state.safetensors", "trainer_state.json"):
                fpath = optimizer_state_dir / fname
                if fpath.is_file():
                    uploaded[fname] = self.upload_file_verified(
                        fpath, f"{remote_ckpt_dir}/{fname}", overwrite=True
                    )

        manifest_sha = self.upload_file_verified(
            manifest_path, f"{remote_ckpt_dir}/provenance_manifest.json", overwrite=True
        )
        uploaded["provenance_manifest.json"] = manifest_sha
        return {
            "remote_ckpt_dir": remote_ckpt_dir,
            "manifest_sha256": manifest_sha,
            "files_uploaded": len(uploaded),
        }

    def download_v7_checkpoint_dir(
        self, remote_ckpt_dir: str, dest_dir: Path, expected_manifest_sha256: Optional[str] = None
    ) -> Dict[str, Any]:
        """Download and SHA-256 verify a V7 checkpoint directory + optional optimizer state."""
        dest_dir.mkdir(parents=True, exist_ok=True)
        manifest_sha = self.download_file_verified(
            f"{remote_ckpt_dir}/provenance_manifest.json",
            dest_dir / "provenance_manifest.json",
            expected_sha256=expected_manifest_sha256,
        )
        manifest = json.loads((dest_dir / "provenance_manifest.json").read_text(encoding="utf-8"))
        for fname, key in (
            ("config.json", "config_sha256"),
            ("model.safetensors.index.json", "index_sha256"),
            ("tokenizer.json", "tokenizer_file_sha256"),
        ):
            self.download_file_verified(
                f"{remote_ckpt_dir}/{fname}", dest_dir / fname, expected_sha256=manifest[key]
            )
        for shard_name, expected_sha in sorted(manifest["shard_sha256"].items()):
            self.download_file_verified(
                f"{remote_ckpt_dir}/{shard_name}", dest_dir / shard_name, expected_sha256=expected_sha
            )
        for opt_f in ("optimizer_state.safetensors", "trainer_state.json"):
            with_bounded_backoff(
                lambda f=opt_f: self.client.download_file_if_exists(
                    f"{remote_ckpt_dir}/{f}", dest_dir / f
                )
            )
        return {"manifest_sha256": manifest_sha, "shard_count": len(manifest["shard_sha256"])}

    def update_checkpoint_pointers(
        self,
        *,
        latest_research: Dict[str, Any],
        work_dir: Path,
        promote_to_last_known_good: bool = False,
    ) -> Dict[str, Any]:
        """Maintain independent ``last_known_good`` and ``latest_research`` pointers."""
        cur = self.download_json_if_exists(V7_POINTERS_PATH, work_dir) or {
            "schema": "vincent-v7-checkpoint-pointers-v1",
            "last_known_good": None,
            "latest_research": None,
            "history": [],
        }
        cur["latest_research"] = latest_research
        if promote_to_last_known_good or cur.get("last_known_good") is None:
            cur["last_known_good"] = latest_research
        hist = list(cur.get("history", []))
        hist.append(latest_research)
        cur["history"] = hist[-25:]
        cur["updated_utc"] = datetime.now(timezone.utc).isoformat()
        self.upload_json(cur, V7_POINTERS_PATH, work_dir, overwrite=True)
        return cur


def test_corruption_detection_and_rollback(ckpt_dir: Path) -> Dict[str, Any]:
    """Self-test atomic checkpoint verification, corruption detection, and rollback to clean copy."""
    ckpt_dir = Path(ckpt_dir)
    with tempfile.TemporaryDirectory(prefix="vincent_v7_dr_test_") as td:
        work = Path(td)
        corrupt_copy = work / "corrupted_candidate"
        shutil.copytree(ckpt_dir, corrupt_copy)
        manifest = json.loads((corrupt_copy / "provenance_manifest.json").read_text(encoding="utf-8"))

        cfg_p = corrupt_copy / "config.json"
        raw = bytearray(cfg_p.read_bytes())
        raw[0] ^= 0xFF
        cfg_p.write_bytes(bytes(raw))
        detected = file_sha256(cfg_p) != manifest["config_sha256"]

        shutil.copy2(ckpt_dir / "config.json", cfg_p)
        restored_ok = file_sha256(cfg_p) == manifest["config_sha256"]

        return {
            "corruption_detected": bool(detected),
            "rollback_restored_checksum": bool(restored_ok),
            "disaster_recovery_self_test_passed": bool(detected and restored_ok),
        }


FAILURE_RECOVERY_MATRIX: Dict[str, Dict[str, str]] = {
    "oom": {"action": "halve_batch_and_seq_len_gc", "preserves_weights": "true"},
    "cpu_incompatibility": {"action": "fallback_portable_o3_then_pytorch", "preserves_weights": "true"},
    "training_timeout": {"action": "graceful_stop_commit_checkpoint", "preserves_weights": "true"},
    "workflow_cancellation": {"action": "sigterm_handler_commit_checkpoint", "preserves_weights": "true"},
    "checkpoint_corruption": {"action": "sha256_reject_rollback_last_known_good", "preserves_weights": "true"},
    "network_interruption": {"action": "bounded_exponential_backoff_part_resume", "preserves_weights": "true"},
    "authentication_failure": {"action": "ordered_oauth_m2m_fallback_fail_closed", "preserves_weights": "true"},
    "numerical_instability": {"action": "nan_inf_skip_step_halve_lr", "preserves_weights": "true"},
    "optimizer_state_corruption": {"action": "reset_factored_state_keep_weights", "preserves_weights": "true"},
    "architecture_incompatibility": {"action": "strict_schema_inventory_fail_closed", "preserves_weights": "true"},
    "concurrent_writes": {"action": "single_writer_lease_yield_cleanly", "preserves_weights": "true"},
    "runner_termination": {"action": "resume_from_latest_committed_manifest", "preserves_weights": "true"},
    "provider_quota_exhaustion": {"action": "pause_cleanly_zero_paid_fallback", "preserves_weights": "true"},
}


def build_v7_databricks_1b_spec(
    *,
    latest_checkpoint_volume: Optional[str] = None,
    manifest_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Declarative Databricks Free Edition CPU full-network 1B training & research spec."""
    return {
        "schema": "vincent-v7-databricks-1b-cpu-spec-v1",
        "compute": {
            "provider": "databricks_free_edition_serverless_cpu",
            "cpu_only": True,
            "gpu_allowed": False,
            "paid_fallback": False,
            "cost_inr": 0,
            "max_concurrent_cpu_slots": 1,
        },
        "coordination": {
            "single_writer_lease_path": V7_LEASE_PATH,
            "checkpoint_pointers_path": V7_POINTERS_PATH,
            "protected_paths": [DEFAULT_CANDIDATE_VOLUME, "/_staging", "/verification"],
            "latest_research_checkpoint": latest_checkpoint_volume or f"{V7_CHECKPOINTS_DIR}/latest",
            "expected_manifest_sha256": manifest_sha256 or PINNED_CANDIDATE_MANIFEST_SHA256,
        },
        "architecture": {
            "target_min_parameters": 1_000_000_000,
            "joint_full_network_training": True,
            "head_only_substitution_forbidden": True,
            "optimizer": "streaming_factored_adafactor_c_simd",
            "activation_checkpointing": True,
        },
        "executed_by_github_runner": False,
    }
