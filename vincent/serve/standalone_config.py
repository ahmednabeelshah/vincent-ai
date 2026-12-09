"""Standalone AI architecture hardening: own-weights vs orchestration honesty boundary, model+adapter
versioning & compatibility verification, reproducible deployment configs, persistent SQLite context store,
and a provider-independent inference interface.

Core invariant: external model orchestration (`upstream`) and retrieval/session memory are NEVER represented as
independently trained own-weights intelligence (`own_weights`).
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from ..sqlite_wal import connect_wal
from . import governor as G
from .registry import LOCAL_BACKENDS, ModelRegistry, RegistryError
from .weights import WeightsPolicyError, check_weights_dir

OWN_WEIGHTS_SOURCE = "own_weights"
UPSTREAM_SOURCE = "upstream_orchestration"
TEST_MOCK_SOURCE = "test_mock"


class StandaloneConfigError(RuntimeError):
    """Raised when a standalone deployment config fails integrity, adapter compatibility, or honesty checks."""


def classify_intelligence_source(meta: Dict[str, Any]) -> str:
    """Explicitly label the intelligence provenance of a registry version."""
    backend = str(meta.get("backend", "")).strip().lower()
    if backend in LOCAL_BACKENDS:
        return OWN_WEIGHTS_SOURCE
    if backend == "upstream":
        return UPSTREAM_SOURCE
    if backend == "mock":
        return TEST_MOCK_SOURCE
    return f"custom:{backend or 'unknown'}"


def verify_adapter_compatibility(base_dir: Path, adapter_dir: Path, *,
                                 base_manifest_sha256: str, adapter_manifest_sha256: str) -> Dict[str, Any]:
    """Verify both base weights and LoRA adapter directories are safetensors-only, manifest-pinned, and compatible."""
    base_root = check_weights_dir(base_dir, base_manifest_sha256)
    adapter_root = check_weights_dir(adapter_dir, adapter_manifest_sha256)
    acfg_path = adapter_root / "adapter_config.json"
    if not acfg_path.is_file():
        raise StandaloneConfigError(f"{adapter_root}: missing adapter_config.json")
    try:
        acfg = json.loads(acfg_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise StandaloneConfigError(f"{adapter_root}: corrupt adapter_config.json: {type(exc).__name__}") from None
    rank = acfg.get("r")
    alpha = acfg.get("lora_alpha")
    targets = acfg.get("target_modules")
    if isinstance(rank, bool) or not isinstance(rank, int) or not 1 <= rank <= 512:
        raise StandaloneConfigError(f"invalid LoRA rank in adapter_config.json: {rank!r}")
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or alpha <= 0:
        raise StandaloneConfigError(f"invalid lora_alpha in adapter_config.json: {alpha!r}")
    if not isinstance(targets, list) or not targets or not all(isinstance(t, str) and t for t in targets):
        raise StandaloneConfigError("adapter_config.json must specify non-empty string target_modules")
    bcfg_path = base_root / "config.json"
    base_arch = None
    if bcfg_path.is_file():
        bcfg = json.loads(bcfg_path.read_text(encoding="utf-8"))
        base_arch = bcfg.get("model_type") or (bcfg.get("architectures") or [None])[0]
    declared_base = acfg.get("base_model_name_or_path")
    if declared_base and Path(declared_base).name and Path(declared_base).name != base_root.name:
        # Allow matching HuggingFace repo slug or directory name, reject explicit mismatched sibling dirs.
        if "/" not in str(declared_base) and Path(declared_base).name != base_root.name:
            raise StandaloneConfigError(f"adapter base {declared_base!r} does not match base dir {base_root.name!r}")
    return {
        "compatible": True,
        "base_dir": str(base_root),
        "adapter_dir": str(adapter_root),
        "base_manifest_sha256": base_manifest_sha256,
        "adapter_manifest_sha256": adapter_manifest_sha256,
        "base_arch": base_arch,
        "lora_r": rank,
        "lora_alpha": alpha,
        "target_modules": sorted(targets),
    }


def audit_standalone_deployment(spec: Dict[str, Any], *, require_own_weights: bool = True,
                                verify_paths: bool = True) -> Dict[str, Any]:
    """Audit a models.yaml spec for standalone readiness, honest provenance, and local weight integrity."""
    if not isinstance(spec, dict) or not isinstance(spec.get("models"), dict) or not spec["models"]:
        raise StandaloneConfigError("deployment spec requires a non-empty 'models' mapping")
    versions_report: Dict[str, Dict[str, Any]] = {}
    problems: List[str] = []
    for name, m in sorted(spec["models"].items()):
        vers = (m or {}).get("versions") or {}
        if not vers:
            problems.append(f"{name}: no versions defined")
            continue
        for ver, meta in sorted(vers.items()):
            vid = f"{name}@{ver}"
            source = classify_intelligence_source(meta)
            entry: Dict[str, Any] = {
                "backend": meta.get("backend"),
                "intelligence_source": source,
                "own_weights": source == OWN_WEIGHTS_SOURCE,
                "manifest_pinned": bool(meta.get("manifest_sha256")),
            }
            if meta.get("claim_own_weights") and source != OWN_WEIGHTS_SOURCE:
                problems.append(f"{vid}: claims own_weights but backend is {meta.get('backend')!r} ({source})")
            if require_own_weights and source != OWN_WEIGHTS_SOURCE:
                problems.append(f"{vid}: not own_weights (source={source})")
            if source == OWN_WEIGHTS_SOURCE:
                if not meta.get("manifest_sha256"):
                    problems.append(f"{vid}: missing manifest_sha256 pin")
                elif verify_paths:
                    try:
                        check_weights_dir(meta["path"], meta["manifest_sha256"])
                        if meta.get("adapter_path"):
                            if not meta.get("adapter_manifest_sha256"):
                                raise StandaloneConfigError(f"{vid}: adapter_path requires adapter_manifest_sha256")
                            entry["adapter"] = verify_adapter_compatibility(
                                Path(meta["path"]), Path(meta["adapter_path"]),
                                base_manifest_sha256=meta["manifest_sha256"],
                                adapter_manifest_sha256=meta["adapter_manifest_sha256"],
                            )
                    except (WeightsPolicyError, StandaloneConfigError, KeyError) as exc:
                        problems.append(f"{vid}: {exc}")
            versions_report[vid] = entry
    digest = hashlib.sha256(json.dumps(spec, sort_keys=True, default=str).encode("utf-8")).hexdigest()
    return {
        "ok": not problems,
        "require_own_weights": require_own_weights,
        "spec_sha256": digest,
        "versions": versions_report,
        "problems": problems,
    }


def export_reproducible_deployment(spec: Dict[str, Any], *, limits: Optional[G.Limits] = None,
                                   require_own_weights: bool = True, verify_paths: bool = True) -> Dict[str, Any]:
    """Produce a hash-pinned, reproducible deployment bundle after auditing the spec."""
    audit = audit_standalone_deployment(spec, require_own_weights=require_own_weights, verify_paths=verify_paths)
    if not audit["ok"]:
        raise StandaloneConfigError("deployment audit failed: " + "; ".join(audit["problems"][:4]))
    lim = limits or G.Limits()
    bundle = {
        "schema": "vincent.standalone_deployment/v1",
        "models_spec": spec,
        "limits": asdict(lim),
        "audit": audit,
    }
    bundle["bundle_sha256"] = hashlib.sha256(
        json.dumps(bundle, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    ).hexdigest()
    return bundle


# ------------------------------------------------------------------ Persistent context store (WAL SQLite, key-isolated)
class PersistentContextStore:
    """Persistent, key-isolated, bounded conversation context store backed by WAL SQLite.

    Explicitly tagged as `source="session_context"` (retrieval/session storage, never trained model weights)."""

    def __init__(self, db_path: Path, *, max_messages_per_session: int = 128, max_bytes_per_session: int = 256 * 1024):
        self.db_path = Path(db_path)
        self.max_messages = max(2, int(max_messages_per_session))
        self.max_bytes = max(1024, int(max_bytes_per_session))
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        db = connect_wal(str(self.db_path))
        try:
            db.execute(
                "CREATE TABLE IF NOT EXISTS session_messages ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, key_id TEXT NOT NULL, session_id TEXT NOT NULL, "
                "role TEXT NOT NULL, content TEXT NOT NULL, sha256 TEXT NOT NULL, ts REAL NOT NULL)"
            )
            db.execute("CREATE INDEX IF NOT EXISTS idx_sess ON session_messages(key_id, session_id, id)")
        finally:
            db.close()

    def append(self, key_id: str, session_id: str, role: str, content: str) -> Dict[str, Any]:
        if role not in ("system", "user", "assistant", "tool"):
            raise ValueError(f"invalid role: {role!r}")
        raw = str(content)
        if len(raw.encode("utf-8")) > self.max_bytes:
            raise ValueError("single message exceeds session byte limit")
        digest = hashlib.sha256(f"{role}\x1f{raw}".encode("utf-8")).hexdigest()
        db = connect_wal(str(self.db_path))
        try:
            db.execute("BEGIN IMMEDIATE")
            db.execute(
                "INSERT INTO session_messages (key_id, session_id, role, content, sha256, ts) VALUES (?, ?, ?, ?, ?, ?)",
                (key_id, session_id, role, raw, digest, time.time()),
            )
            rows = db.execute(
                "SELECT id, content FROM session_messages WHERE key_id=? AND session_id=? ORDER BY id DESC",
                (key_id, session_id),
            ).fetchall()
            kept_ids: List[int] = []
            used_bytes = 0
            for row_id, txt in rows:
                sz = len(txt.encode("utf-8"))
                if len(kept_ids) >= self.max_messages or (kept_ids and used_bytes + sz > self.max_bytes):
                    break
                kept_ids.append(row_id)
                used_bytes += sz
            if kept_ids:
                min_kept = min(kept_ids)
                db.execute(
                    "DELETE FROM session_messages WHERE key_id=? AND session_id=? AND id < ?",
                    (key_id, session_id, min_kept),
                )
            db.execute("COMMIT")
            return {"key_id": key_id, "session_id": session_id, "sha256": digest,
                    "retained_messages": len(kept_ids), "source": "session_context"}
        except BaseException:
            db.execute("ROLLBACK")
            raise
        finally:
            db.close()

    def load(self, key_id: str, session_id: str) -> List[Dict[str, str]]:
        db = connect_wal(str(self.db_path))
        try:
            rows = db.execute(
                "SELECT role, content, sha256 FROM session_messages WHERE key_id=? AND session_id=? ORDER BY id ASC",
                (key_id, session_id),
            ).fetchall()
        finally:
            db.close()
        out: List[Dict[str, str]] = []
        for role, content, stored_sha in rows:
            expected = hashlib.sha256(f"{role}\x1f{content}".encode("utf-8")).hexdigest()
            if stored_sha != expected:
                raise StandaloneConfigError("corrupted persistent context row (sha256 mismatch)")
            out.append({"role": role, "content": content})
        return out


# ------------------------------------------------------------------ Provider-independent inference interface
class StandaloneInferenceClient:
    """Provider-independent inference interface over `ModelRegistry` + `governor.Call` (zero external SDKs)."""

    def __init__(self, registry: ModelRegistry, *, timeout_s: float = 60.0, require_own_weights: bool = False):
        self.registry = registry
        self.timeout_s = float(timeout_s)
        self.require_own_weights = require_own_weights

    def complete(self, model_id: str, messages: Sequence[Dict[str, str]], *,
                 max_tokens: int = 256, temperature: float = 0.0,
                 stop: Optional[List[str]] = None) -> Dict[str, Any]:
        lease = self.registry.acquire(model_id)
        try:
            source = classify_intelligence_source(lease.meta)
            if self.require_own_weights and source != OWN_WEIGHTS_SOURCE:
                raise StandaloneConfigError(
                    f"model {lease.rid} is {source}, refusing because require_own_weights=True"
                )
            call = G.Call(self.timeout_s)
            res = G.generate(call, lease.backend, list(messages), max_tokens, temperature, stop)
            return {
                "model": lease.rid,
                "intelligence_source": source,
                "text": res["text"],
                "finish_reason": res["finish_reason"],
                "usage": {
                    "prompt_tokens": res["prompt_tokens"],
                    "completion_tokens": res["completion_tokens"],
                    "total_tokens": res["prompt_tokens"] + res["completion_tokens"],
                },
            }
        finally:
            lease.release()
