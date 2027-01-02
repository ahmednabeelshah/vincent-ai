"""Content-addressed resumable result cache with atomic persistence."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional


def make_cache_key(
    method_id: str,
    stage: str,
    config: Dict[str, Any],
    seed: int = 0,
    source_digest: str = "main",
    hardware_profile: str = "cpu_generic",
) -> str:
    payload = {
        "method_id": method_id,
        "stage": stage,
        "config": config,
        "seed": int(seed),
        "source_digest": source_digest,
        "hardware_profile": hardware_profile,
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def atomic_write_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, sort_keys=True)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


class ResultCache:
    """SHA-256-keyed persistent JSON result cache for resumable campaigns."""

    def __init__(self, cache_dir: Path | str):
        self.cache_dir = Path(cache_dir)
        self.entries_dir = self.cache_dir / "entries"
        self.state_path = self.cache_dir / "campaign_state.json"

    def _entry_path(self, key: str) -> Path:
        return self.entries_dir / f"{key}.json"

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        p = self._entry_path(key)
        if not p.exists():
            return None
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if data.get("_cache_key") != key:
            return None
        return data

    def put(self, key: str, result: Dict[str, Any]) -> Path:
        record = dict(result)
        record["_cache_key"] = key
        p = self._entry_path(key)
        atomic_write_json(p, record)
        return p

    def load_state(self) -> Dict[str, Any]:
        if not self.state_path.exists():
            return {"schema_version": "1.0.0", "completed_stages": [], "stage_results": {}}
        try:
            return json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {"schema_version": "1.0.0", "completed_stages": [], "stage_results": {}}

    def save_state(self, state: Dict[str, Any]) -> None:
        atomic_write_json(self.state_path, state)

    def count_entries(self) -> int:
        if not self.entries_dir.exists():
            return 0
        return sum(1 for _ in self.entries_dir.glob("*.json"))
