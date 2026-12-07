"""Per-key usage accounting, quotas and telemetry for serving-side agent runs.

Keys are identified by a SHA-256 prefix of the supplied API key (never stored raw), matching api_guard. A ledger keeps
token/byte/run counters per key in memory (bounded LRU) and enforces quotas; telemetry rows are appended to a JSONL log
and, optionally, the experiment results database (`vincent.improve.resultsdb`).

Env: VINCENT_AGENT_TOKEN_QUOTA (tokens per key, default 200000), VINCENT_AGENT_RUN_QUOTA (runs per key, default 50),
VINCENT_AGENT_BYTE_QUOTA (prompt+completion bytes per key, default 8 MiB), VINCENT_AGENT_TELEMETRY (JSONL path),
VINCENT_AGENT_RESULTSDB (sqlite path for ResultsDB rows).
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional


class QuotaExceeded(RuntimeError):
    pass


def key_id(raw_key: Optional[str]) -> str:
    return hashlib.sha256(raw_key.encode()).hexdigest()[:16] if raw_key else "anonymous"


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    prompt_bytes: int = 0
    completion_bytes: int = 0
    calls: int = 0
    runs: int = 0

    @property
    def tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def bytes(self) -> int:
        return self.prompt_bytes + self.completion_bytes

    def as_dict(self) -> Dict[str, int]:
        return {**asdict(self), "total_tokens": self.tokens, "total_bytes": self.bytes}


def _env_int(name: str, default: int) -> int:
    try:
        return max(0, int(os.environ.get(name, default)))
    except ValueError:
        return default


class UsageLedger:
    def __init__(self, token_quota: Optional[int] = None, run_quota: Optional[int] = None,
                 byte_quota: Optional[int] = None, max_keys: int = 50_000):
        self.token_quota = _env_int("VINCENT_AGENT_TOKEN_QUOTA", 200_000) if token_quota is None else token_quota
        self.run_quota = _env_int("VINCENT_AGENT_RUN_QUOTA", 50) if run_quota is None else run_quota
        self.byte_quota = _env_int("VINCENT_AGENT_BYTE_QUOTA", 8 << 20) if byte_quota is None else byte_quota
        self.max_keys = max_keys
        self._lock = threading.Lock()
        self._usage: "OrderedDict[str, Usage]" = OrderedDict()

    def _get(self, kid: str) -> Usage:
        u = self._usage.get(kid)
        if u is None:
            u = self._usage[kid] = Usage()
            while len(self._usage) > self.max_keys:
                self._usage.popitem(last=False)
        self._usage.move_to_end(kid)
        return u

    def snapshot(self, kid: str) -> Dict[str, int]:
        with self._lock:
            return self._get(kid).as_dict()

    def _exhausted(self, u: Usage) -> Optional[str]:
        if u.tokens >= self.token_quota:
            return "token quota exhausted"
        if u.bytes >= self.byte_quota:
            return "byte quota exhausted"
        return None

    def start_run(self, kid: str) -> None:
        with self._lock:
            u = self._get(kid)
            reason = self._exhausted(u) or ("run quota exhausted" if u.runs >= self.run_quota else None)
            if reason:
                raise QuotaExceeded(reason)
            u.runs += 1

    def check(self, kid: str) -> None:
        with self._lock:
            reason = self._exhausted(self._get(kid))
        if reason:
            raise QuotaExceeded(reason)

    def charge(self, kid: str, *, prompt_tokens: int = 0, completion_tokens: int = 0,
               prompt_bytes: int = 0, completion_bytes: int = 0) -> None:
        with self._lock:
            u = self._get(kid)
            u.prompt_tokens += prompt_tokens
            u.completion_tokens += completion_tokens
            u.prompt_bytes += prompt_bytes
            u.completion_bytes += completion_bytes
            u.calls += 1


class Telemetry:
    """Appends one JSON row per event; failures to write never break serving."""

    def __init__(self, path: Optional[str] = None, resultsdb: Optional[str] = None):
        self.path = path if path is not None else os.environ.get("VINCENT_AGENT_TELEMETRY")
        self.resultsdb = resultsdb if resultsdb is not None else os.environ.get("VINCENT_AGENT_RESULTSDB")
        self._lock = threading.Lock()

    def record(self, event: str, **fields: Any) -> Dict[str, Any]:
        row = {"event": event, "ts": round(time.time(), 3), **fields}
        with self._lock:
            if self.path:
                try:
                    with open(self.path, "a", encoding="utf-8") as fh:
                        fh.write(json.dumps(row, sort_keys=True, default=str) + "\n")
                except OSError:
                    pass
            if self.resultsdb:
                try:
                    from ..improve.resultsdb import ResultsDB
                    metrics = {k: v for k, v in row.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
                    metrics.update({f"usage.{k}": v for k, v in (fields.get("usage") or {}).items()})
                    with ResultsDB(self.resultsdb) as db:
                        db.insert("agent_serving", metrics, name=event, status=str(fields.get("status", "ok")),
                                  raw=row, source="vincent.serve.agent", commit="serving")
                except Exception:
                    pass
        return row
