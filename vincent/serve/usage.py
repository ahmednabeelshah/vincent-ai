"""Per-key usage accounting, quotas and telemetry for serving-side agent runs.

Keys are identified by a SHA-256 prefix of the supplied API key (never stored raw), matching api_guard. A ledger keeps
token/byte/run counters per key in memory (bounded LRU) and enforces quotas; telemetry rows are appended to a JSONL log
and, optionally, the experiment results database (`vincent.improve.resultsdb`).

Env: VINCENT_AGENT_TOKEN_QUOTA (tokens per key, default 200000), VINCENT_AGENT_RUN_QUOTA (runs per key, default 50),
VINCENT_AGENT_BYTE_QUOTA (prompt+completion bytes per key, default 8 MiB), VINCENT_AGENT_TELEMETRY (JSONL path),
VINCENT_AGENT_RESULTSDB (sqlite path for ResultsDB rows), VINCENT_AGENT_USAGE_DB (sqlite path: persistent ledger shared
by every worker process and surviving restarts; unset -> per-process in-memory ledger).

Persistent ledger semantics: `start_run` is an atomic check-and-charge (one `BEGIN IMMEDIATE` transaction), so the run
quota cannot be overspent by concurrent workers. Token/byte quotas are checked before each provider call and charged
after it (the size of a reply is unknown in advance), so concurrent in-flight calls of one key may overshoot the
token/byte quota by at most one call's usage each; no new call starts once the quota is reached.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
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

    def reserve(self, kid: str, tokens: int, nbytes: int) -> None:
        """Atomically refuse a call whose worst case would exceed a quota, else pre-charge it.

        Closes the check-then-charge race: concurrent in-flight calls each hold their
        worst-case allocation, so their sum can never pass the quota.
        """
        with self._lock:
            u = self._get(kid)
            reason = self._over(u, tokens, nbytes)
            if reason:
                raise QuotaExceeded(reason)
            u.prompt_tokens += tokens
            u.prompt_bytes += nbytes

    def settle(self, kid: str, tokens: int, nbytes: int, **actual: int) -> None:
        """Replace a reservation with the actual usage of the finished call."""
        with self._lock:
            u = self._get(kid)
            u.prompt_tokens -= tokens
            u.prompt_bytes -= nbytes
        self.charge(kid, **actual)

    def _over(self, u: Usage, tokens: int, nbytes: int) -> Optional[str]:
        if u.tokens + tokens > self.token_quota:
            return "token quota exhausted"
        if u.bytes + nbytes > self.byte_quota:
            return "byte quota exhausted"
        return None

    def charge(self, kid: str, *, prompt_tokens: int = 0, completion_tokens: int = 0,
               prompt_bytes: int = 0, completion_bytes: int = 0) -> None:
        with self._lock:
            u = self._get(kid)
            u.prompt_tokens += prompt_tokens
            u.completion_tokens += completion_tokens
            u.prompt_bytes += prompt_bytes
            u.completion_bytes += completion_bytes
            u.calls += 1


class SqliteUsageLedger(UsageLedger):
    """UsageLedger persisted in SQLite (WAL). Safe across threads and processes; survives restarts.

    Also stores agent run records (`save_run`/`load_run`) so run status outlives the process that executed it."""

    _COLS = ("prompt_tokens", "completion_tokens", "prompt_bytes", "completion_bytes", "calls", "runs")

    def __init__(self, path: str, token_quota: Optional[int] = None, run_quota: Optional[int] = None,
                 byte_quota: Optional[int] = None, busy_timeout_s: float = 30.0):
        super().__init__(token_quota, run_quota, byte_quota)
        self.path = str(path)
        self.busy_timeout_s = busy_timeout_s
        self._local = threading.local()
        with self._tx() as db:
            db.execute("CREATE TABLE IF NOT EXISTS usage (key TEXT PRIMARY KEY, prompt_tokens INTEGER NOT NULL DEFAULT 0,"
                       " completion_tokens INTEGER NOT NULL DEFAULT 0, prompt_bytes INTEGER NOT NULL DEFAULT 0,"
                       " completion_bytes INTEGER NOT NULL DEFAULT 0, calls INTEGER NOT NULL DEFAULT 0,"
                       " runs INTEGER NOT NULL DEFAULT 0)")
            db.execute("CREATE TABLE IF NOT EXISTS runs (id TEXT PRIMARY KEY, key TEXT NOT NULL, record TEXT NOT NULL,"
                       " updated REAL NOT NULL)")

    def _conn(self) -> sqlite3.Connection:
        db = getattr(self._local, "db", None)
        if db is None:
            db = sqlite3.connect(self.path, timeout=self.busy_timeout_s, isolation_level=None)
            db.execute(f"PRAGMA busy_timeout={int(self.busy_timeout_s * 1000)}")
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA synchronous=FULL")
            self._local.db = db
        return db

    class _Tx:
        def __init__(self, db):
            self.db = db

        def __enter__(self):
            self.db.execute("BEGIN IMMEDIATE")      # takes the write lock up front: check-and-charge is atomic
            return self.db

        def __exit__(self, exc_type, *_):
            self.db.execute("COMMIT" if exc_type is None else "ROLLBACK")
            return False

    def _tx(self):
        return self._Tx(self._conn())

    def _row(self, db, kid: str) -> Usage:
        row = db.execute("SELECT prompt_tokens, completion_tokens, prompt_bytes, completion_bytes, calls, runs"
                         " FROM usage WHERE key=?", (kid,)).fetchone()
        return Usage(*row) if row else Usage()

    def snapshot(self, kid: str) -> Dict[str, int]:
        with self._tx() as db:
            return self._row(db, kid).as_dict()

    def start_run(self, kid: str) -> None:
        with self._tx() as db:
            u = self._row(db, kid)
            reason = self._exhausted(u) or ("run quota exhausted" if u.runs >= self.run_quota else None)
            if reason:
                raise QuotaExceeded(reason)
            db.execute("INSERT INTO usage (key, runs) VALUES (?, 1) ON CONFLICT(key) DO UPDATE SET runs = runs + 1", (kid,))

    def check(self, kid: str) -> None:
        with self._tx() as db:
            reason = self._exhausted(self._row(db, kid))
        if reason:
            raise QuotaExceeded(reason)

    def charge(self, kid: str, *, prompt_tokens: int = 0, completion_tokens: int = 0,
               prompt_bytes: int = 0, completion_bytes: int = 0) -> None:
        vals = [max(0, int(v)) for v in (prompt_tokens, completion_tokens, prompt_bytes, completion_bytes)]
        with self._tx() as db:
            db.execute("INSERT INTO usage (key, prompt_tokens, completion_tokens, prompt_bytes, completion_bytes, calls)"
                       " VALUES (?, ?, ?, ?, ?, 1) ON CONFLICT(key) DO UPDATE SET"
                       " prompt_tokens = prompt_tokens + excluded.prompt_tokens,"
                       " completion_tokens = completion_tokens + excluded.completion_tokens,"
                       " prompt_bytes = prompt_bytes + excluded.prompt_bytes,"
                       " completion_bytes = completion_bytes + excluded.completion_bytes, calls = calls + 1",
                       (kid, *vals))

    def reserve(self, kid: str, tokens: int, nbytes: int) -> None:
        tokens, nbytes = max(0, int(tokens)), max(0, int(nbytes))
        with self._tx() as db:
            reason = self._over(self._row(db, kid), tokens, nbytes)
            if reason:
                raise QuotaExceeded(reason)
            db.execute("INSERT INTO usage (key, prompt_tokens, prompt_bytes) VALUES (?, ?, ?)"
                       " ON CONFLICT(key) DO UPDATE SET prompt_tokens = prompt_tokens + excluded.prompt_tokens,"
                       " prompt_bytes = prompt_bytes + excluded.prompt_bytes", (kid, tokens, nbytes))

    def settle(self, kid: str, tokens: int, nbytes: int, **actual: int) -> None:
        tokens, nbytes = max(0, int(tokens)), max(0, int(nbytes))
        vals = [max(0, int(actual.get(k, 0))) for k in
                ("prompt_tokens", "completion_tokens", "prompt_bytes", "completion_bytes")]
        with self._tx() as db:
            db.execute("UPDATE usage SET prompt_tokens = prompt_tokens - ? + ?, completion_tokens = completion_tokens + ?,"
                       " prompt_bytes = prompt_bytes - ? + ?, completion_bytes = completion_bytes + ?, calls = calls + 1"
                       " WHERE key = ?", (tokens, vals[0], vals[1], nbytes, vals[2], vals[3], kid))

    def save_run(self, run: Dict[str, Any]) -> None:
        with self._tx() as db:
            db.execute("INSERT OR REPLACE INTO runs (id, key, record, updated) VALUES (?, ?, ?, ?)",
                       (run["id"], run["_key"], json.dumps(run, default=str), time.time()))

    def load_run(self, run_id: str) -> Optional[Dict[str, Any]]:
        with self._tx() as db:
            row = db.execute("SELECT record FROM runs WHERE id=?", (run_id,)).fetchone()
        return json.loads(row[0]) if row else None


def ledger_from_env() -> UsageLedger:
    path = os.environ.get("VINCENT_AGENT_USAGE_DB", "").strip()
    return SqliteUsageLedger(path) if path else UsageLedger()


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
