"""Append-only, hash-chained model lineage ledger (SQLite) + the executed-evidence guard.

Every candidate gets a ``candidate`` record before it can be promoted:

    parent_sha256      manifest hash of the parent checkpoint (``training.checkpoint.write_manifest``), "" for a root
    manifest_sha256    manifest hash of the candidate checkpoint itself (what the registry pins and rollback re-verifies)
    data_sha256        digest of the training-data manifest
    config_sha256      digest of the training/serving config
    evidence_sha256    ``PromotionEvidence.digest()`` (or any digest of executed evaluation evidence)
    approval_id        ``ApprovalToken.token_id()`` ("" for test promotions)

``promote`` and ``rollback`` events are appended by ``ModelRegistry``. Each row stores
``hash = sha256(canonical(row without hash) )`` and ``prev = hash of the previous row``; ``verify_chain`` recomputes the
whole chain, so editing, deleting, reordering or inserting rows (even with SQLite triggers dropped, e.g. by editing the
file directly) is detected. Triggers additionally refuse UPDATE/DELETE through SQLite.

``assert_executed_scores`` is the guard for candidate comparison: only executed verifier results / benchmark scores
may drive promotion. Any evidence or eval record that carries model-generated judgments (LLM-judge / reward-model /
preference / rubric fields, or a ``score_source`` outside the executed allow-list) is refused.
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

GENESIS = "0" * 64
EVENTS = ("candidate", "promote", "rollback")
FIELDS = ("seq", "event", "model", "version", "parent_sha256", "manifest_sha256", "data_sha256", "config_sha256",
          "evidence_sha256", "approval_id", "actor", "ts", "prev")
EXECUTED_SOURCES = frozenset({"executed_verifier", "sandbox", "benchmark_exact", "unit_tests", "exact_match",
                              "regression_set"})
_JUDGE_KEY = re.compile(r"judge|judg(e)?ment|llm[_-]?(score|grade|eval|rating)|model[_-]?grad|gpt-?4|rubric|"
                        r"reward[_-]?model|preference|pairwise|win[_-]?rate|rated[_-]?by|critic", re.I)
_SOURCE_KEYS = ("score_source", "scorer", "graded_by", "grader", "metric_source")
_HEX64 = re.compile(r"[0-9a-f]{64}")


class LineageError(PermissionError):
    pass


def _canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_json(obj: Any) -> str:
    return hashlib.sha256(_canonical(obj).encode()).hexdigest()


def row_hash(row: Dict[str, Any]) -> str:
    return sha256_json({k: row[k] for k in FIELDS})


def model_judged_fields(obj: Any, path: str = "") -> List[str]:
    """Paths of fields that look like model-generated judgments (keys) or a non-executed ``score_source``."""
    out: List[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{path}.{k}" if path else str(k)
            if _JUDGE_KEY.search(str(k)):
                out.append(p)
            elif str(k) in _SOURCE_KEYS and (not isinstance(v, str) or v not in EXECUTED_SOURCES):
                out.append(f"{p}={v!r}")
            else:
                out += model_judged_fields(v, p)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            out += model_judged_fields(v, f"{path}[{i}]")
    return out


def assert_executed_scores(*records: Any) -> None:
    """Refuse promotion evidence whose scores (or any part) came from model-generated judgments."""
    bad = [p for r in records if r is not None for p in model_judged_fields(r)]
    if bad:
        raise LineageError(f"evidence contains model-generated judgments, refused for promotion: {bad[:5]}")


_SCHEMA = """
CREATE TABLE IF NOT EXISTS lineage(
  seq INTEGER PRIMARY KEY, event TEXT NOT NULL, model TEXT NOT NULL, version TEXT NOT NULL,
  parent_sha256 TEXT NOT NULL, manifest_sha256 TEXT NOT NULL, data_sha256 TEXT NOT NULL, config_sha256 TEXT NOT NULL,
  evidence_sha256 TEXT NOT NULL, approval_id TEXT NOT NULL, actor TEXT NOT NULL, ts REAL NOT NULL,
  prev TEXT NOT NULL, hash TEXT NOT NULL UNIQUE);
CREATE TRIGGER IF NOT EXISTS lineage_no_update BEFORE UPDATE ON lineage BEGIN SELECT RAISE(ABORT, 'append-only'); END;
CREATE TRIGGER IF NOT EXISTS lineage_no_delete BEFORE DELETE ON lineage BEGIN SELECT RAISE(ABORT, 'append-only'); END;
"""


class LineageLedger:
    """Hash-chained append-only lineage store. ``path=":memory:"`` keeps it in process (tests)."""

    def __init__(self, path: str | Path = ":memory:"):
        self.path = str(path)
        self._db = sqlite3.connect(self.path, isolation_level=None, check_same_thread=False)
        self._db.executescript(_SCHEMA)

    def close(self) -> None:
        self._db.close()

    # ------------------------------------------------------------------ writing
    def append(self, event: str, model: str, version: str, *, manifest_sha256: str, parent_sha256: str = "",
               data_sha256: str = "", config_sha256: str = "", evidence_sha256: str = "", approval_id: str = "",
               actor: str = "", ts: Optional[float] = None) -> Dict[str, Any]:
        if event not in EVENTS:
            raise LineageError(f"unknown lineage event {event!r}")
        if not _HEX64.fullmatch(manifest_sha256 or ""):
            raise LineageError("manifest_sha256 must be a sha256 hex digest")
        for name, val in (("parent_sha256", parent_sha256), ("data_sha256", data_sha256),
                          ("config_sha256", config_sha256), ("evidence_sha256", evidence_sha256)):
            if val and not _HEX64.fullmatch(val):
                raise LineageError(f"{name} must be a sha256 hex digest or empty")
        if event == "candidate" and not (data_sha256 and config_sha256 and evidence_sha256):
            raise LineageError("candidate lineage needs data, config and evaluation-evidence digests")
        self.verify_chain()
        cur = self._db.cursor()
        cur.execute("BEGIN IMMEDIATE")
        try:
            last = cur.execute("SELECT seq, hash FROM lineage ORDER BY seq DESC LIMIT 1").fetchone()
            row = {"seq": (last[0] + 1) if last else 1, "event": event, "model": model, "version": version,
                   "parent_sha256": parent_sha256, "manifest_sha256": manifest_sha256, "data_sha256": data_sha256,
                   "config_sha256": config_sha256, "evidence_sha256": evidence_sha256, "approval_id": approval_id,
                   "actor": actor, "ts": float(time.time() if ts is None else ts), "prev": last[1] if last else GENESIS}
            row["hash"] = row_hash(row)
            cur.execute(f"INSERT INTO lineage({','.join(FIELDS)},hash) VALUES ({','.join('?' * (len(FIELDS) + 1))})",
                        [row[k] for k in FIELDS] + [row["hash"]])
            cur.execute("COMMIT")
        except BaseException:
            cur.execute("ROLLBACK")
            raise
        return row

    # ------------------------------------------------------------------ reading
    def rows(self) -> List[Dict[str, Any]]:
        cols = list(FIELDS) + ["hash"]
        return [dict(zip(cols, r)) for r in self._db.execute(f"SELECT {','.join(cols)} FROM lineage ORDER BY seq")]

    def head(self) -> str:
        r = self._db.execute("SELECT hash FROM lineage ORDER BY seq DESC LIMIT 1").fetchone()
        return r[0] if r else GENESIS

    def verify_chain(self, expected_head: Optional[str] = None) -> int:
        """Recompute every hash and link; raises LineageError on tampering. Returns the number of rows.

        ``expected_head`` (kept by the operator elsewhere) also detects truncation of the newest rows."""
        prev, n = GENESIS, 0
        for i, row in enumerate(self.rows(), 1):
            if row["seq"] != i or row["prev"] != prev or row_hash(row) != row["hash"]:
                raise LineageError(f"lineage chain broken at seq {row['seq']} (tampered, deleted or reordered)")
            prev, n = row["hash"], i
        if expected_head is not None and prev != expected_head:
            raise LineageError("lineage head does not match the expected head (rows truncated or replaced)")
        return n

    def find(self, model: str, version: str, event: Optional[str] = None) -> List[Dict[str, Any]]:
        self.verify_chain()
        return [r for r in self.rows() if r["model"] == model and r["version"] == version
                and (event is None or r["event"] == event)]

    def candidate(self, model: str, version: str) -> Optional[Dict[str, Any]]:
        c = self.find(model, version, "candidate")
        return c[-1] if c else None

    def promoted_versions(self, model: str) -> List[str]:
        return [r["version"] for r in self.rows() if r["model"] == model and r["event"] == "promote"]

    def ancestry(self, model: str, version: str) -> List[Dict[str, Any]]:
        """Candidate records from ``version`` back to its root, following parent manifest hashes."""
        by_manifest = {r["manifest_sha256"]: r for r in self.rows() if r["event"] == "candidate" and r["model"] == model}
        out, cur, seen = [], self.candidate(model, version), set()
        while cur is not None and cur["manifest_sha256"] not in seen:
            out.append(cur)
            seen.add(cur["manifest_sha256"])
            cur = by_manifest.get(cur["parent_sha256"]) if cur["parent_sha256"] else None
        return out

    def sign_head(self, key) -> Dict[str, Any]:
        """Signed head checkpoint with the Ed25519 LINEAGE key (purpose ``lineage``; distinct from evidence/approval
        keys). Anyone holding only the public key can later prove the ledger was not truncated or rewritten."""
        from ..security.signing import SigningKey
        if not isinstance(key, SigningKey) or key.purpose != "lineage":
            raise LineageError("lineage checkpoints need the Ed25519 lineage signing key")
        n = self.verify_chain()
        body = {"schema": "vincent.lineage_head/v1", "seq": n, "head": self.head()}
        return {**body, "signature": key.sign(_canonical(body).encode())}

    def verify_signed_head(self, checkpoint: Dict[str, Any], public_key) -> int:
        """Verify a ``sign_head`` checkpoint against this ledger using only the lineage PUBLIC key; the ledger must
        still contain that head at that position (rows may have been appended since)."""
        from ..security.signing import verify
        body = {k: checkpoint.get(k) for k in ("schema", "seq", "head")}
        if body["schema"] != "vincent.lineage_head/v1" or not verify("lineage", public_key, _canonical(body).encode(),
                                                                     str(checkpoint.get("signature", ""))):
            raise LineageError("lineage checkpoint signature invalid (forged, modified or wrong key/purpose)")
        n = self.verify_chain()
        rows = self.rows()
        if not isinstance(body["seq"], int) or not 0 < body["seq"] <= n or rows[body["seq"] - 1]["hash"] != body["head"]:
            raise LineageError("lineage does not contain the signed head (truncated or rewritten)")
        return n

    def export(self, path: Path) -> str:
        """JSONL export; returns the head hash (store it out of band to detect truncation)."""
        Path(path).write_text("".join(_canonical(r) + "\n" for r in self.rows()), encoding="utf-8")
        return self.head()


def verify_exported(lines: Iterable[str], expected_head: Optional[str] = None) -> int:
    """Verify a JSONL export of the ledger offline (same checks as ``verify_chain``)."""
    prev, n = GENESIS, 0
    for i, line in enumerate((l for l in lines if l.strip()), 1):
        row = json.loads(line)
        if row.get("seq") != i or row.get("prev") != prev or row_hash(row) != row.get("hash"):
            raise LineageError(f"exported lineage broken at line {i}")
        prev, n = row["hash"], i
    if expected_head is not None and prev != expected_head:
        raise LineageError("exported lineage head mismatch")
    return n
