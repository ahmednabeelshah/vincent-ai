"""Append only, hash chained research ledger. One JSON object per line. Stand-in evidence and native evidence are kept apart by the scope field and never mixed
when a claim is made. The ledger records what was measured; it never decides to run anything."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

SCOPES = ("standin", "native")
VERDICTS = ("SUPPORTED", "NOT_SUPPORTED", "INCONCLUSIVE", "PENDING", "FAILED_GATE")
REQUIRED = ("id", "scope", "mechanism", "bottleneck", "verdict", "source")
GENESIS = "0" * 64


def _canon(obj: Dict[str, Any]) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def record_hash(rec: Dict[str, Any]) -> str:
    body = {k: v for k, v in rec.items() if k != "hash"}
    return hashlib.sha256(_canon(body).encode()).hexdigest()


def validate(rec: Dict[str, Any]) -> None:
    for k in REQUIRED:
        if k not in rec or not isinstance(rec[k], str) or not rec[k]:
            raise ValueError("missing field " + k)
    if rec["scope"] not in SCOPES:
        raise ValueError("scope")
    if rec["verdict"] not in VERDICTS:
        raise ValueError("verdict")
    for k in ("gain", "cost_s", "chance", "value"):
        v = rec.get(k)
        if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)):
            raise ValueError("numeric " + k)
    if rec["verdict"] == "SUPPORTED" and rec.get("gain") is None:
        raise ValueError("a supported record needs a measured gain")


def load(path: Path) -> List[Dict[str, Any]]:
    """Read and verify the whole chain; any edit, deletion or reorder breaks it."""
    out: List[Dict[str, Any]] = []
    prev = GENESIS
    p = Path(path)
    if not p.exists():
        return out
    for n, line in enumerate(p.read_text().splitlines(), 1):
        if not line.strip():
            continue
        rec = json.loads(line)
        validate(rec)
        if rec.get("prev") != prev or rec.get("hash") != record_hash(rec):
            raise ValueError("ledger chain broken at line %d" % n)
        if any(r["id"] == rec["id"] for r in out):
            raise ValueError("duplicate id " + rec["id"])
        out.append(rec)
        prev = rec["hash"]
    return out


def append(path: Path, rec: Dict[str, Any]) -> Dict[str, Any]:
    """Append one record (id must be new). Returns the stored record with prev and hash."""
    rec = {k: v for k, v in rec.items() if k not in ("prev", "hash")}
    validate(rec)
    chain = load(path)
    if any(r["id"] == rec["id"] for r in chain):
        raise ValueError("duplicate id " + rec["id"])
    rec["prev"] = chain[-1]["hash"] if chain else GENESIS
    rec["hash"] = record_hash(rec)
    with Path(path).open("a") as fh:
        fh.write(_canon(rec) + "\n")
    return rec


def head(path: Path) -> str:
    chain = load(path)
    return chain[-1]["hash"] if chain else GENESIS
