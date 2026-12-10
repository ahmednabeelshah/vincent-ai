"""Tamper-evident validation receipts.

A receipt records that a GPU gate passed (stress, equivalence, a context-ladder rung) on a hardware fingerprint with an
exact set of runtime source files. Profile selection uses receipts for two decisions only:
  * optimized RTX placement is allowed only after the conservative profile's stress receipt and the placement
    equivalence receipt exist for the same fingerprint and code;
  * full quality training on any platform needs a FRESH stress receipt for the profile it will train with.

Tamper evidence, not authentication: the digest detects accidental or partial edits (and a changed runtime file
invalidates every receipt), but anyone who can write the receipt directory can also recompute a digest. The receipts
live in the owner's checkpoint volume and the controller's local state; both are owner-only.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

ROOT = Path(__file__).resolve().parents[2]
RUNTIME_FILES = ("vincent/quant/training/v5_offload.py", "vincent/quant/training/v7_memory.py",
                 "vincent/quant/training/a10g_offload_spec.py", "vincent/gpu_readiness/resident.py",
                 "vincent/gpu_readiness/profiles.py")
KINDS = ("stress", "equivalence", "ladder", "checkpoint_roundtrip")
DEFAULT_MAX_AGE_DAYS = 14.0


def canonical(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode()


def code_digest(files: Iterable[str] = RUNTIME_FILES, root: Path = ROOT) -> str:
    h = hashlib.sha256()
    for rel in sorted(files):
        p = root / rel
        h.update(rel.encode() + b"\0")
        h.update(hashlib.sha256(p.read_bytes()).digest() if p.exists() else b"<missing>")
    return h.hexdigest()


def make(kind: str, profile: str, fingerprint: Dict[str, Any], measured: Dict[str, Any], *, passed: bool,
         code: Optional[str] = None, now: Optional[float] = None, **extra: Any) -> Dict[str, Any]:
    if kind not in KINDS:
        raise ValueError(f"unknown receipt kind {kind!r}")
    body = {"kind": kind, "profile": profile, "fingerprint": fingerprint, "code_digest": code or code_digest(),
            "passed": bool(passed), "measured": measured, "created_unix": float(now if now is not None else time.time()),
            **extra}
    body["digest"] = hashlib.sha256(canonical(body)).hexdigest()
    return body


def verify(r: Dict[str, Any], *, kind: str, profile: str, fingerprint: Dict[str, Any], code: Optional[str] = None,
           max_age_days: float = DEFAULT_MAX_AGE_DAYS, now: Optional[float] = None,
           accept_simulated: bool = False) -> List[str]:
    """Problems with using `r` as evidence for (kind, profile, fingerprint, code); empty list = valid. Receipts from a
    CPU simulation of the GPU workflow are never evidence unless the caller explicitly accepts them (tests only)."""
    problems = []
    if r.get("simulation") and not accept_simulated:
        problems.append("simulation receipt (CPU stand-in, not a GPU measurement)")
    body = {k: v for k, v in r.items() if k != "digest"}
    if hashlib.sha256(canonical(body)).hexdigest() != r.get("digest"):
        problems.append("digest mismatch (edited or truncated receipt)")
    if r.get("kind") != kind:
        problems.append(f"kind {r.get('kind')!r} != {kind!r}")
    if r.get("profile") != profile:
        problems.append(f"profile {r.get('profile')!r} != {profile!r}")
    if r.get("fingerprint") != fingerprint:
        problems.append("hardware fingerprint differs (card class, memory, driver major or torch build changed)")
    if r.get("code_digest") != (code or code_digest()):
        problems.append("runtime code changed since this receipt")
    if not r.get("passed"):
        problems.append("the recorded gate did not pass")
    age = ((now if now is not None else time.time()) - float(r.get("created_unix", 0))) / 86400.0
    if age > max_age_days:
        problems.append(f"stale: {age:.1f} days old > {max_age_days}")
    if age < -1 / 24:
        problems.append("created in the future")
    return problems


class ReceiptStore:
    """Directory of receipt JSON files (atomic writes)."""

    def __init__(self, root: os.PathLike):
        self.root = Path(root)

    def add(self, r: Dict[str, Any]) -> Path:
        self.root.mkdir(parents=True, exist_ok=True)
        p = self.root / f"{r['kind']}_{r['profile']}_{r['digest'][:16]}.json"
        tmp = p.with_suffix(".tmp")
        with open(tmp, "w") as f:
            json.dump(r, f, indent=1, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, p)
        return p

    def all(self) -> List[Dict[str, Any]]:
        out = []
        if self.root.is_dir():
            for p in sorted(self.root.glob("*.json")):
                try:
                    out.append(json.loads(p.read_text()))
                except (OSError, json.JSONDecodeError):
                    continue
        return out

    def find(self, **kw: Any) -> Optional[Dict[str, Any]]:
        """Newest receipt valid for the given verify() arguments, or None."""
        best = None
        for r in self.all():
            if not verify(r, **kw) and (best is None or r["created_unix"] > best["created_unix"]):
                best = r
        return best

    def explain(self, **kw: Any) -> List[str]:
        rs = [r for r in self.all() if r.get("kind") == kw.get("kind") and r.get("profile") == kw.get("profile")]
        if not rs:
            return [f"no {kw.get('kind')} receipt for {kw.get('profile')}"]
        newest = max(rs, key=lambda r: r.get("created_unix", 0))
        return verify(newest, **kw)
