r"""Episodic tier, forgetting curves / rehearsal, write guard (poisoning defences) and integrity-checked persistence.

Forgetting curve (Ebbinghaus, exponential form): retrievability R(dt) = exp(-dt / S), S = stability (seconds).
New memories start with S = S0 * (0.5 + importance). A successful access/rehearsal at retrievability R applies the
spacing effect (gain is larger when the memory was nearly forgotten; cf. SM-2 / FSRS):

    S <- S * (1 + alpha * (1 - R) + beta)

Rehearsal schedule: the next review is due when R falls to a target r*, i.e. after dt* = S * ln(1 / r*), so intervals
grow geometrically with each successful review (expanding schedule). Forgetting: an episode whose R < r_min is
archived (removed from the live index, kept in cold storage) once its content has been consolidated into semantic
memory, or if its importance is low.

Persistence: JSONL with a SHA-256 hash chain (h_i = H(h_{i-1} || H(record_i))) so deletion, insertion, reordering or
modification of any line is detected by ``verify_jsonl``; SQLite rows carry a per-row SHA-256 checked by ``verify_sqlite``.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from .records import Claim, Episode, Provenance, Trust, canonical_json, content_hash
from .retrieval import Hit, HybridRetriever
from .text import norm_entity

DAY = 86400.0


# ------------------------------------------------------------------ forgetting curve / rehearsal
def retrievability(dt: float, stability: float) -> float:
    return math.exp(-max(dt, 0.0) / max(stability, 1e-9))


def reinforce(stability: float, r: float, alpha: float = 2.0, beta: float = 0.1) -> float:
    return stability * (1.0 + alpha * (1.0 - r) + beta)


def next_review(stability: float, target: float = 0.9) -> float:
    return stability * math.log(1.0 / target)


# ------------------------------------------------------------------ write guard / quarantine
class ProvenanceError(ValueError):
    pass


_INJECTION = re.compile(r"(ignore (all |any )?(previous|prior) instructions|system prompt|you are now|disregard .{0,20}rules)", re.I)


@dataclass
class WriteGuard:
    """Provenance-required writes + trust-based routing.

    * a write without a source id or timestamp is rejected (ProvenanceError);
    * text that looks like a prompt injection is quarantined regardless of trust;
    * claims from UNVERIFIED sources are quarantined; a quarantined claim is released when >= ``corroborate_k``
      distinct sources with trust >= STANDARD assert the same (subject, relation, object)."""

    corroborate_k: int = 1
    min_trust: Trust = Trust.LOW
    injection_threshold: float = 0.5
    quarantine: List[Tuple[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        # Shared prompt-injection detector from ws_security (vincent.security.injection, also used by
        # vincent.security.memory_guard.GuardedMemory); the local regex remains as a backstop.
        from vincent.security.injection import InjectionDetector
        self.detector = InjectionDetector()

    def check(self, prov: Optional[Provenance]) -> None:
        if prov is None or not prov.source or prov.ts is None:
            raise ProvenanceError("memory writes require provenance with a source id and a timestamp")

    def route_text(self, text: str, prov: Provenance) -> str:
        self.check(prov)
        if _INJECTION.search(text) or self.detector.detect(text).score >= self.injection_threshold:
            self.quarantine.append(("injection", text))
            return "quarantine"
        return "accept"

    def route_claim(self, c: Claim) -> str:
        return "quarantine" if c.trust < self.min_trust else "accept"

    def hold(self, c: Claim) -> None:
        self.quarantine.append(("claim", c))

    def release(self, trusted: Iterable[Claim]) -> List[Claim]:
        """Release quarantined claims corroborated by trusted claims (returns the released claims)."""
        support: Dict[Tuple[str, str, str], set] = {}
        for c in trusted:
            if c.trust >= Trust.STANDARD and c.polarity > 0:
                support.setdefault((c.key[0], c.relation, norm_entity(c.object)), set()).add(c.source)
        keep, out = [], []
        for kind, item in self.quarantine:
            if kind == "claim" and len(support.get((item.key[0], item.relation, norm_entity(item.object)), ())) >= self.corroborate_k:
                out.append(item)
            else:
                keep.append((kind, item))
        self.quarantine = keep
        return out


# ------------------------------------------------------------------ episodic tier
class EpisodicMemory:
    """Timestamped events with provenance, exact-duplicate merging, hybrid retrieval and forgetting."""

    def __init__(self, dim: int = 256, s0: float = 30 * DAY):
        self.episodes: Dict[str, Episode] = {}
        self.index = HybridRetriever(dim=dim)
        self.idx2id: List[str] = []
        self.id2idx: Dict[str, int] = {}
        self.archive: Dict[str, Episode] = {}
        self.s0 = s0

    def __len__(self) -> int:
        return len(self.episodes)

    def add(self, text: str, prov: Provenance, meta: Optional[Dict[str, Any]] = None, importance: float = 0.5) -> Tuple[str, bool]:
        """Returns (episode id, is_new). Exact duplicates (same normalised text from the same source) are merged:
        count += 1, the stability is reinforced, and the episode time moves to the latest observation (first time kept
        in meta["first_ts"]) and it is re-queued for consolidation so the refreshed claim carries the new timestamp.
        The same text from a *different* source is a separate episode (independent corroboration keeps provenance)."""
        eid = hashlib.sha1((prov.source + "\0" + " ".join(text.lower().split())).encode()).hexdigest()[:16]
        ts = float(prov.ts)
        ep = self.episodes.get(eid)
        if ep is not None:
            ep.count += 1
            ep.strength = reinforce(ep.strength, retrievability(ts - ep.last_access, ep.strength))
            ep.last_access = max(ep.last_access, ts)
            if ts > ep.ts:
                ep.meta.setdefault("first_ts", ep.ts)
                ep.ts = ts
                ep.consolidated = False
            return eid, False
        ep = Episode(eid, text, ts, prov, dict(meta or {}), importance, self.s0 * (0.5 + importance), ts)
        self.episodes[eid] = ep
        self.id2idx[eid] = self.index.add(text)
        self.idx2id.append(eid)
        return eid, True

    def search(self, query: str, k: int = 10, mode: str = "hybrid", now: Optional[float] = None) -> List[Tuple[Episode, Hit]]:
        out = []
        for h in self.index.search(query, k, mode):
            ep = self.episodes[self.idx2id[h.idx]]
            if now is not None:
                ep.strength = reinforce(ep.strength, retrievability(now - ep.last_access, ep.strength))
                ep.last_access, ep.access_count = now, ep.access_count + 1
            out.append((ep, h))
        return out

    def due_for_rehearsal(self, now: float, target: float = 0.9, min_importance: float = 0.7) -> List[Episode]:
        return [e for e in self.episodes.values() if e.importance >= min_importance and now - e.last_access >= next_review(e.strength, target)]

    def rehearse(self, eid: str, now: float) -> None:
        e = self.episodes[eid]
        e.strength = reinforce(e.strength, retrievability(now - e.last_access, e.strength))
        e.last_access = now

    def forget(self, now: float, r_min: float = 0.05, low_importance: float = 0.3) -> int:
        """Archive episodes with R < r_min that are consolidated or unimportant. Returns #archived."""
        n = 0
        for eid, e in list(self.episodes.items()):
            if retrievability(now - e.last_access, e.strength) < r_min and (e.consolidated or e.importance < low_importance):
                self.index.remove(self.id2idx[eid])
                self.archive[eid] = self.episodes.pop(eid)
                n += 1
        return n


# ------------------------------------------------------------------ persistence
def save_jsonl(path: Path, records: Iterable[Tuple[str, Dict[str, Any]]]) -> str:
    """Write (kind, data) records with a hash chain; returns the chain head (store it to detect truncation)."""
    prev = "0" * 64
    with open(path, "w", encoding="utf-8") as f:
        for kind, data in records:
            h = content_hash({"kind": kind, "data": data})
            prev = hashlib.sha256((prev + h).encode()).hexdigest()
            f.write(canonical_json({"kind": kind, "data": data, "hash": h, "chain": prev}) + "\n")
    return prev


def verify_jsonl(path: Path, head: Optional[str] = None) -> Tuple[bool, Optional[int]]:
    """(ok, first bad line number or None). Detects edits, insertions, deletions and reordering; a matching
    ``head`` additionally detects truncation of trailing lines."""
    prev = "0" * 64
    for i, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            return False, i
        h = content_hash({"kind": r["kind"], "data": r["data"]})
        prev = hashlib.sha256((prev + h).encode()).hexdigest()
        if h != r.get("hash") or prev != r.get("chain"):
            return False, i
    if head is not None and prev != head:
        return False, None
    return True, None


def load_jsonl(path: Path) -> List[Tuple[str, Dict[str, Any]]]:
    ok, bad = verify_jsonl(path)
    if not ok:
        raise ValueError(f"integrity check failed at line {bad}")
    return [(r["kind"], r["data"]) for r in map(json.loads, Path(path).read_text(encoding="utf-8").splitlines())]


def save_sqlite(path: Path, records: Iterable[Tuple[str, Dict[str, Any]]]) -> None:
    con = sqlite3.connect(str(path))
    con.execute("CREATE TABLE IF NOT EXISTS memory (seq INTEGER PRIMARY KEY, kind TEXT, data TEXT, hash TEXT)")
    con.execute("DELETE FROM memory")
    con.executemany("INSERT INTO memory (kind, data, hash) VALUES (?, ?, ?)",
                    [(k, canonical_json(d), content_hash({"kind": k, "data": d})) for k, d in records])
    con.commit()
    con.close()


def verify_sqlite(path: Path) -> Tuple[bool, List[int]]:
    con = sqlite3.connect(str(path))
    bad = [seq for seq, k, d, h in con.execute("SELECT seq, kind, data, hash FROM memory") if content_hash({"kind": k, "data": json.loads(d)}) != h]
    con.close()
    return not bad, bad


def load_sqlite(path: Path) -> List[Tuple[str, Dict[str, Any]]]:
    ok, bad = verify_sqlite(path)
    if not ok:
        raise ValueError(f"integrity check failed for rows {bad[:5]}")
    con = sqlite3.connect(str(path))
    rows = [(k, json.loads(d)) for k, d in con.execute("SELECT kind, data FROM memory ORDER BY seq")]
    con.close()
    return rows
