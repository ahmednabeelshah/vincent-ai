"""Record types for the memory subsystem and their canonical integrity hashes.

Every write carries a :class:`Provenance` (who said it, how much we trust them, when). Hashes are SHA-256 over a
canonical JSON encoding (sorted keys, no whitespace), so any byte-level change to a persisted record is detected.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from enum import IntEnum
from typing import Any, Dict, List, Optional


class Trust(IntEnum):
    """Ordinal trust levels. UNVERIFIED writes are quarantined; SYSTEM is reserved for verified tool output."""

    UNVERIFIED = 0
    LOW = 1
    STANDARD = 2
    HIGH = 3
    SYSTEM = 4


#: Prior probability that a claim from a source at this trust level is correct (used before any reliability
#: has been estimated). UNVERIFIED = 0.5 is only a placeholder: ConflictResolver.rho maps UNVERIFIED sources to
#: 1/K (zero evidence weight for K candidate values) unless a reliability has been estimated for that source.
DEFAULT_RELIABILITY: Dict[Trust, float] = {
    Trust.UNVERIFIED: 0.5,
    Trust.LOW: 0.6,
    Trust.STANDARD: 0.8,
    Trust.HIGH: 0.95,
    Trust.SYSTEM: 0.99,
}


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def content_hash(obj: Any) -> str:
    """SHA-256 hex digest of the canonical JSON encoding of ``obj``."""
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


@dataclass
class Provenance:
    """Where a memory came from. ``source`` and ``ts`` are mandatory for every write (see security.WriteGuard)."""

    source: str
    trust: Trust = Trust.STANDARD
    ts: Optional[float] = None
    ref: Optional[str] = None          # e.g. document/URL/tool-call id
    verified: bool = False             # True when an objective verifier confirmed the content

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["trust"] = int(self.trust)
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Provenance":
        return cls(d["source"], Trust(int(d.get("trust", Trust.STANDARD))), d.get("ts"), d.get("ref"), bool(d.get("verified", False)))


@dataclass
class Episode:
    """A timestamped event (observation, utterance, tool result). ``strength`` is the forgetting-curve stability S
    in seconds; ``count`` counts exact-duplicate observations merged into this record."""

    id: str
    text: str
    ts: float
    provenance: Provenance
    meta: Dict[str, Any] = field(default_factory=dict)
    importance: float = 0.5
    strength: float = 0.0
    last_access: float = 0.0
    access_count: int = 0
    count: int = 1
    consolidated: bool = False
    extra_sources: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["provenance"] = self.provenance.to_dict()
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Episode":
        d = dict(d)
        d["provenance"] = Provenance.from_dict(d["provenance"])
        return cls(**d)


@dataclass
class Claim:
    """One assertion (subject, relation, object) by one source at one time. ``polarity`` = -1 encodes a negation
    ("X no longer lives in Y"). Claims are never overwritten; facts are *derived* from claims."""

    subject: str
    relation: str
    object: str
    source: str
    trust: Trust
    ts: float
    episode_id: Optional[str] = None
    polarity: int = 1
    count: int = 1

    @property
    def key(self) -> tuple:
        from .text import norm_entity
        return norm_entity(self.subject), self.relation

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["trust"] = int(self.trust)
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Claim":
        d = dict(d)
        d["trust"] = Trust(int(d["trust"]))
        return cls(**d)


@dataclass
class Fact:
    """A resolved semantic fact. ``confidence`` is the posterior of ``object`` among the candidate values;
    ``sources`` lists the distinct sources whose latest claim supports it; ``contested`` marks a surfaced conflict."""

    subject: str
    relation: str
    object: str
    confidence: float
    sources: List[str]
    first_seen: float
    last_seen: float
    support: int = 1
    contested: bool = False
    established: bool = False
    alternatives: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Procedure:
    """A reusable skill: a code snippet or a solution template with ``{slot}`` placeholders, plus its track record."""

    id: str
    name: str
    description: str
    body: str
    kind: str = "template"           # "code" | "template"
    provenance: Optional[Provenance] = None
    tags: List[str] = field(default_factory=list)
    successes: int = 0
    failures: int = 0
    verified: bool = False
    created: float = 0.0
    last_used: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["provenance"] = self.provenance.to_dict() if self.provenance else None
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Procedure":
        d = dict(d)
        d["provenance"] = Provenance.from_dict(d["provenance"]) if d.get("provenance") else None
        return cls(**d)
