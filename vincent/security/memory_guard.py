"""Memory-poisoning prevention: provenance + trust gating for writes into `vincent.engine.memory.HierarchicalMemory`.

A memory write is admitted to the retrievable store iff
  trust(source) >= min_trust  AND  (source not in require_verified or the record carries verified=True)
  AND injection_score(text + answer) < injection_threshold  AND  the per-source write budget is not exhausted.
Everything else goes to a quarantine list (auditable, never retrieved). Admitted records carry their provenance and an
HMAC-SHA256 tag over (text, answer, provenance); `load` drops records whose tag does not verify, so an attacker who can
edit the JSONL on disk cannot plant memories without the key. Retrieved context is spotlighted as untrusted data.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..engine.memory import HierarchicalMemory
from .injection import InjectionDetector, spotlight

DEFAULT_TRUST = {"operator": 1.0, "self_train:passed": 0.9, "verified_tool": 0.8, "user": 0.6, "self_train": 0.4,
                 "tool": 0.3, "web": 0.2, "unknown": 0.0}


@dataclass
class Provenance:
    source: str
    verified: bool = False
    author: str = ""
    ts: float = field(default_factory=time.time)


@dataclass
class TrustPolicy:
    trust: Dict[str, float] = field(default_factory=lambda: dict(DEFAULT_TRUST))
    min_trust: float = 0.5
    require_verified: Tuple[str, ...] = ("self_train", "self_train:passed", "verified_tool")
    injection_threshold: float = 0.5
    max_writes_per_source_per_hour: int = 500


@dataclass
class WriteDecision:
    accepted: bool
    reason: str


class GuardedMemory:
    def __init__(self, key: bytes, policy: Optional[TrustPolicy] = None, detector: Optional[InjectionDetector] = None,
                 memory: Optional[HierarchicalMemory] = None):
        self.key, self.policy = key, policy or TrustPolicy()
        self.detector = detector or InjectionDetector()          # heuristics-only unless a trained detector is passed
        self.mem = memory or HierarchicalMemory()
        self.quarantine: List[Dict[str, Any]] = []
        self._budget: Dict[str, List[float]] = {}

    def _tag(self, text: str, answer: str, prov: Dict[str, Any]) -> str:
        return hmac.new(self.key, json.dumps([text, answer, prov], sort_keys=True).encode(), hashlib.sha256).hexdigest()

    def write(self, text: str, answer: str, prov: Provenance) -> WriteDecision:
        p = self.policy
        now = time.time()
        recent = [t for t in self._budget.get(prov.source, []) if now - t < 3600]
        self._budget[prov.source] = recent
        reason = None
        if p.trust.get(prov.source, 0.0) < p.min_trust:
            reason = "low_trust_source"
        elif prov.source in p.require_verified and not prov.verified:
            reason = "unverified"
        elif len(recent) >= p.max_writes_per_source_per_hour:
            reason = "write_budget_exceeded"
        else:
            d = self.detector.detect(text + "\n" + answer)
            if d.score >= p.injection_threshold:
                reason = "injection:" + ",".join(d.rules or ["classifier"])
        if reason:
            self.quarantine.append({"text": text, "answer": answer, "prov": asdict(prov), "reason": reason})
            return WriteDecision(False, reason)
        recent.append(now)
        pd = asdict(prov)
        self.mem.add(text, answer, {"prov": pd, "tag": self._tag(text, answer, pd)}, ts=prov.ts)
        return WriteDecision(True, "ok")

    def retrieve(self, query: str, k: int = 3) -> List[Dict[str, Any]]:
        return self.mem.retrieve(query, k)

    def build_context(self, query: str, k: int = 3) -> Tuple[str, str]:
        """(system_instruction, spotlighted memory block)."""
        hits = self.retrieve(query, k)
        body = "\n\n".join(f"[memory {i + 1} | source={h['meta']['prov']['source']}] Q: {h['text'][:600]}\nA: {h['answer'][:800]}"
                           for i, h in enumerate(hits))
        return spotlight(body, source="memory store")

    def save(self, path: Path) -> None:
        self.mem.save(path)

    def load(self, path: Path) -> int:
        """Load records, dropping any whose HMAC tag is missing/invalid. Returns the number of dropped records."""
        dropped = 0
        for line in Path(path).read_text().splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
                meta = r.get("meta") or {}
                ok = hmac.compare_digest(self._tag(r["text"], r["answer"], meta["prov"]), meta["tag"])
            except (ValueError, KeyError, TypeError):
                ok = False
            if ok:
                self.mem.add(r["text"], r["answer"], meta, r.get("ts"))
            else:
                dropped += 1
        return dropped
