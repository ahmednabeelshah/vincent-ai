"""MemoryStore: guarded writes, exact-duplicate merging, claim log, consolidation into facts, forgetting, integrity checks."""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

from .conflict import resolve
from .records import Claim, Episode, Fact, Provenance, Trust, content_hash
from .retrieval import HybridRetriever
from .security import Decision, WriteGuard
from .text import norm_entity


class MemoryStore:
    def __init__(self, guard: Optional[WriteGuard] = None, half_life: Optional[float] = None, base_strength: float = 86400.0):
        self.guard = guard or WriteGuard()
        self.half_life = half_life
        self.base_strength = base_strength
        self.episodes: Dict[str, Episode] = {}
        self.claims: List[Claim] = []
        self.quarantine: List[Tuple[str, Provenance]] = []
        self.rejected: List[Tuple[str, str]] = []
        self.facts: Dict[tuple, Fact] = {}
        self._hashes: Dict[str, str] = {}
        self._by_text: Dict[Tuple[str, str], str] = {}
        self._ret = HybridRetriever()
        self._idx: Dict[int, str] = {}

    # ---- write path ----
    def write(self, text: str, prov: Provenance, claims: Optional[List[Tuple[str, str, str, int]]] = None, importance: float = 0.5) -> Decision:
        d = self.guard.check(text, prov)
        if not d.allowed:
            self.rejected.append((text[:80], d.reason))
            return d
        if d.quarantined:
            self.quarantine.append((text, prov))
            return d
        prov = Provenance(prov.source, d.trust, prov.ts, prov.ref, prov.verified)
        key = (text.strip().lower(), prov.source)
        if key in self._by_text:
            ep = self.episodes[self._by_text[key]]
            ep.count += 1; ep.last_access = prov.ts; ep.strength += self.base_strength
            self._hashes[ep.id] = self._h(ep)
            return d
        eid = f"ep{len(self.episodes)}"
        ep = Episode(eid, text, prov.ts, prov, importance=importance, strength=self.base_strength * (1 + importance), last_access=prov.ts)
        self.episodes[eid] = ep
        self._by_text[key] = eid
        self._idx[self._ret.add(text)] = eid
        for s, r, o, pol in claims or []:
            self.claims.append(Claim(s, r, o, prov.source, d.trust, prov.ts, eid, pol))
        self._hashes[eid] = self._h(ep)
        return d

    # ---- consolidation ----
    def consolidate(self, now: float, strategy: str = "bayes", reliability: Optional[Dict[str, float]] = None) -> List[Fact]:
        facts = resolve(self.claims, now, self.half_life, reliability, strategy=strategy)
        self.facts = {(f.subject, f.relation): f for f in facts}
        for c in self.claims:
            if c.episode_id in self.episodes:
                self.episodes[c.episode_id].consolidated = True
        return facts

    def fact(self, subject: str, relation: str) -> Optional[Fact]:
        return self.facts.get((norm_entity(subject), relation))

    # ---- retrieval and forgetting ----
    def retention(self, ep: Episode, now: float) -> float:
        """Ebbinghaus-style R = exp(-dt/S)."""
        return math.exp(-max(now - ep.last_access, 0.0) / max(ep.strength, 1.0))

    def search(self, query: str, now: float, k: int = 5) -> List[Episode]:
        out = []
        for h in self._ret.search(query, k=k * 3):
            ep = self.episodes.get(self._idx.get(h.idx))
            if ep and self.retention(ep, now) > 0.01:
                ep.access_count += 1
                out.append(ep)
        return out[:k]

    def forget(self, now: float, threshold: float = 0.05) -> int:
        n = 0
        for eid, ep in list(self.episodes.items()):
            if ep.consolidated and self.retention(ep, now) < threshold:
                del self.episodes[eid]; self._hashes.pop(eid, None); n += 1
        return n

    # ---- integrity ----
    @staticmethod
    def _h(ep: Episode) -> str:
        """Hash only immutable content (text, ts, provenance); counters and strengths legitimately change."""
        return content_hash({"id": ep.id, "text": ep.text, "ts": ep.ts, "prov": ep.provenance.to_dict()})

    def verify(self) -> List[str]:
        """Ids of episodes whose content no longer matches the hash recorded at write time."""
        return [i for i, ep in self.episodes.items() if self._h(ep) != self._hashes.get(i)]
