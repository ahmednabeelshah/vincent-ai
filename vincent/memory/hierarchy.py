"""Hierarchical memory on top of :class:`MemoryStore`: episodes -> entity summaries -> project facts.

Levels
  L0 episodes   ``MemoryStore`` (guarded writes, provenance, integrity hashes, hybrid BM25+dense search).
  L1 summaries  one per entity: the episodes that mention it, extractively compressed (``compression.compress``)
                with every kept sentence traceable to its episode id.
  L2 facts      ``FactLedger``: the CURRENT value of each (subject, relation) with full provenance, and the history
                of values it superseded.

Supersession (contradiction handling). A new claim for a key replaces the current value iff its rank is higher:

    rank(c) = (verified(c) and trust(c) >= STANDARD,  trust(c),  ts(c))        compared lexicographically

so a newer *verified* fact supersedes an older one; an unverified claim never overrides a verified one; a lower-trust
source never overrides a higher-trust one, however new (memory poisoning); among equals the newer one wins. Every
superseded value is kept with its provenance and a ``superseded_by`` pointer, and every losing claim that disagreed
with the current value is recorded as a contradiction - nothing is deleted.

Dependency-aware context selection (``select_context``): seed entities = entities in the query + subjects of the top
hybrid-search episodes; then follow current facts (subject -> object) for up to ``hops`` steps, so a chain whose links
live in far-apart chunks ("A works at B" ... 5000 episodes later ... "B is located in C") is assembled. Facts are
rendered first (one line each, with source/trust/ts and what they superseded), then the supporting episodes of those
facts (dependencies before the facts that use them), then other relevant episodes, until the token budget is spent.
Episodes whose every claim was superseded are excluded (stale), but stay in the store and in fact provenance.

Untrusted sources: writes still pass ``WriteGuard`` (injection patterns, rate limit, trust ceilings). Optionally a
``security.memory_guard.TrustPolicy`` maps source names to trust levels, so its trust table is reused here.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .compression import compress
from .records import Provenance, Trust
from .store import MemoryStore
from .text import count_tokens, entity_mentions, norm_entity


@dataclass
class FactVersion:
    subject: str
    relation: str
    object: str
    source: str
    trust: int
    ts: float
    verified: bool
    episode_id: Optional[str]
    superseded_by: Optional[int] = None         # index into FactLedger.versions
    supersedes: Optional[int] = None

    def rank(self) -> tuple:
        return (bool(self.verified and self.trust >= Trust.STANDARD), int(self.trust), float(self.ts))


@dataclass
class Contradiction:
    key: Tuple[str, str]
    kept: int
    rejected: int
    reason: str


@dataclass
class FactLedger:
    versions: List[FactVersion] = field(default_factory=list)
    current: Dict[Tuple[str, str], int] = field(default_factory=dict)
    contradictions: List[Contradiction] = field(default_factory=list)
    by_subject: Dict[str, Set[str]] = field(default_factory=dict)

    def offer(self, v: FactVersion) -> bool:
        """Insert a claim; returns True iff it became the current value."""
        key = (norm_entity(v.subject), v.relation)
        v.subject = key[0]
        self.versions.append(v)
        i = len(self.versions) - 1
        cur = self.current.get(key)
        if cur is None:
            self.current[key] = i
            self.by_subject.setdefault(key[0], set()).add(v.relation)
            return True
        old = self.versions[cur]
        same = norm_entity(old.object) == norm_entity(v.object)
        if v.rank() > old.rank():
            if same:                                      # corroboration with stronger provenance
                v.supersedes, old.superseded_by = cur, i
            else:
                v.supersedes, old.superseded_by = cur, i
                self.contradictions.append(Contradiction(key, i, cur, "superseded by newer/stronger claim"))
            self.current[key] = i
            return True
        if not same:
            why = ("lower trust" if v.trust < old.trust else
                   "unverified vs verified" if old.verified and not v.verified else "older")
            self.contradictions.append(Contradiction(key, cur, i, why))
        return False

    def get(self, subject: str, relation: str) -> Optional[FactVersion]:
        i = self.current.get((norm_entity(subject), relation))
        return None if i is None else self.versions[i]

    def history(self, subject: str, relation: str) -> List[FactVersion]:
        key = (norm_entity(subject), relation)
        return [v for v in self.versions if (v.subject, v.relation) == key]

    def facts_about(self, subject: str) -> List[FactVersion]:
        s = norm_entity(subject)
        return [self.versions[self.current[(s, r)]] for r in sorted(self.by_subject.get(s, ()))]


@dataclass
class ContextItem:
    kind: str            # "fact" | "episode" | "summary"
    text: str
    ref: str             # fact key or episode id
    tokens: int
    hop: int = 0


class HierarchicalMemory:
    """Episodes -> summaries -> facts, with supersession and dependency-aware context selection."""

    def __init__(self, store: Optional[MemoryStore] = None, trust_policy=None):
        self.store = store or MemoryStore()
        self.facts = FactLedger()
        self.trust_policy = trust_policy                 # optional security.memory_guard.TrustPolicy
        self._entity_eps: Dict[str, List[str]] = {}
        self._ep_claims: Dict[str, List[int]] = {}
        self._summaries: Dict[str, Tuple[str, List[str]]] = {}

    # ---------------------------------------------------------------- writes
    def trust_for(self, source: str, default: Trust = Trust.STANDARD) -> Trust:
        if self.trust_policy is None:
            return default
        t = float(self.trust_policy.trust.get(source, self.trust_policy.trust.get("unknown", 0.0)))
        return Trust.HIGH if t >= 0.9 else Trust.STANDARD if t >= 0.6 else Trust.LOW if t >= 0.2 else Trust.UNVERIFIED

    def write(self, text: str, prov: Provenance, claims: Sequence[Tuple[str, str, str]] = (), importance: float = 0.5):
        if self.trust_policy is not None:
            prov = Provenance(prov.source, min(prov.trust, self.trust_for(prov.source)), prov.ts, prov.ref, prov.verified)
        n_before = len(self.store.episodes)
        d = self.store.write(text, prov, [(s, r, o, 1) for s, r, o in claims], importance)
        if not d.allowed or d.quarantined:
            return d
        eid = self.store._by_text[(text.strip().lower(), prov.source)]
        if len(self.store.episodes) == n_before:          # duplicate text: counted, claims already recorded
            return d
        for e in {norm_entity(e) for e in entity_mentions(text)} | {norm_entity(s) for s, _, _ in claims} \
                | {norm_entity(o) for _, _, o in claims}:
            self._entity_eps.setdefault(e, []).append(eid)
            self._summaries.pop(e, None)
        ids = []
        for s, r, o in claims:
            self.facts.offer(FactVersion(s, r, o, prov.source, int(d.trust), float(prov.ts), bool(prov.verified), eid))
            ids.append(len(self.facts.versions) - 1)
        self._ep_claims[eid] = ids
        return d

    # ---------------------------------------------------------------- level 1
    def summary(self, entity: str, budget: int = 120, query: str = "") -> Tuple[str, List[str]]:
        """Extractive summary of the live (non-stale) episodes about ``entity``; returns (text, episode ids)."""
        e = norm_entity(entity)
        if e in self._summaries and not query:
            return self._summaries[e]
        eids = [i for i in self._entity_eps.get(e, []) if i in self.store.episodes and not self.is_stale(i)]
        sents = [self.store.episodes[i].text for i in eids]
        c = compress(query or entity, sents, budget)
        out = (c.text, [eids[k] for k in c.kept])
        if not query:
            self._summaries[e] = out
        return out

    def is_stale(self, eid: str) -> bool:
        ids = self._ep_claims.get(eid) or []
        return bool(ids) and all(self.facts.versions[i].superseded_by is not None
                                 and norm_entity(self.facts.versions[i].object)
                                 != norm_entity(self._current_object(i)) for i in ids)

    def _current_object(self, i: int) -> str:
        v = self.facts.versions[i]
        cur = self.facts.get(v.subject, v.relation)
        return cur.object if cur else ""

    # ---------------------------------------------------------------- level 2 / selection
    @staticmethod
    def render_fact(v: FactVersion, prev: Optional[FactVersion] = None) -> str:
        s = f"FACT {v.subject} | {v.relation} | {v.object} (source={v.source}, trust={int(v.trust)}, verified={v.verified}, ts={v.ts:g})"
        if prev is not None and norm_entity(prev.object) != norm_entity(v.object):
            s += f" [supersedes {prev.object} from {prev.source} ts={prev.ts:g}]"
        return s

    def select_context(self, query: str, budget: int = 400, k_seed: int = 5, hops: int = 3,
                       now: Optional[float] = None) -> List[ContextItem]:
        now = float("inf") if now is None else now
        query_seeds = [norm_entity(e) for e in entity_mentions(query)]
        top = self.store._ret.search(query, k=k_seed * 3)
        top_eids = []
        for h in top:
            eid = self.store._idx.get(h.idx)
            if eid in self.store.episodes and not self.is_stale(eid):
                top_eids.append(eid)
        ret_seeds = [self.facts.versions[i].subject for eid in top_eids[:k_seed] for i in self._ep_claims.get(eid, [])]
        fact_items: List[Tuple[int, FactVersion]] = []
        seen_keys: Set[Tuple[str, str]] = set()
        # The query's own entities are expanded first (whole chains), then entities of the top retrieved episodes.
        for seeds in (query_seeds, ret_seeds):
            self._expand(list(dict.fromkeys(seeds)), hops, fact_items, seen_keys)
        items: List[ContextItem] = []
        used = 0

        def add(item: ContextItem) -> bool:
            nonlocal used
            if used + item.tokens > budget:
                return False
            items.append(item)
            used += item.tokens
            return True

        for hop, v in fact_items:
            prev = self.facts.versions[v.supersedes] if v.supersedes is not None else None
            t = self.render_fact(v, prev)
            add(ContextItem("fact", t, f"{v.subject}|{v.relation}", count_tokens(t), hop))
        have = set()
        # dependencies (deepest hop first) before the facts that use them
        for hop, v in sorted(fact_items, key=lambda x: -x[0]):
            if v.episode_id and v.episode_id in self.store.episodes and v.episode_id not in have:
                ep = self.store.episodes[v.episode_id]
                if add(ContextItem("episode", ep.text, ep.id, count_tokens(ep.text), hop)):
                    have.add(ep.id)
        for eid in top_eids:
            if eid not in have:
                ep = self.store.episodes[eid]
                if add(ContextItem("episode", ep.text, eid, count_tokens(ep.text))):
                    have.add(eid)
        return items

    def _expand(self, frontier: List[str], hops: int, out: List[Tuple[int, FactVersion]],
                seen_keys: Set[Tuple[str, str]]) -> None:
        """Breadth-first over current facts (subject -> object), at most ``hops`` steps past the seeds."""
        seen_ent = set(frontier)
        h = 0
        while frontier and h <= hops:
            nxt = []
            for e in frontier:
                for v in self.facts.facts_about(e):
                    if (v.subject, v.relation) in seen_keys:
                        continue
                    seen_keys.add((v.subject, v.relation))
                    out.append((h, v))
                    o = norm_entity(v.object)
                    if o not in seen_ent:
                        seen_ent.add(o)
                        nxt.append(o)
            frontier, h = nxt, h + 1

    def answer(self, subject: str, relation_path: Sequence[str]) -> Optional[str]:
        """Follow current facts along ``relation_path`` (used by the benchmarks' deterministic reader)."""
        cur = norm_entity(subject)
        for r in relation_path:
            v = self.facts.get(cur, r)
            if v is None:
                return None
            cur = norm_entity(v.object)
        return cur


def render(items: Iterable[ContextItem]) -> str:
    return "\n".join(i.text for i in items)
