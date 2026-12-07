r"""Semantic memory (claims -> resolved facts), conflict resolution and the knowledge graph.

Conflict resolution ("evidence" policy) is a naive-Bayes truth-discovery model (Dawid & Skene 1979 / TruthFinder).
For a functional key (subject, relation) with K possible values and sources s with reliability rho_s, if every source
reports the true value with prob. rho_s and a uniformly random wrong value otherwise, the log-posterior is

    log P(v | claims) = const + sum_s  pol_s [c_s = v] * log((K - 1) rho_s / (1 - rho_s)) * gamma_s

where c_s is source s's *latest* claim on the key (so repeating a claim adds no evidence: one source, one vote),
pol_s = -1 for negations, and gamma_s = 2^{-(t_ref - t_s) / h_r} discounts claims older than the newest claim t_ref
with a relation-specific half-life h_r (mutable relations such as lives_in change; static ones have h_r = inf).
Unclaimed values keep score 0, so P is a softmax over claimed values plus (K - #claimed) zero-score values.

A contradiction is *surfaced* (never silently overwritten) when the runner-up keeps posterior >= contest_min while
both values are backed by sources of trust >= STANDARD. All claims are retained, so the decision is auditable.
Alternative policies for ablation: "latest" (newest claim wins), "reliability" (most reliable source, then newest),
"majority" (most distinct sources).
"""
from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

from .records import DEFAULT_RELIABILITY, Claim, Fact, Trust
from .text import norm_entity


@dataclass(frozen=True)
class RelationSchema:
    name: str
    functional: bool = True          # single-valued at any time -> conflicts are possible
    half_life: float = math.inf      # evidence half-life in seconds (inf = static relation)


DAY = 86400.0
DEFAULT_SCHEMA: Dict[str, RelationSchema] = {
    "lives_in": RelationSchema("lives_in", True, 180 * DAY),
    "works_for": RelationSchema("works_for", True, 180 * DAY),
    "headquartered_in": RelationSchema("headquartered_in", True, 365 * DAY),
    "located_in": RelationSchema("located_in", True),
    "born_in": RelationSchema("born_in", True),
    "visited": RelationSchema("visited", False),
    "knows": RelationSchema("knows", False),
}


@dataclass
class Resolution:
    value: Optional[str]
    confidence: float
    posterior: Dict[str, float]
    contested: bool
    supporters: List[str]


class ConflictResolver:
    def __init__(self, policy: str = "evidence", schema: Optional[Dict[str, RelationSchema]] = None,
                 reliability: Optional[Dict[str, float]] = None, domain_size: int = 20, contest_min: float = 0.2):
        assert policy in ("evidence", "latest", "reliability", "majority")
        self.policy, self.schema = policy, schema or DEFAULT_SCHEMA
        self.reliability: Dict[str, float] = dict(reliability or {})
        self.K, self.contest_min = domain_size, contest_min

    def rho(self, c: Claim) -> float:
        """Source reliability. An UNVERIFIED source without an estimate gets rho = 1/K, the value at which its
        log-likelihood ratio log((K-1) rho / (1 - rho)) is exactly 0 (uninformative) for K candidate values."""
        if c.source not in self.reliability and Trust(c.trust) == Trust.UNVERIFIED:
            return 1.0 / self.K
        r = self.reliability.get(c.source, DEFAULT_RELIABILITY[Trust(c.trust)])
        return min(max(r, 1e-3), 1 - 1e-3)

    @staticmethod
    def latest_per_source(claims: Iterable[Claim]) -> Dict[str, Claim]:
        last: Dict[str, Claim] = {}
        for c in claims:
            if c.source not in last or c.ts >= last[c.source].ts:
                last[c.source] = c
        return last

    def resolve(self, claims: List[Claim]) -> Resolution:
        if not claims:
            return Resolution(None, 0.0, {}, False, [])
        rel = self.schema.get(claims[0].relation, RelationSchema(claims[0].relation))
        last = self.latest_per_source(claims)
        pos = [c for c in last.values() if c.polarity > 0]
        if self.policy == "latest":
            c = max(claims, key=lambda c: c.ts)
            return Resolution(c.object if c.polarity > 0 else None, 1.0, {c.object: 1.0}, False, [c.source])
        if self.policy == "reliability":
            if not pos:
                return Resolution(None, 0.0, {}, False, [])
            c = max(pos, key=lambda c: (self.rho(c), c.ts))
            return Resolution(c.object, self.rho(c), {c.object: self.rho(c)}, False, [c.source])
        if self.policy == "majority":
            cnt: Dict[str, int] = defaultdict(int)
            for c in pos:
                cnt[norm_entity(c.object)] += 1
            if not cnt:
                return Resolution(None, 0.0, {}, False, [])
            best = max(cnt, key=lambda v: (cnt[v], max(c.ts for c in pos if norm_entity(c.object) == v)))
            disp = next(c.object for c in pos if norm_entity(c.object) == best)
            return Resolution(disp, cnt[best] / sum(cnt.values()), {k: v / sum(cnt.values()) for k, v in cnt.items()},
                              len(cnt) > 1, [c.source for c in pos if norm_entity(c.object) == best])
        # evidence policy
        t_ref = max(c.ts for c in last.values())
        score: Dict[str, float] = defaultdict(float)
        display: Dict[str, str] = {}
        trusted: Dict[str, bool] = defaultdict(bool)
        for c in last.values():
            v = norm_entity(c.object)
            display.setdefault(v, c.object)
            rho = self.rho(c)
            w = math.log((self.K - 1) * rho / (1 - rho))
            gamma = 1.0 if math.isinf(rel.half_life) else 2.0 ** (-(t_ref - c.ts) / rel.half_life)
            score[v] += c.polarity * w * gamma
            if c.polarity > 0 and c.trust >= Trust.STANDARD and gamma > 0.25:
                trusted[v] = True
        n_unseen = max(self.K - len(score), 0)
        m = max(list(score.values()) + [0.0])
        z = sum(math.exp(s - m) for s in score.values()) + n_unseen * math.exp(-m)
        post = {display[v]: math.exp(s - m) / z for v, s in score.items()}
        ranked = sorted(post.items(), key=lambda x: -x[1])
        best, conf = ranked[0]
        if score[norm_entity(best)] <= 0:
            return Resolution(None, 0.0, post, False, [])
        contested = len(ranked) > 1 and ranked[1][1] >= self.contest_min and trusted[norm_entity(ranked[1][0])] and trusted[norm_entity(best)]
        sup = [c.source for c in pos if norm_entity(c.object) == norm_entity(best)]
        return Resolution(best, conf, post, contested, sup)


@dataclass
class Contradiction:
    subject: str
    relation: str
    winner: str
    posterior: Dict[str, float]
    claims: List[Claim] = field(default_factory=list)


class SemanticMemory:
    """Claims are append-only (duplicates from the same source merged by count/ts); facts are derived lazily."""

    def __init__(self, resolver: Optional[ConflictResolver] = None, min_sources_established: int = 2):
        self.resolver = resolver or ConflictResolver()
        self.claims: Dict[Tuple[str, str], List[Claim]] = defaultdict(list)
        self._facts: Dict[Tuple[str, str], List[Fact]] = {}
        self._dirty: set = set()
        self.min_sources = min_sources_established
        self.graph = KnowledgeGraph()

    def add_claim(self, c: Claim) -> None:
        key = c.key
        for old in self.claims[key]:
            if old.source == c.source and norm_entity(old.object) == norm_entity(c.object) and old.polarity == c.polarity:
                old.count += 1                                  # merge duplicate: strengthen, refresh recency
                old.ts = max(old.ts, c.ts)
                break
        else:
            self.claims[key].append(c)
        self._dirty.add(key)

    def _refresh(self, key: Tuple[str, str]) -> None:
        cl = self.claims[key]
        for f in self._facts.get(key, []):
            self.graph.remove_edge(key[0], key[1], norm_entity(f.object))
        facts: List[Fact] = []
        schema = self.resolver.schema.get(key[1], RelationSchema(key[1], False))
        if schema.functional:
            r = self.resolver.resolve(cl)
            if r.value is not None:
                sup = [c for c in cl if norm_entity(c.object) == norm_entity(r.value) and c.polarity > 0]
                facts.append(Fact(cl[0].subject, key[1], r.value, r.confidence, sorted(set(r.supporters)),
                                  min(c.ts for c in sup), max(c.ts for c in sup), len(set(r.supporters)), r.contested,
                                  len(set(r.supporters)) >= self.min_sources or any(c.trust >= Trust.HIGH for c in sup),
                                  {k: v for k, v in r.posterior.items() if k != r.value}))
        else:
            by: Dict[str, List[Claim]] = defaultdict(list)
            for c in cl:
                if c.polarity > 0:
                    by[norm_entity(c.object)].append(c)
            for v, cs in by.items():
                srcs = sorted({c.source for c in cs})
                facts.append(Fact(cs[0].subject, key[1], cs[0].object, 1 - 0.5 ** len(srcs), srcs,
                                  min(c.ts for c in cs), max(c.ts for c in cs), len(srcs), False, len(srcs) >= self.min_sources))
        self._facts[key] = facts
        for f in facts:
            self.graph.add_edge(f.subject, f.relation, f.object, f.confidence)

    def flush(self) -> None:
        for key in list(self._dirty):
            self._refresh(key)
        self._dirty.clear()

    def get(self, subject: str, relation: str) -> Optional[Fact]:
        key = (norm_entity(subject), relation)
        if key in self._dirty:
            self._refresh(key)
            self._dirty.discard(key)
        fs = self._facts.get(key, [])
        return max(fs, key=lambda f: f.confidence) if fs else None

    def facts(self) -> List[Fact]:
        self.flush()
        return [f for fs in self._facts.values() for f in fs]

    def contradictions(self) -> List[Contradiction]:
        self.flush()
        out = []
        for key, fs in self._facts.items():
            for f in fs:
                if f.contested:
                    out.append(Contradiction(f.subject, f.relation, f.object, {f.object: f.confidence, **f.alternatives}, list(self.claims[key])))
        return out

    def estimate_reliability(self, iters: int = 3, prior_strength: float = 3.0) -> Dict[str, float]:
        """EM-style truth discovery: rho_s = (m rho0_s + sum gamma*agree) / (m + sum gamma) over each source's latest
        claims on functional keys, against the current resolution (gamma discounts claims older than the key's newest
        claim). The Beta prior is centred on the source's trust-level prior rho0_s (1/K for UNVERIFIED) with strength
        m, so a source with little evidence keeps its trust-level weight; an anonymous one-off source stays ~uninformative."""
        prior: Dict[str, float] = {}
        for cl in self.claims.values():
            for c in cl:
                if c.source not in prior:
                    t = Trust(c.trust)
                    prior[c.source] = 1.0 / self.resolver.K if t == Trust.UNVERIFIED else DEFAULT_RELIABILITY[t]
        m = prior_strength
        self.resolver.reliability = {}
        for _ in range(iters):
            agree: Dict[str, float] = defaultdict(float)
            tot: Dict[str, float] = defaultdict(float)
            for key, cl in self.claims.items():
                schema = self.resolver.schema.get(key[1], RelationSchema(key[1], False))
                if not schema.functional or not cl:
                    continue
                r = self.resolver.resolve(cl)
                if r.value is None:
                    continue
                last = ConflictResolver.latest_per_source(cl)
                t_ref = max(c.ts for c in last.values())
                for c in last.values():
                    if c.polarity < 0:
                        continue
                    g = 1.0 if math.isinf(schema.half_life) else 2.0 ** (-(t_ref - c.ts) / schema.half_life)
                    tot[c.source] += g
                    agree[c.source] += g * (norm_entity(c.object) == norm_entity(r.value))
            self.resolver.reliability = {s: (m * prior[s] + agree[s]) / (m + tot[s]) for s in tot}
        self._dirty.update(self.claims.keys())
        return dict(self.resolver.reliability)


class KnowledgeGraph:
    """Directed labelled multigraph over normalised entity names with confidence-weighted edges."""

    def __init__(self) -> None:
        self.out: Dict[str, Dict[Tuple[str, str], float]] = defaultdict(dict)
        self.inc: Dict[str, Dict[Tuple[str, str], float]] = defaultdict(dict)
        self.names: Dict[str, str] = {}

    def add_edge(self, s: str, rel: str, o: str, conf: float = 1.0) -> None:
        ns, no = norm_entity(s), norm_entity(o)
        self.names.setdefault(ns, s)
        self.names.setdefault(no, o)
        self.out[ns][(rel, no)] = conf
        self.inc[no][(rel, ns)] = conf

    def remove_edge(self, s: str, rel: str, o: str) -> None:
        ns, no = norm_entity(s), norm_entity(o)
        self.out.get(ns, {}).pop((rel, no), None)
        self.inc.get(no, {}).pop((rel, ns), None)

    def has_entity(self, e: str) -> bool:
        return norm_entity(e) in self.names

    def follow(self, start: str, relations: List[str]) -> Optional[Tuple[str, float, str]]:
        """Follow a relation chain greedily (highest-confidence edge per hop). Returns (answer, path confidence =
        product of edge confidences, explanation) or None if the chain breaks."""
        cur, conf = norm_entity(start), 1.0
        expl = [self.names.get(cur, start)]
        for rel in relations:
            cands = [(o, c) for (r, o), c in self.out.get(cur, {}).items() if r == rel]
            if not cands:
                return None
            cur, c = max(cands, key=lambda x: x[1])
            conf *= c
            expl.append(f"--{rel}({c:.2f})--> {self.names[cur]}")
        return self.names[cur], conf, " ".join(expl)

    def paths(self, a: str, b: str, max_hops: int = 3, limit: int = 5) -> List[Tuple[float, str]]:
        """All simple paths a -> b (edges traversed in either direction) up to max_hops, ranked by confidence product,
        each with a human-readable explanation."""
        na, nb = norm_entity(a), norm_entity(b)
        out: List[Tuple[float, str]] = []
        q = deque([(na, 1.0, [self.names.get(na, a)], {na})])
        while q:
            node, conf, expl, seen = q.popleft()
            if node == nb and len(expl) > 1:
                out.append((conf, " ".join(expl)))
                continue
            if (len(expl) - 1) // 2 >= max_hops:
                continue
            nbrs = [(o, f"--{r}({c:.2f})-->", c) for (r, o), c in self.out.get(node, {}).items()]
            nbrs += [(s, f"<--{r}({c:.2f})--", c) for (r, s), c in self.inc.get(node, {}).items()]
            for nxt, lab, c in nbrs:
                if nxt not in seen:
                    q.append((nxt, conf * c, expl + [lab, self.names[nxt]], seen | {nxt}))
        return sorted(out, key=lambda x: -x[0])[:limit]
