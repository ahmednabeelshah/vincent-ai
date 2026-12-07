"""Knowledge graph over resolved facts for multi-hop questions (ported from the backup branch; new capability).

``MemoryStore.fact`` answers one (subject, relation) lookup. ``KnowledgeGraph`` chains them: ``follow`` walks a relation
path taking the highest-confidence edge per hop (path confidence = product of edge confidences, with a readable
explanation); ``paths`` enumerates simple paths between two entities. ``graph_from_store`` builds it from a consolidated
``MemoryStore`` (the integrated store is not modified).
"""
from __future__ import annotations

from collections import defaultdict, deque
from typing import Dict, List, Optional, Tuple

from .text import norm_entity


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



def graph_from_store(store) -> "KnowledgeGraph":
    """Build a graph from ``store.facts`` (call ``store.consolidate(now)`` first)."""
    g = KnowledgeGraph()
    for f in store.facts.values():
        g.add_edge(f.subject, f.relation, f.object, f.confidence)
    return g
