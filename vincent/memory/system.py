"""MemorySystem: the hierarchical facade (working -> episodic -> semantic, + procedural and knowledge graph).

Promotion rules
  * working -> episodic: when the working buffer (FIFO, ``working_size`` items) overflows, or on ``flush``;
    importance = 0.8 if the text yields extractable triples else 0.3 (sets initial forgetting-curve stability).
  * episodic -> semantic: ``consolidate`` extracts claims; a resolved fact is *established* when supported by
    >= 2 distinct sources or one source of trust >= HIGH (otherwise it is answerable but flagged tentative).
  * forgetting: consolidated or unimportant episodes whose retrievability fell below r_min are archived.
Question answering parses a question into (subject, relation path) with templates, follows the path in the
knowledge graph (multi-hop, with a path explanation), and falls back to retrieval + on-the-fly conflict resolution.
"""
from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .compression import Compressed, compress
from .consolidation import ConsolidationReport, Consolidator, TripleExtractor
from .knowledge import DEFAULT_SCHEMA, ConflictResolver, RelationSchema, SemanticMemory
from .procedural import ProceduralMemory
from .records import Claim, Episode, Provenance
from .retrieval import AdaptiveRetriever, RetrievalDecision
from .store import (EpisodicMemory, WriteGuard, load_jsonl, load_sqlite, save_jsonl, save_sqlite)
from .text import norm_entity, split_sentences

#: question template -> relation path (domain-specific; in production an LLM/semantic parser fills this role)
QUESTION_TEMPLATES: List[Tuple[str, List[str]]] = [
    (r"In which country is (?P<s>.+?)'s employer headquartered\?", ["works_for", "headquartered_in", "located_in"]),
    (r"In which city is (?P<s>.+?)'s employer headquartered\?", ["works_for", "headquartered_in"]),
    (r"In which country does (?P<s>.+?) live\?", ["lives_in", "located_in"]),
    (r"Where does (?P<s>.+?) live\?", ["lives_in"]),
    (r"Who does (?P<s>.+?) work for\?", ["works_for"]),
    (r"Where is (?P<s>.+?) headquartered\?", ["headquartered_in"]),
    (r"In which country is (?P<s>.+?)\?", ["located_in"]),
    (r"Where was (?P<s>.+?) born\?", ["born_in"]),
]
_QRX = [(re.compile(p), rels) for p, rels in QUESTION_TEMPLATES]
REL_PHRASE = {"lives_in": "lives in", "works_for": "works for", "headquartered_in": "headquartered in",
              "located_in": "located in", "born_in": "born in"}


def parse_question(q: str) -> Optional[Tuple[str, List[str]]]:
    for rx, rels in _QRX:
        m = rx.fullmatch(q.strip())
        if m:
            return m.group("s"), rels
    return None


@dataclass
class Answer:
    value: Optional[str]
    confidence: float
    explanation: str = ""
    contested: bool = False
    tentative: bool = False


@dataclass
class MemoryConfig:
    working_size: int = 16
    dim: int = 256
    policy: str = "evidence"
    domain_size: int = 20
    corroborate_k: int = 1
    forget_r_min: float = 0.05
    reliability: Dict[str, float] = field(default_factory=dict)
    mutable_half_life_days: float = 180.0     # evidence half-life of lives_in / works_for (see knowledge.py)


class MemorySystem:
    def __init__(self, config: Optional[MemoryConfig] = None):
        self.cfg = config or MemoryConfig()
        self.guard = WriteGuard(corroborate_k=self.cfg.corroborate_k)
        self.working: deque = deque()
        self.episodic = EpisodicMemory(dim=self.cfg.dim)
        schema = dict(DEFAULT_SCHEMA)
        for rel in ("lives_in", "works_for"):
            schema[rel] = RelationSchema(rel, True, self.cfg.mutable_half_life_days * 86400.0)
        self.semantic = SemanticMemory(ConflictResolver(self.cfg.policy, schema, self.cfg.reliability, self.cfg.domain_size))
        self.procedural = ProceduralMemory(self.guard)
        self.extractor = TripleExtractor()
        self.consolidator = Consolidator(self.episodic, self.semantic, self.guard, self.extractor)
        self.adaptive = AdaptiveRetriever(self.episodic.index, entity_known=self._entity_known)
        self._entities: set = set()

    @property
    def graph(self):
        return self.semantic.graph

    def _entity_known(self, e: str) -> bool:
        return e in self._entities

    # ---------------------------------------------------------------- writes
    def observe(self, text: str, prov: Provenance, meta: Optional[Dict[str, Any]] = None) -> bool:
        """Write to the working tier. Returns False if the write was quarantined (raises if provenance missing)."""
        if self.guard.route_text(text, prov) != "accept":
            return False
        self.working.append((text, prov, meta))
        while len(self.working) > self.cfg.working_size:
            self._promote(*self.working.popleft())
        return True

    def _promote(self, text: str, prov: Provenance, meta: Optional[Dict[str, Any]]) -> Tuple[str, bool]:
        triples = self.extractor.extract(text)
        for s, _, o, _ in triples:
            self._entities.update((norm_entity(s), norm_entity(o)))
        return self.episodic.add(text, prov, meta, importance=0.8 if triples else 0.3)

    def flush(self) -> None:
        while self.working:
            self._promote(*self.working.popleft())

    def consolidate(self, now: Optional[float] = None) -> ConsolidationReport:
        self.flush()
        rep = self.consolidator.run()
        if now is not None:
            self.episodic.forget(now, self.cfg.forget_r_min)
        return rep

    # ---------------------------------------------------------------- reads
    def retrieve(self, query: str) -> Tuple[RetrievalDecision, List[Episode]]:
        d, hits = self.adaptive.retrieve(query)
        return d, [self.episodic.episodes[self.episodic.idx2id[h.idx]] for h in hits if self.episodic.idx2id[h.idx] in self.episodic.episodes]

    def answer(self, question: str) -> Answer:
        """Semantic/graph path: parse -> follow relations in the KG (confidence = product of edge posteriors)."""
        parsed = parse_question(question)
        if parsed is None:
            return Answer(None, 0.0, "unparsed question")
        subj, rels = parsed
        self.semantic.flush()
        res = self.graph.follow(subj, rels)
        if res is None:
            return Answer(None, 0.0, "no path in knowledge graph")
        val, conf, expl = res
        contested, tentative, cur = False, False, subj
        for r in rels:
            f = self.semantic.get(cur, r)
            if f is None:
                break
            contested |= f.contested
            tentative |= not f.established
            cur = f.object
        return Answer(val, conf, expl, contested, tentative)

    def answer_rag(self, question: str, k: int = 10) -> Answer:
        """Retrieval path: per hop, retrieve k episodes for "subject relation", extract claims about the subject and
        resolve them with the conflict resolver (no consolidated state used)."""
        parsed = parse_question(question)
        if parsed is None:
            return Answer(None, 0.0, "unparsed question")
        cur, rels = parsed
        conf, expl = 1.0, [cur]
        for r in rels:
            claims: List[Claim] = []
            for e, _ in self.episodic.search(f"{cur} {REL_PHRASE.get(r, r.replace('_', ' '))}", k):
                claims += [c for c in self.consolidator.claims_from(e) if c.relation == r and norm_entity(c.subject) == norm_entity(cur)
                           and self.guard.route_claim(c) == "accept"]
            res = self.semantic.resolver.resolve(claims)
            if res.value is None:
                return Answer(None, 0.0, " ".join(expl) + f" --{r}--> ?")
            conf *= res.confidence
            cur = res.value
            expl.append(f"--{r}({res.confidence:.2f})--> {cur}")
        return Answer(cur, conf, " ".join(expl))

    def build_context(self, query: str, budget_tokens: int) -> Compressed:
        _, eps = self.retrieve(query)
        sents = [s for e in sorted(eps, key=lambda e: e.ts) for s in split_sentences(e.text)]
        return compress(query, sents, budget_tokens)

    # ---------------------------------------------------------------- persistence
    def records(self) -> List[Tuple[str, Dict[str, Any]]]:
        self.flush()
        out = [("episode", e.to_dict()) for e in self.episodic.episodes.values()]
        out += [("claim", c.to_dict()) for cl in self.semantic.claims.values() for c in cl]
        out += [("procedure", p.to_dict()) for p in self.procedural.procs.values()]
        return out

    def save(self, path: Path, fmt: str = "jsonl") -> Optional[str]:
        if fmt == "jsonl":
            return save_jsonl(Path(path), self.records())
        save_sqlite(Path(path), self.records())
        return None

    @classmethod
    def load(cls, path: Path, fmt: str = "jsonl", config: Optional[MemoryConfig] = None) -> "MemorySystem":
        """Rebuild from a verified file (raises ValueError if the integrity check fails)."""
        m = cls(config)
        rows = load_jsonl(Path(path)) if fmt == "jsonl" else load_sqlite(Path(path))
        from .records import Procedure
        for kind, d in rows:
            if kind == "episode":
                e = Episode.from_dict(d)
                eid, _ = m._promote(e.text, e.provenance, e.meta)
                m.episodic.episodes[eid] = e
            elif kind == "claim":
                c = Claim.from_dict(d)
                m.semantic.claims[c.key].append(c)
                m.semantic._dirty.add(c.key)
            elif kind == "procedure":
                p = Procedure.from_dict(d)
                m.procedural.procs[p.id] = p
                m.procedural.index.add(f"{p.name} {p.description} {' '.join(p.tags)}")
                m.procedural.idx2id.append(p.id)
        m.semantic.flush()
        return m
