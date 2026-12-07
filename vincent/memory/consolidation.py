"""Episodic -> semantic consolidation with programmatic triple extraction from templated text.

Extraction: each sentence is full-matched against regex templates ``(pattern, relation, polarity, swap)`` whose
entity slots match runs of capitalised words. Full matching (not search) keeps precision high: "X visited Y" never
fires the lives_in template. Unknown paraphrases are simply not extracted (measured as extraction recall).

Consolidation of an episode: extract claims -> attach the episode's provenance -> route through the WriteGuard
(UNVERIFIED -> quarantine) -> SemanticMemory.add_claim (which merges same-source duplicates by count/recency) ->
mark the episode consolidated (eligible for forgetting once its retrievability decays). Quarantined claims are
released when corroborated by trusted claims.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional, Tuple

from .knowledge import SemanticMemory
from .records import Claim, Episode
from .store import EpisodicMemory, WriteGuard
from .text import split_sentences

E = r"(?P<{}>[A-Z][\w'\-]*(?: [A-Z][\w'\-]*)*)"

#: (template with {s}/{o}, relation, polarity)
TEMPLATES: List[Tuple[str, str, int]] = [
    ("{s} (?:now |currently )?lives in {o}", "lives_in", 1),
    ("{s} (?:has )?moved to {o}", "lives_in", 1),
    ("{s} relocated to {o}", "lives_in", 1),
    ("{s} resides in {o}", "lives_in", 1),
    ("{s} has settled in {o}", "lives_in", 1),
    ("{s} no longer lives in {o}", "lives_in", -1),
    ("{s} moved away from {o}", "lives_in", -1),
    ("{s} (?:now |currently )?works (?:for|at) {o}", "works_for", 1),
    ("{s} joined {o}", "works_for", 1),
    ("{s} is employed by {o}", "works_for", 1),
    ("{o} hired {s}", "works_for", 1),
    ("{s} left {o}", "works_for", -1),
    ("{s} no longer works (?:for|at) {o}", "works_for", -1),
    ("{s} is headquartered in {o}", "headquartered_in", 1),
    ("{s} has its headquarters in {o}", "headquartered_in", 1),
    ("{s} moved its headquarters to {o}", "headquartered_in", 1),
    ("{s} is (?:located|situated) in {o}", "located_in", 1),
    ("{s} is a city in {o}", "located_in", 1),
    ("{s} was born in {o}", "born_in", 1),
    ("{s} visited {o}(?: last \\w+)?", "visited", 1),
    ("{s} met {o}(?: at .*)?", "knows", 1),
]


class TripleExtractor:
    def __init__(self, templates: Optional[List[Tuple[str, str, int]]] = None):
        self.rx = [(re.compile(t.format(s=E.format("s"), o=E.format("o")) + r"\s*[.!]?"), rel, pol) for t, rel, pol in (templates or TEMPLATES)]

    def extract(self, text: str) -> List[Tuple[str, str, str, int]]:
        out = []
        for sent in split_sentences(text):
            for rx, rel, pol in self.rx:
                m = rx.fullmatch(sent.strip())
                if m:
                    out.append((m.group("s"), rel, m.group("o"), pol))
                    break
        return out


@dataclass
class ConsolidationReport:
    episodes: int = 0
    claims: int = 0
    quarantined: int = 0
    released: int = 0


class Consolidator:
    def __init__(self, episodic: EpisodicMemory, semantic: SemanticMemory, guard: WriteGuard, extractor: Optional[TripleExtractor] = None):
        self.ep, self.sem, self.guard = episodic, semantic, guard
        self.extractor = extractor or TripleExtractor()

    def claims_from(self, e: Episode) -> List[Claim]:
        p = e.provenance
        return [Claim(s, r, o, p.source, p.trust, e.ts, e.id, pol) for s, r, o, pol in self.extractor.extract(e.text)]

    def run(self) -> ConsolidationReport:
        rep = ConsolidationReport()
        for e in sorted((e for e in self.ep.episodes.values() if not e.consolidated), key=lambda e: e.ts):
            rep.episodes += 1
            for c in self.claims_from(e):
                if self.guard.route_claim(c) == "accept":
                    self.sem.add_claim(c)
                    rep.claims += 1
                else:
                    self.guard.hold(c)
                    rep.quarantined += 1
            e.consolidated = True
        if self.guard.quarantine:
            released = self.guard.release(c for cl in self.sem.claims.values() for c in cl)
            for c in released:
                self.sem.add_claim(c)
            rep.released = len(released)
        self.sem.flush()
        return rep
