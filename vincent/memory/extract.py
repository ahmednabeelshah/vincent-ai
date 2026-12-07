"""Programmatic triple extraction from templated text (ported from the backup branch; extraction part only).

Extraction: each sentence is full-matched against regex templates ``(pattern, relation, polarity)`` whose
entity slots match runs of capitalised words. Full matching (not search) keeps precision high: "X visited Y" never
fires the lives_in template. Unknown paraphrases are simply not extracted (measured as extraction recall).

Use: ``MemoryStore.write(text, prov, claims=extract_claims(text))``.
"""
from __future__ import annotations

import re
from typing import List, Optional, Tuple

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


_DEFAULT = TripleExtractor()


def extract_claims(text: str):
    """Triples ``(subject, relation, object, polarity)`` in the format ``MemoryStore.write(claims=...)`` expects."""
    return _DEFAULT.extract(text)
