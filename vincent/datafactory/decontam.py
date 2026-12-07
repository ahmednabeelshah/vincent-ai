"""Benchmark decontamination: block any training record sharing an n-gram with an eval prompt/answer.

An eval item is indexed by its word n-grams (default n=8; for items shorter than n words the whole
normalized text is indexed as one gram). A training text is contaminated if any of its n-grams is in
the index (the GPT-3 / Llama decontamination criterion). Also exposes `overlap_report` for audits.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Set

from .dedupe import normalize


def _grams(text: str, n: int) -> Set[str]:
    w = normalize(text).split()
    if len(w) <= n:
        return {" ".join(w)} if w else set()
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


class Decontaminator:
    def __init__(self, n: int = 8):
        self.n = n
        self.index: Dict[str, str] = {}

    def add_eval_texts(self, items: Iterable[tuple]) -> int:
        """items: (eval_id, text). Returns number of grams indexed."""
        for eid, text in items:
            for g in _grams(text, self.n):
                self.index.setdefault(g, eid)
        return len(self.index)

    def add_tasks(self, tasks) -> None:
        self.add_eval_texts((t.id, t.prompt) for t in tasks)

    def contaminated(self, text: str) -> str:
        """Return the matching eval id, or ''."""
        for g in _grams(text, self.n):
            if g in self.index:
                return self.index[g]
        return ""

    def overlap_report(self, texts: Iterable[str]) -> Dict[str, float]:
        texts = list(texts)
        hits = sum(bool(self.contaminated(t)) for t in texts)
        return {"n": len(texts), "contaminated": hits, "rate": hits / max(1, len(texts))}
