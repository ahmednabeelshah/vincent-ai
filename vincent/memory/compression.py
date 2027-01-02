r"""Extractive context compression to a token budget.

Each sentence i gets relevance r_i = BM25(q, s_i) over the context's own sentences (a mini-corpus, so IDF reflects
what is distinctive *within this context*) + w_ent * (#query entities mentioned) + w_rec * recency rank in [0, 1].
Selection is greedy on marginal utility per token (the classic 1 - 1/e-style approximation for budgeted
max-coverage):  u_i = (r_i - lambda * max_{j selected} Jaccard(s_i, s_j)) / len_i^alpha, subject to
sum len <= budget. Selected sentences are emitted in original order. Baselines: head truncation and random selection.

Answer retention at ratio rho = budget / original tokens is P[gold answer string survives compression].
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List, Optional, Sequence

from .retrieval import BM25Index
from .text import count_tokens, entity_mentions, tokenize


@dataclass
class Compressed:
    text: str
    kept: List[int]
    tokens: int
    original_tokens: int

    @property
    def ratio(self) -> float:
        return self.tokens / max(self.original_tokens, 1)


def compress(query: str, sentences: Sequence[str], budget: int, w_ent: float = 1.0, w_rec: float = 0.5,
             redundancy: float = 2.0, alpha: float = 0.5) -> Compressed:
    lens = [count_tokens(s) for s in sentences]
    total = sum(lens)
    if total <= budget:
        return Compressed(" ".join(sentences), list(range(len(sentences))), total, total)
    idx = BM25Index()
    for s in sentences:
        idx.add(s)
    rel = idx.scores(query)
    ents = [e.lower() for e in entity_mentions(query)]
    n = len(sentences)
    toks = [set(tokenize(s)) for s in sentences]
    base = [float(rel[i]) + w_ent * sum(e in sentences[i].lower() for e in ents) + w_rec * i / max(n - 1, 1) for i in range(n)]
    chosen: List[int] = []
    used = 0
    remaining = set(range(n))
    while remaining:
        best, bu = None, 0.0
        for i in remaining:
            if used + lens[i] > budget:
                continue
            red = max((len(toks[i] & toks[j]) / max(len(toks[i] | toks[j]), 1) for j in chosen), default=0.0)
            u = (base[i] - redundancy * red) / max(lens[i], 1) ** alpha
            if best is None or u > bu:
                best, bu = i, u
        if best is None or bu <= 0:
            break
        chosen.append(best)
        used += lens[best]
        remaining.discard(best)
    chosen.sort()
    return Compressed(" ".join(sentences[i] for i in chosen), chosen, used, total)


def truncate_head(sentences: Sequence[str], budget: int) -> Compressed:
    total, used, kept = sum(count_tokens(s) for s in sentences), 0, []
    for i, s in enumerate(sentences):
        n = count_tokens(s)
        if used + n > budget:
            break
        kept.append(i)
        used += n
    return Compressed(" ".join(sentences[i] for i in kept), kept, used, total)


def random_select(sentences: Sequence[str], budget: int, seed: int = 0) -> Compressed:
    rng = random.Random(seed)
    order = list(range(len(sentences)))
    rng.shuffle(order)
    total, used, kept = sum(count_tokens(s) for s in sentences), 0, []
    for i in order:
        n = count_tokens(sentences[i])
        if used + n <= budget:
            kept.append(i)
            used += n
    kept.sort()
    return Compressed(" ".join(sentences[i] for i in kept), kept, used, total)


def answer_retained(c: Compressed, answer: str) -> bool:
    return answer.lower() in c.text.lower()
