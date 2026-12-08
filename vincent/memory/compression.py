r"""Extractive context compression to a token budget.

Each sentence i gets relevance r_i = BM25(q, s_i) over the context's own sentences (a mini-corpus, so IDF reflects
what is distinctive *within this context*) + w_ent * (#query entities mentioned) + w_rec * recency rank in [0, 1].
Selection is greedy on marginal utility per token (the classic 1 - 1/e-style approximation for budgeted
max-coverage):  u_i = (r_i - lambda * max_{j selected} Jaccard(s_i, s_j)) / len_i^alpha, subject to
sum len <= budget. Selected sentences are emitted in original order. Baselines: head truncation and random selection.

Answer retention at ratio rho = budget / original tokens is P[gold answer string survives compression].

Query-aware safety (``protect=True``, the default): a sentence is *protected* and always kept, even if that
exceeds the budget (``Compressed.over_budget``), when it mentions a query entity, contains a number that
appears in the query, or contains a discriminative query term (stemmed; present in at most
``protect_df`` of the context's sentences, so generic words do not pin everything). Greedy selection
then fills the remaining budget. A kept sentence that opens with an anaphor ("It", "Its", "They", "This",
...) always brings its preceding sentence (its likely antecedent), for protected and greedy picks alike, so
a fact is never re-attributed to the wrong entity by a dangling pronoun. Redundancy is maintained incrementally (O(n) per pick, not O(n*k)).
"""
from __future__ import annotations

import random
import re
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
    protected: List[int] = None
    over_budget: bool = False

    @property
    def ratio(self) -> float:
        return self.tokens / max(self.original_tokens, 1)


_NUMBER = re.compile(r"(?<![\w.])-?\d+(?:[.,]\d+)*(?![\w])")


def _numbers(text: str) -> set:
    return {m.group(0).replace(",", "") for m in _NUMBER.finditer(text)}


_ANAPHOR = re.compile(r"^\W*(?:[A-Z][a-z]+ (?:that|this) \w+,? )?(?:it|its|they|their|them|this|these|that|those|he|she|his|her)\b",
                      re.IGNORECASE)


def needs_antecedent(sentence: str) -> bool:
    return bool(_ANAPHOR.match(sentence))


def protected_sentences(query: str, sentences: Sequence[str], protect_df: float = 0.25) -> List[int]:
    """Indices of sentences that must survive compression (see module docstring)."""
    ents = [e.lower() for e in entity_mentions(query)]
    nums = _numbers(query)
    toks = [set(tokenize(s)) for s in sentences]
    qterms = set(tokenize(query))
    limit = max(1, int(protect_df * len(sentences)))
    rare = {t for t in qterms if 0 < sum(t in ts for ts in toks) <= limit}
    out = []
    for i, s in enumerate(sentences):
        low = s.lower()
        if (any(e in low for e in ents) or (nums and nums & _numbers(s)) or (rare & toks[i])):
            out.append(i)
    return out


def compress(query: str, sentences: Sequence[str], budget: int, w_ent: float = 1.0, w_rec: float = 0.5,
             redundancy: float = 2.0, alpha: float = 0.5, protect: bool = True, protect_df: float = 0.25) -> Compressed:
    lens = [count_tokens(s) for s in sentences]
    total = sum(lens)
    if total <= budget:
        return Compressed(" ".join(sentences), list(range(len(sentences))), total, total, [], False)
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
    red = [0.0] * n                    # max Jaccard similarity to any chosen sentence, kept incrementally
    remaining = set(range(n))

    def take(j: int) -> None:
        nonlocal used
        chosen.append(j)
        used += lens[j]
        remaining.discard(j)
        tj = toks[j]
        for i in remaining:
            ti = toks[i]
            if ti and tj:
                inter = len(ti & tj)
                if inter:
                    sim = inter / len(ti | tj)
                    if sim > red[i]:
                        red[i] = sim

    ante = [protect and i > 0 and needs_antecedent(sentences[i]) for i in range(n)]

    def unit(i: int) -> List[int]:
        """Sentence i plus the chain of antecedents it needs that are not yet chosen."""
        out = [i]
        while ante[out[-1]] and out[-1] - 1 in remaining:
            out.append(out[-1] - 1)
        return out

    pinned = protected_sentences(query, sentences, protect_df) if protect else []
    for j in pinned:
        for k in unit(j):
            if k in remaining:
                take(k)
    while remaining:
        best, bu, best_unit = None, 0.0, None
        for i in remaining:
            u_idx = unit(i) if ante[i] else (i,)
            cost = sum(lens[k] for k in u_idx)
            if used + cost > budget:
                continue
            u = (base[i] - redundancy * red[i]) / max(cost, 1) ** alpha
            if best is None or u > bu:
                best, bu, best_unit = i, u, u_idx
        if best is None or bu <= 0:
            break
        for k in best_unit:
            take(k)
    chosen.sort()
    return Compressed(" ".join(sentences[i] for i in chosen), chosen, used, total, sorted(set(pinned)), used > budget)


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
