"""Conflict resolution: derive Facts from Claims by trust-weighted, recency-discounted Bayesian voting.

For each (subject, relation) key the latest claim per source is kept. Each source votes for its object with log-odds
weight log(r/(1-r)) where r = reliability (defaults by trust level, overridable), scaled by 0.5**(age/half_life).
Posterior over candidates = softmax of summed weights. A negation (polarity -1) subtracts weight from its object.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Dict, Iterable, List, Optional

from .records import DEFAULT_RELIABILITY, Claim, Fact, Trust
from .text import norm_entity


def resolve(claims: Iterable[Claim], now: float, half_life: Optional[float] = None, reliability: Optional[Dict[str, float]] = None,
            contested_below: float = 0.7, strategy: str = "bayes") -> List[Fact]:
    """strategy: 'bayes' (default), 'latest' (newest claim wins), 'majority' (unweighted source votes)."""
    groups: Dict[tuple, Dict[str, Claim]] = defaultdict(dict)
    for c in claims:
        k = c.key
        cur = groups[k].get(c.source)
        if cur is None or c.ts >= cur.ts:
            groups[k][c.source] = c
    facts = []
    for (subj, rel), by_src in groups.items():
        score: Dict[str, float] = defaultdict(float)
        sup: Dict[str, List[str]] = defaultdict(list)
        ts_all = [c.ts for c in by_src.values()]
        for src, c in by_src.items():
            if strategy == "latest":
                w = 1e-9 * c.ts + 1.0 if c.polarity > 0 else 0.0
            elif strategy == "majority":
                w = 1.0 * c.polarity
            else:
                r = (reliability or {}).get(src, DEFAULT_RELIABILITY[c.trust])
                r = min(max(r, 1e-3), 1 - 1e-3)
                w = math.log(r / (1 - r)) * c.polarity
                if half_life:
                    w *= 0.5 ** (max(now - c.ts, 0.0) / half_life)
            obj = norm_entity(c.object)
            score[obj] += w
            if c.polarity > 0:
                sup[obj].append(src)
        if not score:
            continue
        if strategy == "latest":
            best = max(score, key=score.get)
            post = {o: (1.0 if o == best else 0.0) for o in score}
        else:
            m = max(score.values())
            ex = {o: math.exp(s - m) for o, s in score.items()}
            z = sum(ex.values()) + (math.exp(-m) if m > 0 else 0.0)  # implicit "none of these" candidate with score 0
            post = {o: v / z for o, v in ex.items()}
            best = max(post, key=post.get)
        if strategy != "latest" and score[best] <= 0:
            continue
        facts.append(Fact(subj, rel, best, post[best], sorted(sup[best]), min(ts_all), max(ts_all), support=len(sup[best]),
                          contested=post[best] < contested_below and len(score) > 1, alternatives={o: p for o, p in post.items() if o != best}))
    return facts
