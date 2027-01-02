"""Trainable process (PRM) and outcome (ORM) reward models + automatic labelling from exact verifiers.

Labels
------
* ORM: y(x, tau) = 1[verifier says the complete trajectory tau is correct].
* PRM (Math-Shepherd, Wang et al. 2024): for prefix s_{<=t} draw M policy completions; soft label
  y_t = (1/M) sum_j 1[completion_j correct]  (Monte-Carlo estimate of the value V^pi(s_{<=t})),
  hard label y_t = 1[any completion correct]. Terminal prefixes are labelled by the verifier directly.

Model: f_theta(text) = w2 . relu(W1 . phi(text)) + b with phi = mean of hashed embeddings of model-agnostic text
features (char n-grams, '|'/';'-chunk tokens, number-token pairs/triples of the final segment). Objective (soft BCE):
  L(theta) = - sum_i w_i [ y_i log sigma(f(x_i)) + (1 - y_i) log(1 - sigma(f(x_i))) ] + lambda ||theta||^2.
For a PRM the trajectory score is aggregated over steps: 'last' = p_T, 'min' = min_t p_t, 'prod' = prod_t p_t.
"""
from __future__ import annotations

import itertools
import random
import re
import zlib
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from .core import Steps

_NUM = re.compile(r"-?\d+")


def features(text: str, ns: Sequence[int] = (1, 2, 3, 4)) -> List[str]:
    f = []
    for n in ns:
        f += [f"c{n}:{text[i:i + n]}" for i in range(max(0, len(text) - n + 1))]
    segs = text.split("|")
    for si, seg in enumerate(reversed(segs)):
        chunks = [c for c in re.split(r"[;:]", seg) if c]
        f += [f"s{si}k:{c}" for c in chunks]
        if chunks:
            f.append(f"s{si}last:{chunks[-1]}")
    toks = _NUM.findall(segs[-1])
    f += [f"p:{a},{b}" for a, b in itertools.combinations(toks, 2)]
    f += [f"t:{a},{b},{c}" for a, b, c in itertools.combinations(toks, 3)]
    return f


class HashedMLPScorer:
    """Text -> probability. Hashed embedding bag (mean) -> ReLU MLP -> logit. CPU-trivial; deterministic."""

    def __init__(self, dim: int = 1 << 16, hidden: int = 64, seed: int = 0):
        torch.manual_seed(seed)
        self.dim, self.seed = dim, seed
        self.emb = nn.EmbeddingBag(dim, hidden, mode="mean")
        nn.init.normal_(self.emb.weight, std=0.1)
        self.head = nn.Sequential(nn.ReLU(), nn.Linear(hidden, 1))

    def _batch(self, texts: Sequence[str]) -> Tuple[torch.Tensor, torch.Tensor]:
        idx, off = [], []
        for t in texts:
            off.append(len(idx))
            idx += [zlib.crc32(x.encode()) % self.dim for x in features(t)] or [0]
        return torch.tensor(idx, dtype=torch.long), torch.tensor(off, dtype=torch.long)

    def logits(self, texts: Sequence[str]) -> torch.Tensor:
        i, o = self._batch(texts)
        return self.head(self.emb(i, o)).squeeze(-1)

    def fit(self, texts: Sequence[str], y: Sequence[float], w: Optional[Sequence[float]] = None, epochs: int = 30,
            lr: float = 3e-3, bs: int = 128, l2: float = 1e-5) -> List[float]:
        params = list(self.emb.parameters()) + list(self.head.parameters())
        opt = torch.optim.Adam(params, lr=lr, weight_decay=l2)
        yt = torch.tensor(list(y), dtype=torch.float32)
        wt = torch.tensor(list(w), dtype=torch.float32) if w is not None else torch.ones(len(yt))
        rng = random.Random(self.seed)
        order = list(range(len(texts)))
        hist = []
        for _ in range(epochs):
            rng.shuffle(order)
            tot = 0.0
            for s in range(0, len(order), bs):
                b = order[s:s + bs]
                lo = self.logits([texts[i] for i in b])
                loss = (nn.functional.binary_cross_entropy_with_logits(lo, yt[b], reduction="none") * wt[b]).sum() / wt[b].sum()
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += float(loss) * len(b)
            hist.append(tot / max(1, len(order)))
        return hist

    @torch.no_grad()
    def predict(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros(0)
        return torch.sigmoid(self.logits(texts)).numpy()


class RewardModel:
    """PRM or ORM wrapper usable directly as a `ValueFn`: (problem, [steps]) -> [score]. Caches by rendered text."""

    def __init__(self, domain: Any, scorer: Optional[HashedMLPScorer] = None, agg: str = "last"):
        self.domain, self.scorer, self.agg = domain, scorer or HashedMLPScorer(), agg
        self.cache: Dict[str, float] = {}

    def _p(self, texts: List[str]) -> List[float]:
        miss = [t for t in dict.fromkeys(texts) if t not in self.cache]
        for t, v in zip(miss, self.scorer.predict(miss)):
            self.cache[t] = float(v)
        return [self.cache[t] for t in texts]

    def __call__(self, problem: Any, cands: Sequence[Steps]) -> List[float]:
        if self.agg == "last":
            return self._p([self.domain.render(problem, s) for s in cands])
        out = []
        for s in cands:
            ps = self._p([self.domain.render(problem, s[:i + 1]) for i in range(len(s))]) or [1.0]
            out.append(min(ps) if self.agg == "min" else float(np.prod(ps)))
        return out

    def fit(self, examples: Sequence[Tuple[Any, Steps, float]], balance: bool = True, **kw) -> List[float]:
        texts = [self.domain.render(p, s) for p, s, _ in examples]
        y = [float(l) for _, _, l in examples]
        pos = sum(y) / max(1, len(y))
        w = [(0.5 / max(pos, 1e-3)) * l + (0.5 / max(1 - pos, 1e-3)) * (1 - l) for l in y] if balance else None
        self.cache.clear()
        return self.scorer.fit(texts, y, w, **kw)


def _roll(gen: Any, domain: Any, problem: Any, prefix: Steps, rng: random.Random, max_len: int = 32) -> Steps:
    s = prefix
    while not domain.is_terminal(problem, s) and len(s) < max_len:
        p = gen.propose(problem, s, 1, rng)
        if not p:
            break
        s = s + (p[0].text,)
    return s


def outcome_examples(domain: Any, gen: Any, correct: Callable[[Any, Steps], bool], problems: Sequence[Any],
                     n_traj: int, seed: int = 0) -> List[Tuple[Any, Steps, float]]:
    rng = random.Random(seed)
    out = []
    for p in problems:
        for _ in range(n_traj):
            s = _roll(gen, domain, p, (), rng)
            out.append((p, s, float(correct(p, s))))
    return out


def math_shepherd_examples(domain: Any, gen: Any, correct: Callable[[Any, Steps], bool], problems: Sequence[Any],
                           n_traj: int = 2, n_roll: int = 4, seed: int = 0, hard: bool = False
                           ) -> Tuple[List[Tuple[Any, Steps, float]], int]:
    """Step labels by MC completion. Returns (examples, policy step-generations spent on labelling)."""
    rng = random.Random(seed)
    cache: Dict[Any, float] = {}
    out, cost = [], 0
    for p in problems:
        for _ in range(n_traj):
            traj = _roll(gen, domain, p, (), rng)
            cost += len(traj)
            for t in range(1, len(traj) + 1):
                pre = traj[:t]
                key = (str(p), domain.key(p, pre))
                if key not in cache:
                    if domain.is_terminal(p, pre):
                        cache[key] = float(correct(p, pre))
                    else:
                        rs = [_roll(gen, domain, p, pre, rng) for _ in range(n_roll)]
                        cost += sum(len(r) - len(pre) for r in rs)
                        cache[key] = float(np.mean([correct(p, r) for r in rs]))
                v = cache[key]
                out.append((p, pre, float(v > 0) if hard else v))
    return out, cost


def auc(scores: Sequence[float], labels: Sequence[float]) -> float:
    """ROC-AUC (Mann-Whitney, ties = 1/2) for binary labels (label > 0.5 is positive)."""
    pos = [s for s, l in zip(scores, labels) if l > 0.5]
    neg = [s for s, l in zip(scores, labels) if l <= 0.5]
    if not pos or not neg:
        return float("nan")
    a = np.asarray(pos)[:, None]
    b = np.asarray(neg)[None, :]
    return float(((a > b).sum() + 0.5 * (a == b).sum()) / (a.size * b.size))
