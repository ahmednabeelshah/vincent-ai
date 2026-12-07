r"""Lexical, dense and hybrid retrieval plus an adaptive retrieval controller.

BM25 (Robertson & Zaragoza 2009), for query q and document d with term frequency f(t,d), length |d| and average
length avgdl over N live documents, df(t) documents containing t:

    idf(t)      = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))           (always > 0, Lucene variant)
    BM25(q, d)  = sum_{t in q} idf(t) * f(t,d) (k1 + 1) / (f(t,d) + k1 (1 - b + b |d| / avgdl))

Dense: signed feature-hashing embeddings (vincent.engine.embed.HashEmbedder), cosine = dot product of unit vectors.

Reciprocal Rank Fusion (Cormack et al. 2009) of rankings r_1..r_m:  RRF(d) = sum_j 1 / (k_rrf + rank_j(d)), k_rrf = 60.
RRF uses only ranks, so it needs no score calibration between BM25 (unbounded) and cosine ([-1, 1]).

The indexes are append-only with a tombstone mask so that forgetting (pruning) is O(1); df/avgdl are kept exact
under deletion. Scores are accumulated into a dense numpy array (one vectorised scatter per query term).
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from vincent.engine.embed import HashEmbedder

from .text import entity_mentions, norm_entity, tokenize


class BM25Index:
    """Incremental inverted index with Okapi BM25 scoring and O(1) deletion (tombstones)."""

    def __init__(self, k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        self._post_ids: Dict[str, List[int]] = {}
        self._post_tf: Dict[str, List[int]] = {}
        self._cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        self._df: Counter = Counter()
        self._len: List[int] = []
        self._alive: List[bool] = []
        self._terms: List[Tuple[str, ...]] = []
        self._total_len = 0
        self.n_alive = 0

    def __len__(self) -> int:
        return len(self._len)

    def add(self, text: str) -> int:
        """Index ``text``; returns its internal integer id."""
        toks = tokenize(text)
        idx = len(self._len)
        tf = Counter(toks)
        for t, c in tf.items():
            self._post_ids.setdefault(t, []).append(idx)
            self._post_tf.setdefault(t, []).append(c)
            self._df[t] += 1
            self._cache.pop(t, None)
        self._len.append(len(toks))
        self._alive.append(True)
        self._terms.append(tuple(tf))
        self._total_len += len(toks)
        self.n_alive += 1
        return idx

    def remove(self, idx: int) -> None:
        if not self._alive[idx]:
            return
        self._alive[idx] = False
        for t in self._terms[idx]:
            self._df[t] -= 1
        self._total_len -= self._len[idx]
        self.n_alive -= 1

    def idf(self, term: str) -> float:
        n, df = max(self.n_alive, 1), self._df.get(term, 0)
        return math.log(1.0 + (n - df + 0.5) / (df + 0.5))

    def _postings(self, t: str) -> Tuple[np.ndarray, np.ndarray]:
        c = self._cache.get(t)
        if c is None:
            c = (np.asarray(self._post_ids[t], np.int64), np.asarray(self._post_tf[t], np.float32))
            self._cache[t] = c
        return c

    def scores(self, query: str) -> np.ndarray:
        """Dense vector of BM25 scores for every internal id (tombstoned ids score 0)."""
        n = len(self._len)
        s = np.zeros(n, np.float32)
        if not n or not self.n_alive:
            return s
        avgdl = self._total_len / self.n_alive if self.n_alive else 1.0
        lens = np.asarray(self._len, np.float32) if n else np.zeros(0, np.float32)
        for t in set(tokenize(query)):
            if t not in self._post_ids:
                continue
            ids, tf = self._postings(t)
            denom = tf + self.k1 * (1 - self.b + self.b * lens[ids] / max(avgdl, 1e-9))
            s[ids] += self.idf(t) * tf * (self.k1 + 1) / denom
        if not all(self._alive):
            s[~np.asarray(self._alive)] = 0.0
        return s

    def coverage(self, query: str, idx: int) -> float:
        """IDF-weighted fraction of query terms present in document ``idx`` (in [0, 1])."""
        q = set(tokenize(query))
        if not q:
            return 0.0
        doc = set(self._terms[idx])
        w = {t: self.idf(t) for t in q}
        tot = sum(w.values())
        return sum(v for t, v in w.items() if t in doc) / tot if tot else 0.0

    def search(self, query: str, k: int = 10) -> List[Tuple[int, float]]:
        return _topk(self.scores(query), k)


class DenseIndex:
    """Hashed-embedding cosine index (amortised O(1) append, exact brute-force search by one matmul)."""

    def __init__(self, embedder: Optional[HashEmbedder] = None, dim: int = 256, dtype=np.float32):
        self.emb = embedder or HashEmbedder(dim)
        self.dim = self.emb.dim
        self._M = np.zeros((0, self.dim), dtype)
        self._n = 0
        self._alive = np.zeros(0, bool)

    def __len__(self) -> int:
        return self._n

    def add(self, text: str) -> int:
        v = self.emb.embed(text)
        if self._n >= len(self._M):
            cap = max(64, 2 * len(self._M))
            M = np.zeros((cap, self.dim), self._M.dtype)
            M[: self._n] = self._M[: self._n]
            a = np.zeros(cap, bool)
            a[: self._n] = self._alive[: self._n]
            self._M, self._alive = M, a
        self._M[self._n] = v
        self._alive[self._n] = True
        self._n += 1
        return self._n - 1

    def remove(self, idx: int) -> None:
        self._alive[idx] = False

    def scores(self, query: str) -> np.ndarray:
        if not self._n:
            return np.zeros(0, np.float32)
        s = (self._M[: self._n] @ self.emb.embed(query).astype(self._M.dtype)).astype(np.float32)
        s[~self._alive[: self._n]] = -1.0
        return s

    def search(self, query: str, k: int = 10) -> List[Tuple[int, float]]:
        return _topk(self.scores(query), k)

    @property
    def nbytes(self) -> int:
        return int(self._M.nbytes + self._alive.nbytes)


def _topk(s: np.ndarray, k: int) -> List[Tuple[int, float]]:
    if not len(s) or k <= 0:
        return []
    k = min(k, len(s))
    part = np.argpartition(-s, k - 1)[:k]
    order = part[np.argsort(-s[part], kind="stable")]
    return [(int(i), float(s[i])) for i in order]


def rrf(rankings: Sequence[Sequence[int]], k_rrf: float = 60.0, weights: Optional[Sequence[float]] = None) -> List[Tuple[int, float]]:
    """Reciprocal rank fusion: RRF(d) = sum_j w_j / (k_rrf + rank_j(d)), ranks starting at 1."""
    weights = weights or [1.0] * len(rankings)
    acc: Dict[int, float] = {}
    for w, r in zip(weights, rankings):
        for rank, d in enumerate(r, 1):
            acc[d] = acc.get(d, 0.0) + w / (k_rrf + rank)
    return sorted(acc.items(), key=lambda x: (-x[1], x[0]))


@dataclass
class Hit:
    idx: int
    score: float
    bm25: float = 0.0
    dense: float = 0.0
    bm25_rank: Optional[int] = None
    dense_rank: Optional[int] = None


class HybridRetriever:
    """BM25 + hashed-dense retrieval fused with RRF. ``mode`` in {"hybrid", "bm25", "dense"}."""

    def __init__(self, dim: int = 256, k1: float = 1.2, b: float = 0.75, k_rrf: float = 60.0, n_candidates: int = 50):
        self.bm25 = BM25Index(k1, b)
        self.dense = DenseIndex(dim=dim)
        self.k_rrf, self.n_candidates = k_rrf, n_candidates

    def __len__(self) -> int:
        return len(self.bm25)

    def add(self, text: str) -> int:
        i = self.bm25.add(text)
        j = self.dense.add(text)
        assert i == j
        return i

    def remove(self, idx: int) -> None:
        self.bm25.remove(idx)
        self.dense.remove(idx)

    def search(self, query: str, k: int = 10, mode: str = "hybrid", _scores: Optional[Tuple[np.ndarray, np.ndarray]] = None) -> List[Hit]:
        sb, sd = _scores if _scores is not None else (self.bm25.scores(query), self.dense.scores(query))
        if not len(sb):
            return []
        if mode == "bm25":
            return [Hit(i, s, bm25=s, dense=float(sd[i]), bm25_rank=r) for r, (i, s) in enumerate(_topk(sb, k), 1) if s > 0]
        if mode == "dense":
            return [Hit(i, s, bm25=float(sb[i]), dense=s, dense_rank=r) for r, (i, s) in enumerate(_topk(sd, k), 1) if s > -1.0]
        nc = max(self.n_candidates, k)
        rb = [i for i, s in _topk(sb, nc) if s > 0]
        rd = [i for i, s in _topk(sd, nc) if s > -1.0]      # tombstoned documents carry the sentinel score -1
        pos_b = {d: r for r, d in enumerate(rb, 1)}
        pos_d = {d: r for r, d in enumerate(rd, 1)}
        return [Hit(i, s, float(sb[i]), float(sd[i]), pos_b.get(i), pos_d.get(i)) for i, s in rrf([rb, rd], self.k_rrf)[:k]]


# --------------------------------------------------------------------------------------------------------------
# Adaptive retrieval
# --------------------------------------------------------------------------------------------------------------
_ARITH = re.compile(r"^\s*(?:what is|what's|compute|calculate|evaluate)?\s*[-+*/().\d\s^=x]+\??\s*$", re.I)
_CHAT = re.compile(r"^\s*(hi|hello|hey|thanks|thank you|good (morning|evening)|how are you)\b", re.I)
_PROC = re.compile(r"\b(how (do|can|should) (i|we|you)|how to|write (a|an) (function|program|script)|steps to|recipe for)\b", re.I)
_AGG = re.compile(r"\b(list (all|every)|all (the )?\w+ (who|that|which)|how many|which \w+ (all|both))\b", re.I)
_POSS = re.compile(r"[A-Z][a-z]+'s\s+[a-z]")


def classify_query(q: str, relation_cues: Iterable[str] = ("live", "work", "employ", "headquarter", "locat", "country", "city", "born")) -> str:
    """Rule-based query type: arithmetic | chitchat | procedural | aggregate | multihop | fact.

    multihop = a possessive chain ("X's employer") or >= 2 distinct relation cues ("country ... live")."""
    if _ARITH.match(q) and any(c.isdigit() for c in q):
        return "arithmetic"
    if _CHAT.match(q):
        return "chitchat"
    if _PROC.search(q):
        return "procedural"
    if _AGG.search(q):
        return "aggregate"
    low = q.lower()
    cues = {c for c in relation_cues if c in low}
    if _POSS.search(q) or len(cues) >= 2:
        return "multihop"
    return "fact"


@dataclass
class RetrievalDecision:
    retrieve: bool
    k: int
    qtype: str
    reason: str
    features: Dict[str, float] = field(default_factory=dict)


class AdaptiveRetriever:
    """Decides *whether* and *how much* to retrieve.

    Features of the query-memory similarity distribution (computed from one BM25 pass and one dense matmul):
      * ``cov``   = IDF-weighted query-term coverage of the top BM25 document (1 = every query term present);
      * ``z``     = (max cos - mean cos) / std cos over all live memories (how much the best match stands out);
      * ``ent``   = fraction of query entity mentions that are known entities (if an entity index is given).
    Decision: never retrieve for arithmetic/chitchat; if the query names entities and an entity index exists,
    retrieve iff all are known; otherwise retrieve iff cov >= cov_min or z >= z_min.
    Budget: k = #candidates whose BM25 score >= elbow * top score, clipped to [k_min, k_max] and multiplied by the
    expected hop count for multihop queries (k_max for aggregates)."""

    NO_MEMORY_TYPES = frozenset({"arithmetic", "chitchat"})

    def __init__(self, retriever: HybridRetriever, entity_known: Optional[Callable[[str], bool]] = None,
                 cov_min: float = 0.75, z_min: float = 6.0, elbow: float = 0.8, k_min: int = 2, k_max: int = 20):
        self.r, self.entity_known = retriever, entity_known
        self.cov_min, self.z_min, self.elbow, self.k_min, self.k_max = cov_min, z_min, elbow, k_min, k_max

    def features(self, query: str, sb: np.ndarray, sd: np.ndarray) -> Dict[str, float]:
        f: Dict[str, float] = {"cov": 0.0, "z": 0.0, "ent": -1.0, "top_bm25": 0.0, "n_close": 0.0}
        if len(sb) and sb.max() > 0:
            top = int(sb.argmax())
            f["cov"] = self.r.bm25.coverage(query, top)
            f["top_bm25"] = float(sb[top])
            f["n_close"] = float((sb >= self.elbow * sb[top]).sum())
        alive = sd[sd > -1.0] if len(sd) else sd
        if len(alive) > 1:
            f["z"] = float((alive.max() - alive.mean()) / (alive.std() + 1e-9))
        ents = entity_mentions(query)
        if self.entity_known is not None and ents:
            f["ent"] = sum(bool(self.entity_known(norm_entity(e))) for e in ents) / len(ents)
        return f

    def decide(self, query: str, _scores: Optional[Tuple[np.ndarray, np.ndarray]] = None) -> RetrievalDecision:
        qtype = classify_query(query)
        if qtype in self.NO_MEMORY_TYPES:
            return RetrievalDecision(False, 0, qtype, f"type={qtype} needs no memory")
        sb, sd = _scores if _scores is not None else (self.r.bm25.scores(query), self.r.dense.scores(query))
        f = self.features(query, sb, sd)
        if f["ent"] >= 0:
            ok, why = f["ent"] >= 1.0, f"entities known={f['ent']:.2f}"
        else:
            ok, why = f["cov"] >= self.cov_min or f["z"] >= self.z_min, f"cov={f['cov']:.2f} z={f['z']:.1f}"
        if not ok:
            return RetrievalDecision(False, 0, qtype, "low query-memory similarity: " + why, f)
        k = int(min(self.k_max, max(self.k_min, f["n_close"])))
        if qtype == "multihop":
            k = min(self.k_max, 2 * k)
        elif qtype == "aggregate":
            k = self.k_max
        return RetrievalDecision(True, k, qtype, why, f)

    def retrieve(self, query: str) -> Tuple[RetrievalDecision, List[Hit]]:
        sb, sd = self.r.bm25.scores(query), self.r.dense.scores(query)
        d = self.decide(query, (sb, sd))
        return d, (self.r.search(query, d.k, _scores=(sb, sd)) if d.retrieve else [])


def recall_at_k(ranked: Sequence[int], gold: Set[int], k: int) -> float:
    """1 if any gold id appears in the first k results (hit-rate form of recall@k used for single-answer QA)."""
    return float(any(i in gold for i in ranked[:k]))


def reciprocal_rank(ranked: Sequence[int], gold: Set[int]) -> float:
    for r, i in enumerate(ranked, 1):
        if i in gold:
            return 1.0 / r
    return 0.0
