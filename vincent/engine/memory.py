"""Hierarchical + semantic memory with retrieval-augmented generation.

Tiers: working (last N turns, verbatim) -> episodic (all verified records, embedding matrix, O(1) amortised add,
exact id/content dedupe) -> semantic (k-means centroids over episodic, each with a representative summary
= the member nearest the centroid; used as a coarse index and for compact context). Retrieval scores
s = cos(q, m) * exp(-age/half_life) ** decay_w, then MMR re-ranking: argmax lambda*s - (1-lambda)*max_j cos(m, picked_j).
Compared with memory_store.py: vectorised search (single matmul instead of a Python loop), no O(n) scan per add.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from .embed import HashEmbedder


class HierarchicalMemory:
    def __init__(self, embedder=None, working_size: int = 8, half_life_s: float = 30 * 86400, decay_w: float = 0.2):
        self.emb = embedder or HashEmbedder()
        self.working = deque(maxlen=working_size)
        self.items: List[Dict[str, Any]] = []
        self._M = np.zeros((0, self.emb.dim), np.float32)
        self._cap = 0
        self._ids: set = set()
        self.centroids: Optional[np.ndarray] = None
        self.summaries: List[int] = []
        self.half_life_s, self.decay_w = half_life_s, decay_w

    # -- write ---------------------------------------------------------------
    def add_turn(self, role: str, content: str) -> None:
        self.working.append({"role": role, "content": content})

    def add(self, text: str, answer: str, meta: Optional[Dict[str, Any]] = None, ts: Optional[float] = None) -> bool:
        rid = hashlib.sha1((text + "\0" + answer).encode()).hexdigest()[:16]
        if rid in self._ids:
            return False
        self._ids.add(rid)
        v = self.emb.embed(text)
        n = len(self.items)
        if n >= self._cap:                                  # amortised doubling
            self._cap = max(64, self._cap * 2)
            M = np.zeros((self._cap, self.emb.dim), np.float32)
            M[:n] = self._M[:n]
            self._M = M
        self._M[n] = v
        self.items.append({"id": rid, "text": text, "answer": answer, "meta": meta or {}, "ts": time.time() if ts is None else ts})
        return True

    # -- semantic tier -----------------------------------------------------------
    def consolidate(self, k: int = 8, iters: int = 15, seed: int = 0) -> None:
        n = len(self.items)
        if n < 2:
            return
        k = min(k, n)
        X, rng = self._M[:n], np.random.default_rng(seed)
        C = X[rng.choice(n, k, replace=False)].copy()
        for _ in range(iters):
            a = (X @ C.T).argmax(1)
            for j in range(k):
                if (a == j).any():
                    c = X[a == j].mean(0)
                    C[j] = c / (np.linalg.norm(c) + 1e-9)
        self.centroids = C
        a = (X @ C.T).argmax(1)
        self.summaries = [int(np.where(a == j)[0][(X[a == j] @ C[j]).argmax()]) if (a == j).any() else -1 for j in range(k)]

    # -- read ---------------------------------------------------------------
    def retrieve(self, query: str, k: int = 3, min_score: float = 0.2, mmr: float = 0.7, now: Optional[float] = None) -> List[Dict[str, Any]]:
        n = len(self.items)
        if not n:
            return []
        q = self.emb.embed(query)
        cos = self._M[:n] @ q
        cand = np.arange(n)
        if self.centroids is not None and n > 200:                     # semantic tier narrows the search
            top = np.argsort(-(self.centroids @ q))[:3]
            assign = (self._M[:n] @ self.centroids.T).argmax(1)
            cand = np.where(np.isin(assign, top))[0]
        now = time.time() if now is None else now
        age = np.maximum(0.0, np.array([now - self.items[i]["ts"] for i in cand]))
        s = cos[cand] * np.exp(-self.decay_w * age / self.half_life_s)
        order = [i for i in np.argsort(-s) if s[i] >= min_score][: max(k * 4, k)]
        picked: List[int] = []
        while order and len(picked) < k:
            if not picked:
                j = order[0]
            else:
                P = self._M[cand[picked]]
                j = max(order, key=lambda i: mmr * s[i] - (1 - mmr) * float((P @ self._M[cand[i]]).max()))
            picked.append(j)
            order.remove(j)
        return [{**self.items[cand[i]], "score": float(s[i])} for i in picked]

    def build_context(self, query: str, k: int = 3, max_chars: int = 3000) -> str:
        hits = self.retrieve(query, k)
        blocks = [f"[memory {i + 1} | sim {h['score']:.2f}] Q: {h['text'][:600]}\nA: {h['answer'][:800]}" for i, h in enumerate(hits)]
        return "\n\n".join(blocks)[:max_chars]

    # -- persistence -------------------------------------------------------------
    def save(self, path: Path) -> None:
        Path(path).write_text("".join(json.dumps(i) + "\n" for i in self.items))

    @classmethod
    def load(cls, path: Path, **kw) -> "HierarchicalMemory":
        m = cls(**kw)
        for line in Path(path).read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                m.add(r["text"], r["answer"], r.get("meta"), r.get("ts"))
        return m
