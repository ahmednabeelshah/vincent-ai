"""Dependency-free text embeddings: signed feature hashing of word uni/bi-grams + char 3-grams, L2-normalised.
Deterministic and offline (used when no neural embedder is configured). Math: h(token)->bucket, sign s(token)
in {+1,-1}; x[bucket]+=s; this is an unbiased sketch of the sparse BoW vector (Weinberger et al. 2009)."""
from __future__ import annotations

import re
import zlib
from typing import Iterable, List

import numpy as np


class HashEmbedder:
    def __init__(self, dim: int = 512):
        self.dim = dim

    def _feats(self, text: str) -> Iterable[str]:
        t = text.lower()
        w = re.findall(r"[\w']+|[^\w\s]", t)
        yield from ("w:" + x for x in w)
        yield from (f"b:{a}_{b}" for a, b in zip(w, w[1:]))
        c = re.sub(r"\s+", " ", t)
        yield from ("c:" + c[i:i + 3] for i in range(max(0, len(c) - 2)))
        yield f"len:{min(len(w) // 8, 20)}"

    def embed(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for f in self._feats(text):
            h = zlib.crc32(f.encode())
            v[h % self.dim] += 1.0 if (h >> 31) & 1 else -1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed_many(self, texts: List[str]) -> np.ndarray:
        return np.stack([self.embed(t) for t in texts]) if texts else np.zeros((0, self.dim), np.float32)
