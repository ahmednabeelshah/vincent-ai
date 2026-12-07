"""Deduplication: exact (normalized hash) + near-duplicate (MinHash-LSH over word shingles).

Math: a doc is a set S of k-word shingles; minhash signature of length H keeps min_i h_j(s). Pr[sig_a[j]=sig_b[j]]
= Jaccard(A,B). LSH with b bands x r rows (H=b*r) retrieves pairs with probability 1-(1-J^r)^b (S-curve around
J ~ (1/b)^(1/r)); candidates are confirmed by the exact signature agreement >= threshold.
Streaming: `Deduper.add` is O(H) per doc and memory O(#kept); state can be saved/loaded for resumable runs.
"""
from __future__ import annotations

import hashlib
import json
import re
import zlib
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set

import numpy as np

_P = (1 << 61) - 1


def normalize(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())


def exact_key(text: str) -> str:
    return hashlib.sha1(normalize(text).encode()).hexdigest()


def shingles(text: str, k: int = 3) -> Set[int]:
    w = normalize(text).split()
    if len(w) < k:
        return {zlib.crc32(" ".join(w).encode())}
    return {zlib.crc32(" ".join(w[i:i + k]).encode()) for i in range(len(w) - k + 1)}


class MinHasher:
    def __init__(self, num_perm: int = 64, seed: int = 1):
        rng = np.random.default_rng(seed)
        self.a = rng.integers(1, _P, num_perm, dtype=np.uint64)
        self.b = rng.integers(0, _P, num_perm, dtype=np.uint64)
        self.n = num_perm

    def signature(self, sh: Set[int]) -> np.ndarray:
        x = np.fromiter(sh, dtype=np.uint64)[:, None]
        # NOT (a*x+b) mod p: affine map mod 2^64 (multiply-add, the top bits form Dietzfelbinger's 2-universal
        # multiply-add-shift family) + xor-shift; the min is decided by the top bits. Empirical Jaccard bias: see
        # docs/research/ws_mathaudit.md (indistinguishable from the mod-p family on crc32 shingles).
        h = (x * self.a[None, :] + self.b[None, :])
        h ^= h >> np.uint64(29)
        return h.min(axis=0)


class Deduper:
    def __init__(self, threshold: float = 0.8, num_perm: int = 64, bands: int = 16, shingle_k: int = 3):
        assert num_perm % bands == 0
        self.mh, self.threshold, self.bands, self.rows, self.k = MinHasher(num_perm), threshold, bands, num_perm // bands, shingle_k
        self.exact: Dict[str, str] = {}
        self.buckets: List[Dict[bytes, List[str]]] = [defaultdict(list) for _ in range(bands)]
        self.sigs: Dict[str, np.ndarray] = {}

    def check_and_add(self, doc_id: str, text: str) -> Optional[str]:
        """Return id of the earlier duplicate (exact or near), else register the doc and return None."""
        ek = exact_key(text)
        if ek in self.exact:
            return self.exact[ek]
        sig = self.mh.signature(shingles(text, self.k))
        cand = set()
        keys = [sig[b * self.rows:(b + 1) * self.rows].tobytes() for b in range(self.bands)]
        for b, key in enumerate(keys):
            cand.update(self.buckets[b].get(key, ()))
        for c in cand:
            if float(np.mean(self.sigs[c] == sig)) >= self.threshold:
                return c
        self.exact[ek] = doc_id
        self.sigs[doc_id] = sig
        for b, key in enumerate(keys):
            self.buckets[b][key].append(doc_id)
        return None

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps({"exact": self.exact, "sigs": {k: v.tolist() for k, v in self.sigs.items()}}))

    def load(self, path: Path) -> None:
        d = json.loads(Path(path).read_text())
        self.exact = d["exact"]
        for k, v in d["sigs"].items():
            sig = np.array(v, dtype=np.uint64)
            self.sigs[k] = sig
            for b in range(self.bands):
                self.buckets[b][sig[b * self.rows:(b + 1) * self.rows].tobytes()].append(k)
