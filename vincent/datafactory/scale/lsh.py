"""Scalable MinHash-LSH near-duplicate detection with persisted bands and a sort-based global merge.

Math.
* Shingles: set S(d) of word 3-grams, each hashed to x in [0, 2^32) (crc32).
* MinHash: h_j(x) = (a_j x + b_j) mod p, p = 2^61 - 1, a_j in [1, 2^29), b_j in [0, p). Because a_j x + b_j < 2^62 the
  arithmetic is exact in uint64, so {h_j} is a genuine 2-universal family (unlike wrap-around mixing) and
  Pr[min h_j(S_a) = min h_j(S_b)] = J(a, b) (Jaccard) up to O(1/p).
* Banding: H = b*r rows split into b bands of r rows; a pair becomes a candidate iff some band matches:
  P(J) = 1 - (1 - J^r)^b, an S-curve with inflection near (1/b)^(1/r). With threshold t the expected error masses are
  FP(t) = int_0^t P(J) dJ and FN(t) = int_t^1 (1 - P(J)) dJ; :func:`optimal_params` picks (b, r) minimising
  w_fp*FP + w_fn*FN.  Candidates are confirmed by the signature agreement estimate J_hat = mean_j[sig_a = sig_b],
  whose std is sqrt(J(1-J)/H) (H=128: <= 0.044), so confirmation at t=0.8 rejects J<=0.65 pairs w.p. > 0.999.
* Distributed form (map-reduce / Spark): map = per-shard signatures + band keys; shuffle = group by (band, key);
  reduce = confirm candidate pairs and union-find into clusters, keep the earliest record (global order) per cluster.
  Implemented locally by sorting band keys (``np.argsort``), O(N log N) per band.
"""
from __future__ import annotations

import zlib
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from ..dedupe import normalize

P61 = np.uint64((1 << 61) - 1)


def shingle_hashes(text: str, k: int = 3) -> np.ndarray:
    w = normalize(text).split()
    if len(w) < k:
        grams = [" ".join(w)]
    else:
        grams = [" ".join(w[i:i + k]) for i in range(len(w) - k + 1)]
    return np.fromiter({zlib.crc32(g.encode()) for g in grams}, dtype=np.uint64)


class MinHashLSH:
    def __init__(self, num_perm: int = 128, bands: int = 32, seed: int = 7, k: int = 3):
        if num_perm % bands:
            raise ValueError("num_perm must be divisible by bands")
        rng = np.random.default_rng(seed)
        self.a = rng.integers(1, 1 << 29, num_perm, dtype=np.uint64)
        self.b = rng.integers(0, (1 << 61) - 1, num_perm, dtype=np.uint64)
        self.num_perm, self.bands, self.rows, self.k = num_perm, bands, num_perm // bands, k
        self.mult = rng.integers(1, 1 << 63, self.rows, dtype=np.uint64) | np.uint64(1)

    def signature(self, text: str) -> np.ndarray:
        x = shingle_hashes(text, self.k)[:, None]
        return ((x * self.a[None, :] + self.b[None, :]) % P61).min(axis=0)

    def band_keys(self, sigs: np.ndarray) -> np.ndarray:
        """(N, H) signatures -> (N, b) uint64 band keys (multiplicative hash of each band's r rows)."""
        s = sigs.reshape(len(sigs), self.bands, self.rows)
        return (s * self.mult[None, None, :]).sum(axis=2)


def candidate_prob(j: np.ndarray | float, b: int, r: int) -> np.ndarray:
    return 1.0 - (1.0 - np.asarray(j, dtype=float) ** r) ** b


def error_masses(t: float, b: int, r: int, n: int = 2001) -> Tuple[float, float]:
    js = np.linspace(0, 1, n)
    p = candidate_prob(js, b, r)
    lo, hi = js <= t, js >= t
    return float(np.trapezoid(p[lo], js[lo])), float(np.trapezoid(1 - p[hi], js[hi]))


def optimal_params(t: float, num_perm: int, w_fp: float = 0.5, w_fn: float = 0.5) -> Tuple[int, int]:
    best, arg = 1e9, (1, num_perm)
    for b in range(1, num_perm + 1):
        if num_perm % b:
            continue
        fp, fn = error_masses(t, b, num_perm // b)
        if w_fp * fp + w_fn * fn < best:
            best, arg = w_fp * fp + w_fn * fn, (b, num_perm // b)
    return arg


def _find(parent: np.ndarray, i: int) -> int:
    root = i
    while parent[root] != root:
        root = parent[root]
    while parent[i] != root:
        parent[i], i = root, parent[i]
    return root


def global_dedupe(sigs: np.ndarray, keys: np.ndarray, threshold: float) -> Tuple[np.ndarray, Dict[str, int]]:
    """Rows are in global (deterministic) order. Returns keep-mask (earliest of each near-dup cluster) and stats."""
    n = len(sigs)
    parent = np.arange(n)
    n_cand = n_conf = 0
    for band in range(keys.shape[1]):
        col = keys[:, band]
        order = np.argsort(col, kind="stable")
        sc = col[order]
        starts = np.flatnonzero(np.r_[True, sc[1:] != sc[:-1]])
        ends = np.r_[starts[1:], n]
        for s, e in zip(starts, ends):
            if e - s < 2:
                continue
            grp = order[s:e]
            lead = grp.min()
            for m in grp:
                if m == lead:
                    continue
                n_cand += 1
                ra, rb = _find(parent, int(lead)), _find(parent, int(m))
                if ra == rb:
                    continue
                if float(np.mean(sigs[lead] == sigs[m])) >= threshold:
                    n_conf += 1
                    parent[max(ra, rb)] = min(ra, rb)
    roots = np.array([_find(parent, i) for i in range(n)])
    keep = roots == np.arange(n)
    return keep, {"candidates": n_cand, "confirmed_pairs": n_conf, "removed": int(n - keep.sum())}


class LSHIndex:
    """Persisted band index of an existing dataset version; query new records against it (incremental dedupe)."""

    def __init__(self, lsh: MinHashLSH):
        self.lsh = lsh
        self.keys: List[np.ndarray] = []
        self.order: List[np.ndarray] = []
        self.sigs = np.zeros((0, lsh.num_perm), dtype=np.uint64)
        self.ids: List[str] = []

    def build(self, ids: Sequence[str], sigs: np.ndarray) -> "LSHIndex":
        self.ids, self.sigs = list(ids), sigs
        k = self.lsh.band_keys(sigs)
        self.order = [np.argsort(k[:, b], kind="stable") for b in range(self.lsh.bands)]
        self.keys = [k[o, b] for b, o in enumerate(self.order)]
        return self

    def query(self, sig: np.ndarray, threshold: float) -> Optional[str]:
        kq = self.lsh.band_keys(sig[None, :])[0]
        for b in range(self.lsh.bands):
            lo = np.searchsorted(self.keys[b], kq[b], "left")
            hi = np.searchsorted(self.keys[b], kq[b], "right")
            for i in self.order[b][lo:hi]:
                if float(np.mean(self.sigs[i] == sig)) >= threshold:
                    return self.ids[i]
        return None

    def save(self, path: Path) -> None:
        np.savez_compressed(path, sigs=self.sigs, ids=np.array(self.ids, dtype=str))

    @classmethod
    def load(cls, path: Path, lsh: MinHashLSH) -> "LSHIndex":
        z = np.load(path)
        return cls(lsh).build([str(i) for i in z["ids"]], z["sigs"])


def signatures(lsh: MinHashLSH, texts: Iterable[str]) -> np.ndarray:
    rows = [lsh.signature(t) for t in texts]
    return np.stack(rows) if rows else np.zeros((0, lsh.num_perm), dtype=np.uint64)
