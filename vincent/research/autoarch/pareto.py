"""Multi-objective utilities (all objectives MINIMISED): non-dominated sorting (Deb fronts), exact hypervolume
(slicing recursion; fine for fronts of a few hundred points in <=4 D), compute-aware scalarised selection."""
from __future__ import annotations

from typing import List, Sequence

import numpy as np


def dominates(a, b) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    return bool(np.all(a <= b) and np.any(a < b))


def nondominated_sort(P: Sequence[Sequence[float]]) -> List[List[int]]:
    P = np.asarray(P, float)
    n = len(P)
    dom_by = [[j for j in range(n) if dominates(P[j], P[i])] for i in range(n)]
    cnt = [len(d) for d in dom_by]
    fronts, cur = [], [i for i in range(n) if cnt[i] == 0]
    while cur:
        fronts.append(cur)
        nxt = []
        for i in cur:
            for k in range(n):
                if i in dom_by[k]:
                    cnt[k] -= 1
                    if cnt[k] == 0:
                        nxt.append(k)
        cur = nxt
    return fronts


def pareto_front(P) -> List[int]:
    return nondominated_sort(P)[0] if len(P) else []


def hypervolume(P, ref) -> float:
    """Volume dominated by P and bounded by ref (points not strictly better than ref in every coordinate are dropped)."""
    ref = np.asarray(ref, float)
    pts = np.asarray([p for p in np.asarray(P, float) if np.all(p < ref)])
    return float(_hv(pts, ref)) if len(pts) else 0.0


def _hv(pts: np.ndarray, ref: np.ndarray) -> float:
    if len(pts) == 0:
        return 0.0
    if pts.shape[1] == 1:
        return float(ref[0] - pts[:, 0].min())
    pts = pts[np.argsort(pts[:, -1], kind="stable")]
    vol = 0.0
    for i in range(len(pts)):
        top = pts[i + 1, -1] if i + 1 < len(pts) else ref[-1]
        if top <= pts[i, -1]:
            continue
        sl = pts[: i + 1, :-1]
        sl = sl[pareto_front(sl)]
        vol += _hv(sl, ref[:-1]) * (top - pts[i, -1])
    return vol


def compute_aware_select(acc: Sequence[float], flops: Sequence[float], lam: float = 0.05) -> int:
    """argmax acc - lam*log10(flops/min flops): pays `lam` accuracy per decade of training compute."""
    acc, fl = np.asarray(acc, float), np.asarray(flops, float)
    return int(np.argmax(acc - lam * np.log10(fl / fl.min())))
