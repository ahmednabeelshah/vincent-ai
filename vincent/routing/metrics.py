"""Classification / calibration metrics and bootstrap confidence intervals for routing evaluation.

macro-F1 = (1/K) sum_c 2 P_c R_c / (P_c + R_c) (classes absent from both gold and pred are skipped).
ECE (10 equal-width bins) = sum_b (n_b / n) |acc_b - conf_b|. NLL = -mean log p(y|x).
Bootstrap: resample test indices with replacement B times; percentile CI. Paired bootstrap on the same indices for
differences between two routers (difference "not significant" if the 95% CI contains 0)."""
from __future__ import annotations

from typing import Callable, Dict, Sequence

import numpy as np

from vincent.engine.router import ece as _ece


def accuracy(pred: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean(np.asarray(pred) == np.asarray(y)))


def macro_f1(pred: np.ndarray, y: np.ndarray, k: int) -> float:
    pred, y = np.asarray(pred), np.asarray(y)
    f = []
    for c in range(k):
        tp, fp, fn = np.sum((pred == c) & (y == c)), np.sum((pred == c) & (y != c)), np.sum((pred != c) & (y == c))
        if tp + fp + fn == 0:
            continue
        f.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f)) if f else 0.0


def ece(P: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    return _ece(P.max(1), P.argmax(1) == y, bins)


def nll(P: np.ndarray, y: np.ndarray) -> float:
    return float(-np.log(P[np.arange(len(y)), y] + 1e-9).mean())


def classification_report(P: np.ndarray, y: np.ndarray, k: int) -> Dict[str, float]:
    pred = P.argmax(1)
    return {"acc": accuracy(pred, y), "macro_f1": macro_f1(pred, y, k), "ece": ece(P, y), "nll": nll(P, y)}


def bootstrap_ci(stat: Callable[[np.ndarray], float], n: int, B: int = 1000, seed: int = 0) -> Dict[str, float]:
    """stat(idx) evaluated on bootstrap resamples of range(n); returns point estimate and 95% percentile CI."""
    rng = np.random.default_rng(seed)
    vals = np.array([stat(rng.integers(0, n, n)) for _ in range(B)])
    return {"point": float(stat(np.arange(n))), "lo": float(np.percentile(vals, 2.5)), "hi": float(np.percentile(vals, 97.5))}


def paired_bootstrap(a: Sequence[float], b: Sequence[float], B: int = 2000, seed: int = 0) -> Dict[str, float]:
    """Mean difference a-b of per-item scores with paired 95% CI and a 'significant' flag."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    rng = np.random.default_rng(seed)
    bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(B)])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"diff": float(d.mean()), "lo": float(lo), "hi": float(hi), "significant": bool(lo > 0 or hi < 0)}
