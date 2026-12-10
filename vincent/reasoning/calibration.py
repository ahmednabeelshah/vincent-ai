"""Confidence calibration and selective-prediction metrics (numpy only).

* :class:`FeatureCalibrator` -- L2-regularised logistic regression on standardised confidence features,
  fitted by full-batch gradient descent (convex objective). Use it to map raw search statistics (vote share,
  verifier posterior, number of distinct answers, compute used) to P(correct). It must be fitted on problems
  disjoint from the ones it is evaluated on; :func:`split_fit_eval` does that.
* :func:`ece` (equal-width bins, L1), :func:`brier`, :func:`aurc` (area under the risk-coverage curve) and
  :func:`selective_accuracy` (accuracy at a fixed coverage when abstaining on the least confident items).

Conventions: ``conf`` in [0, 1]; ``correct`` booleans. Nothing here looks at labels at prediction time.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np


class FeatureCalibrator:
    def __init__(self, l2: float = 1e-2, iters: int = 2000, lr: float = 0.5):
        self.l2, self.iters, self.lr = l2, iters, lr
        self.mu: Optional[np.ndarray] = None
        self.sd: Optional[np.ndarray] = None
        self.w: Optional[np.ndarray] = None
        self.b = 0.0

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[bool]) -> "FeatureCalibrator":
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        if X.ndim != 2 or len(X) != len(y) or len(y) == 0:
            raise ValueError("X must be (n, d) with n == len(y) > 0")
        self.mu = X.mean(0)
        self.sd = X.std(0) + 1e-9
        Z = (X - self.mu) / self.sd
        w = np.zeros(Z.shape[1])
        p0 = float(np.clip(y.mean(), 1e-3, 1 - 1e-3))
        b = float(np.log(p0 / (1 - p0)))
        for _ in range(self.iters):
            p = 1 / (1 + np.exp(-(Z @ w + b)))
            g = p - y
            w -= self.lr * (Z.T @ g / len(y) + self.l2 * w)
            b -= self.lr * float(g.mean())
        self.w, self.b = w, b
        return self

    def predict(self, X: Sequence[Sequence[float]]) -> np.ndarray:
        if self.w is None:
            raise RuntimeError("calibrator is not fitted")
        Z = (np.asarray(X, float) - self.mu) / self.sd
        return 1 / (1 + np.exp(-(Z @ self.w + self.b)))

    def __call__(self, x: Sequence[float]) -> float:
        return float(self.predict([x])[0])

    def to_dict(self) -> Dict[str, List[float]]:
        return {"mu": list(map(float, self.mu)), "sd": list(map(float, self.sd)),
                "w": list(map(float, self.w)), "b": [float(self.b)]}


def ece(conf: Sequence[float], correct: Sequence[bool], bins: int = 10) -> float:
    c = np.clip(np.asarray(conf, float), 0, 1)
    y = np.asarray(correct, float)
    if len(c) == 0:
        return 0.0
    idx = np.minimum((c * bins).astype(int), bins - 1)
    tot = 0.0
    for k in range(bins):
        m = idx == k
        if m.any():
            tot += m.sum() * abs(c[m].mean() - y[m].mean())
    return float(tot / len(c))


def brier(conf: Sequence[float], correct: Sequence[bool]) -> float:
    c, y = np.asarray(conf, float), np.asarray(correct, float)
    return float(np.mean((c - y) ** 2)) if len(c) else 0.0


def _order(conf: Sequence[float]) -> np.ndarray:
    c = np.asarray(conf, float)
    return np.lexsort((np.arange(len(c)), -c))       # most confident first, stable


def aurc(conf: Sequence[float], correct: Sequence[bool]) -> float:
    """Mean selective risk over coverages 1/n..1 (lower is better)."""
    y = np.asarray(correct, float)[_order(conf)]
    if len(y) == 0:
        return 0.0
    risk = np.cumsum(1 - y) / np.arange(1, len(y) + 1)
    return float(risk.mean())


def selective_accuracy(conf: Sequence[float], correct: Sequence[bool], coverage: float) -> float:
    y = np.asarray(correct, float)[_order(conf)]
    k = max(1, int(round(coverage * len(y))))
    return float(y[:k].mean()) if len(y) else 0.0


def split_fit_eval(X: Sequence[Sequence[float]], y: Sequence[bool], groups: Sequence[int], fold: int = 2,
                   **kw) -> np.ndarray:
    """Cross-fitted predictions: each item is scored by a calibrator fitted on the other folds (folds by group id,
    e.g. problem index), so no item's own label is used to calibrate its confidence."""
    X, y, g = np.asarray(X, float), np.asarray(y, bool), np.asarray(groups)
    out = np.zeros(len(y))
    keys = np.unique(g)
    for f in range(fold):
        test = np.isin(g, keys[f::fold])
        if test.all() or not test.any():
            raise ValueError("need >= 2 groups per fold")
        if len(np.unique(y[~test])) < 2:
            out[test] = y[~test].mean()
            continue
        out[test] = FeatureCalibrator(**kw).fit(X[~test], y[~test]).predict(X[test])
    return out
