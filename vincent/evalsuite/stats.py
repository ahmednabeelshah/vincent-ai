"""Interval estimates and calibration metrics (reuses vincent.improve.stats / vincent.engine.router)."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

from ..engine.router import ece as _ece
from ..improve.stats import bootstrap_diff, paired_bootstrap, wilson  # noqa: F401 - re-exported


def bootstrap_mean(xs: Sequence[float], iters: int = 2000, seed: int = 0, alpha: float = 0.05) -> List[float]:
    if not len(xs):
        return [0.0, 0.0]
    a = np.asarray(xs, float)
    rng = np.random.default_rng(seed)
    means = a[rng.integers(0, len(a), (iters, len(a)))].mean(1)
    return [round(float(np.quantile(means, alpha / 2)), 4), round(float(np.quantile(means, 1 - alpha / 2)), 4)]


def accuracy_block(oks: Sequence[bool], seed: int = 0) -> Dict[str, object]:
    n, k = len(oks), int(sum(bool(x) for x in oks))
    return {"n": n, "correct": k, "accuracy": round(k / n, 4) if n else None,
            "wilson95": [round(v, 4) for v in wilson(k, n)] if n else None,
            "bootstrap95": bootstrap_mean([float(x) for x in oks], seed=seed) if n else None}


def calibration(conf: Sequence[float], correct: Sequence[bool], bins: int = 10) -> Optional[Dict[str, float]]:
    if not len(conf):
        return None
    c, y = np.asarray(conf, float), np.asarray(correct, float)
    return {"n": len(c), "ece": round(_ece(c, y, bins), 4), "brier": round(float(np.mean((c - y) ** 2)), 4),
            "mean_confidence": round(float(c.mean()), 4), "accuracy": round(float(y.mean()), 4)}
