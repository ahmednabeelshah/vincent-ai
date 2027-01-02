"""Small-sample statistics for seed-level comparisons.

With n seeds per arm we report mean ± sample std (ddof=1) and two tests of arm A vs arm B:
  paired t-test over seeds  t = mean(d) / (sd(d)/sqrt(n)), d_s = A_s - B_s, df = n-1  (arms share the base model and data
                            seed, so pairing removes the between-seed variance of the starting point)
  Welch t-test               (unpaired, unequal variances) as a robustness check.
A difference is called significant only if the paired p < alpha (default 0.05). With n = 3, df = 2 and the two-sided
critical t is 4.30, so only large, consistent effects pass: "not significant" here means "not detectable", not "absent".
"""
from __future__ import annotations

import math
from typing import Dict, Sequence

import numpy as np
from scipy import stats as sps


def mean_std(xs: Sequence[float]) -> Dict[str, float]:
    a = np.asarray(xs, dtype=float)
    return {"mean": float(a.mean()), "std": float(a.std(ddof=1)) if len(a) > 1 else 0.0, "n": int(len(a))}


def compare(a: Sequence[float], b: Sequence[float], alpha: float = 0.05) -> Dict[str, float]:
    """Arm a vs arm b (same seed order). Returns diff, paired/Welch p-values and a significance flag."""
    x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    d = x - y
    if len(d) < 2 or np.allclose(d, d[0]):
        p_pair = 0.0 if (len(d) >= 2 and d[0] != 0) else 1.0
    else:
        p_pair = float(sps.ttest_rel(x, y).pvalue)
    if len(x) < 2 or (x.std() == 0 and y.std() == 0):
        p_welch = 0.0 if x.mean() != y.mean() else 1.0
    else:
        p_welch = float(sps.ttest_ind(x, y, equal_var=False).pvalue)
    p_pair = 1.0 if math.isnan(p_pair) else p_pair
    p_welch = 1.0 if math.isnan(p_welch) else p_welch
    return {"diff": float(d.mean()), "diff_std": float(d.std(ddof=1)) if len(d) > 1 else 0.0,
            "p_paired": p_pair, "p_welch": p_welch, "significant": bool(p_pair < alpha)}


def ece(conf: Sequence[float], correct: Sequence[bool], bins: int = 10) -> float:
    """Expected calibration error: sum_b |B_b|/N * |acc(B_b) - conf(B_b)| over equal-width confidence bins."""
    c, y = np.asarray(conf, dtype=float), np.asarray(correct, dtype=float)
    idx = np.minimum((c * bins).astype(int), bins - 1)
    tot = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            tot += m.mean() * abs(y[m].mean() - c[m].mean())
    return float(tot)
