"""Statistics for promotion gates and autonomous experiments (numpy/scipy, vectorised).

Paired bootstrap (promotion gate). Champion and candidate are scored on the SAME held-out items, giving per-item
differences d_i = s_cand,i - s_champ,i. The bootstrap distribution of mean(d*) (resampling items with replacement)
approximates the sampling distribution of the mean paired difference; its 2.5/97.5 percentiles give a 95% percentile
CI. Pairing removes between-item variance (item difficulty), which is the dominant variance component in eval sets,
so it is far more powerful than comparing two unpaired accuracies. This is the same estimator as
``vincent.evalab.runner.paired_bootstrap`` (pure-python), vectorised here because the gate runs it per skill for
every candidate.

Welch t-test (seed-level comparisons). Arms A and B have n_A, n_B independent runs (different seeds). Welch's
t = (mean_B - mean_A) / sqrt(s_A^2/n_A + s_B^2/n_B) with Welch-Satterthwaite degrees of freedom; it does not assume
equal variances. With n~4 per arm the test has little power; we therefore also report a bootstrap CI for the
difference of means and Hedges' g (small-sample corrected standardized effect).

Multiple comparisons. Testing m hypotheses at level alpha each inflates the family-wise error rate up to m*alpha.
Holm's step-down procedure controls FWER at alpha under arbitrary dependence and is uniformly more powerful than
Bonferroni: sort p_(1) <= ... <= p_(m); adjusted p_(i) = max_{j<=i} min(1, (m-j+1) p_(j)). Benjamini-Hochberg (FDR)
is provided for large sweeps.
"""
from __future__ import annotations

import math
from typing import Dict, List, Sequence

import numpy as np
from scipy import stats as _st


def paired_bootstrap(cand: Sequence[float], base: Sequence[float], iters: int = 2000, seed: int = 0, alpha: float = 0.05) -> Dict[str, float]:
    d = np.asarray(cand, dtype=float) - np.asarray(base, dtype=float)
    n = len(d)
    if n == 0:
        return {"delta": 0.0, "lo": 0.0, "hi": 0.0, "p_better": 0.5, "n": 0}
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, n, size=(iters, n))].mean(1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return {"delta": float(d.mean()), "lo": float(lo), "hi": float(hi), "p_better": float((means > 0).mean()), "n": n}


def bootstrap_diff(a: Sequence[float], b: Sequence[float], iters: int = 5000, seed: int = 0, alpha: float = 0.05) -> Dict[str, float]:
    """Unpaired bootstrap CI for mean(b) - mean(a) (resample each arm independently)."""
    x, y = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    bx = x[rng.integers(0, len(x), size=(iters, len(x)))].mean(1)
    by = y[rng.integers(0, len(y), size=(iters, len(y)))].mean(1)
    diff = by - bx
    lo, hi = np.quantile(diff, [alpha / 2, 1 - alpha / 2])
    return {"delta": float(y.mean() - x.mean()), "lo": float(lo), "hi": float(hi)}


def welch(a: Sequence[float], b: Sequence[float], alternative: str = "greater") -> Dict[str, float]:
    """Welch t-test of mean(b) vs mean(a). alternative: 'greater' (b>a), 'less' (b<a) or 'two-sided'.
    Degenerate case (both arms zero variance): p = 0 if the means differ in the tested direction, else 1."""
    x, y = np.asarray(a, float), np.asarray(b, float)
    vx = x.var(ddof=1) if len(x) > 1 else 0.0
    vy = y.var(ddof=1) if len(y) > 1 else 0.0
    diff = float(y.mean() - x.mean())
    if vx + vy == 0:
        if alternative == "two-sided":
            p = 0.0 if diff != 0 else 1.0
        else:
            p = 0.0 if (diff > 0 if alternative == "greater" else diff < 0) else 1.0
        return {"t": math.copysign(math.inf, diff) if diff else 0.0, "df": float(len(x) + len(y) - 2), "p": p, "delta": diff}
    r = _st.ttest_ind(y, x, equal_var=False, alternative=alternative)
    se2 = vx / len(x) + vy / len(y)
    df = se2 ** 2 / ((vx / len(x)) ** 2 / max(1, len(x) - 1) + (vy / len(y)) ** 2 / max(1, len(y) - 1))
    return {"t": float(r.statistic), "df": float(df), "p": float(r.pvalue), "delta": diff}


def hedges_g(a: Sequence[float], b: Sequence[float]) -> float:
    x, y = np.asarray(a, float), np.asarray(b, float)
    nx, ny = len(x), len(y)
    if nx < 2 or ny < 2:
        return 0.0
    sp = math.sqrt(((nx - 1) * x.var(ddof=1) + (ny - 1) * y.var(ddof=1)) / (nx + ny - 2))
    if sp == 0:
        return 0.0 if y.mean() == x.mean() else math.copysign(math.inf, y.mean() - x.mean())
    return float((y.mean() - x.mean()) / sp * (1 - 3 / (4 * (nx + ny) - 9)))


def holm(pvals: Sequence[float]) -> List[float]:
    """Holm-Bonferroni adjusted p-values (same order as input)."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * pvals[i]))
        adj[i] = run
    return adj


def benjamini_hochberg(pvals: Sequence[float]) -> List[float]:
    """BH step-up adjusted p-values (FDR control under independence / PRDS)."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i], reverse=True)
    adj = [0.0] * m
    run = 1.0
    for k, i in enumerate(order):
        rank = m - k
        run = min(run, pvals[i] * m / rank)
        adj[i] = min(1.0, run)
    return adj


def mean_std(x: Sequence[float]) -> Dict[str, float]:
    a = np.asarray(x, float)
    return {"mean": float(a.mean()) if len(a) else 0.0, "std": float(a.std(ddof=1)) if len(a) > 1 else 0.0, "n": len(a)}


def wilson(k: int, n: int, z: float = 1.96) -> List[float]:
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [max(0.0, c - h), min(1.0, c + h)]
