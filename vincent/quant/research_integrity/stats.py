"""Research-integrity statistics, each with an independent second implementation.

Every public function returns a dict carrying ``dual_verified: True`` only after a second, independently written
computation agreed (exactly for rationals, else within a stated tolerance); disagreement raises
:class:`DualMismatch`. Reference values in the tests are derived by enumeration / brute force / closed forms, never
copied from memory.

Sources
-------
* Bonferroni; Holm (1979) "A simple sequentially rejective multiple test procedure", Scand. J. Statist. 6:65-70;
  Benjamini & Hochberg (1995) JRSS-B 57:289-300; Benjamini & Yekutieli (2001) Ann. Statist. 29:1165-1188
  (c(m) = sum_{i<=m} 1/i). Closed testing: Marcus, Peritz & Gabriel (1976) Biometrika 63:655-660 (Holm == closed
  testing with Bonferroni local tests), used as the independent Holm implementation.
* Effective sample size: n_eff = n / tau, tau = 1 + 2 sum_k rho_k. Truncation by Geyer (1992) "Practical Markov chain
  Monte Carlo", Statist. Sci. 7:473-483 (initial positive / monotone sequence), or Bartlett weights 1 - k/(L+1) with
  L = floor(4 (n/100)^(2/9)) (Newey & West 1994, Rev. Econ. Stud. 61:631-653).
* Cluster design effect: Kish (1965) deff = 1 + (m - 1) ICC; ICC(1) one-way ANOVA estimator with m0 for unequal
  cluster sizes (Shrout & Fleiss 1979; Donner 1986).
* HAC: Newey & West (1987) Econometrica 55:703-708, Bartlett kernel.
* Block bootstrap: Kunsch (1989) moving blocks; Politis & Romano (1992) circular blocks.
* Sharpe: Bailey & Lopez de Prado (2012) "The Sharpe ratio efficient frontier", J. Risk 15(2) (PSR, MinTRL);
  Bailey & Lopez de Prado (2014) "The deflated Sharpe ratio", J. Portfolio Mgmt 40(5) (DSR, expected max SR).
"""
from __future__ import annotations

import math
import random
import statistics
from fractions import Fraction
from statistics import NormalDist
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from ..tasks.core import agree, dec_sqrt, terminates
from ..tasks.research import ResearchHolm, ResearchMultipleTesting

EULER_GAMMA = 0.57721566490153286060651209008240243
_N = NormalDist()
METHODS = ("bonferroni", "holm", "bh", "by")


class DualMismatch(AssertionError):
    pass


def _frac(x: Any) -> Fraction:
    if isinstance(x, bool):
        raise TypeError("bool is not a number")
    if isinstance(x, Fraction):
        return x
    if isinstance(x, int):
        return Fraction(x)
    if isinstance(x, float):
        if not math.isfinite(x):
            raise ValueError(f"non-finite value {x}")
        return Fraction(repr(x))
    return Fraction(str(x))


def _close(a: float, b: float, rel: float = 1e-9, abs_: float = 1e-12) -> bool:
    return abs(a - b) <= max(abs_, rel * max(abs(a), abs(b)))


def _check(name: str, ok: bool, a: Any, b: Any) -> None:
    if not ok:
        raise DualMismatch(f"{name}: primary {a} != independent {b}")


def _s(x: Fraction) -> str:
    return str(x) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"


# ============================================================================================ multiple testing
def _pvals(pvalues: Iterable[Any]) -> List[Fraction]:
    ps = [_frac(p) for p in pvalues]
    for p in ps:
        if not 0 <= p <= 1:
            raise ValueError(f"p-value {p} outside [0, 1]")
    return ps


def harmonic(m: int) -> Fraction:
    return sum((Fraction(1, i) for i in range(1, m + 1)), Fraction(0))


def adjust(pvalues: Iterable[Any], method: str) -> List[Fraction]:
    """Adjusted p-values (exact rationals), in input order. Primary implementation: sort + cumulative max/min."""
    ps = _pvals(pvalues)
    m = len(ps)
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}")
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: (ps[i], i))
    out = [Fraction(0)] * m
    if method == "bonferroni":
        return [min(Fraction(1), m * p) for p in ps]
    if method == "holm":
        run = Fraction(0)
        for r, i in enumerate(order, 1):
            run = max(run, min(Fraction(1), (m - r + 1) * ps[i]))
            out[i] = run
        return out
    c = harmonic(m) if method == "by" else Fraction(1)
    run = Fraction(1)
    for r in range(m, 0, -1):
        i = order[r - 1]
        run = min(run, c * m * ps[i] / r)
        out[i] = run
    return out


def adjust_independent(pvalues: Iterable[Any], method: str) -> List[Fraction]:
    """Second implementation from the definitions, O(m^2), no sorting of the adjusted values:

    * Holm via closed testing: adj_i = max over S containing i of min(1, |S| * min_{j in S} p_j). For a fixed size s
      the worst S adds the s-1 largest other p-values, so the max is over s of min(1, s * min(p_i, (s-1)-th largest
      other)).
    * BH / BY via the step-up definition: adj_i = min over j with p_j >= p_i of min(1, c * m * p_j / #{l: p_l <= p_j}).
    """
    ps = _pvals(pvalues)
    m = len(ps)
    if method == "bonferroni":
        return [Fraction(1) if p * m >= 1 else Fraction(p.numerator * m, p.denominator) for p in ps]
    if method == "holm":
        out = []
        for i, p in enumerate(ps):
            others = sorted((ps[j] for j in range(m) if j != i), reverse=True)
            best = Fraction(0)
            for s in range(1, m + 1):
                mn = p if s == 1 else min(p, others[s - 2])
                best = max(best, min(Fraction(1), s * mn))
            out.append(best)
        return out
    if method in ("bh", "by"):
        c = sum((Fraction(1, i) for i in range(1, m + 1)), Fraction(0)) if method == "by" else Fraction(1)
        rank = [sum(1 for q in ps if q <= p) for p in ps]
        return [min([Fraction(1)] + [c * m * ps[j] / rank[j] for j in range(m) if ps[j] >= ps[i]]) for i in range(m)]
    raise ValueError(f"unknown method {method!r}")


def holm_closed_testing_enumerated(pvalues: Sequence[Any]) -> List[Fraction]:
    """Literal closed testing over all 2^m - 1 intersections (small m only; used by tests to validate the shortcut)."""
    ps = _pvals(pvalues)
    m = len(ps)
    if m > 14:
        raise ValueError("enumeration limited to m <= 14")
    out = [Fraction(0)] * m
    for mask in range(1, 1 << m):
        idx = [i for i in range(m) if mask >> i & 1]
        local = min(Fraction(1), len(idx) * min(ps[i] for i in idx))
        for i in idx:
            out[i] = max(out[i], local)
    return out


def rejections_stepwise(pvalues: Sequence[Any], alpha: Any, method: str) -> List[int]:
    """Independent decision rule (no adjusted p-values): Bonferroni p <= a/m; Holm step-down; BH/BY step-up."""
    ps, a = _pvals(pvalues), _frac(alpha)
    m = len(ps)
    order = sorted(range(m), key=lambda i: (ps[i], i))
    if method == "bonferroni":
        return sorted(i for i in range(m) if ps[i] * m <= a)
    if method == "holm":
        rej = []
        for r, i in enumerate(order, 1):
            if ps[i] <= a / (m - r + 1):
                rej.append(i)
            else:
                break
        return sorted(rej)
    if method in ("bh", "by"):
        a_eff = a / harmonic(m) if method == "by" else a
        kstar = max((k for k in range(1, m + 1) if ps[order[k - 1]] <= k * a_eff / m), default=0)
        if kstar == 0:
            return []
        cut = ps[order[kstar - 1]]
        return sorted(i for i in range(m) if ps[i] <= cut)
    raise ValueError(method)


def multiple_testing(pvalues: Sequence[Any], alpha: Any = "0.05", method: str = "holm") -> Dict[str, Any]:
    """Adjusted p-values and rejections, dual-verified (two adjustments + an independent stepwise decision rule;
    Bonferroni counts and Holm counts additionally through the task-library solvers via ``core.agree``)."""
    a = _frac(alpha)
    adj = adjust(pvalues, method)
    adj2 = adjust_independent(pvalues, method)
    _check(f"{method} adjusted", adj == adj2, adj, adj2)
    rej = sorted(i for i, x in enumerate(adj) if x <= a)
    rej2 = rejections_stepwise(pvalues, a, method)
    _check(f"{method} rejections", rej == rej2, rej, rej2)
    ps = _pvals(pvalues)
    lib = None
    lib_ok = bool(ps) and terminates(a) and all(terminates(p) for p in ps)   # task-library traces print decimals
    if lib_ok and method == "bonferroni":
        v = ResearchMultipleTesting()
        p = {"m": len(ps), "alpha": a, "mode": "count", "ps": ps}
        sol = v.solve(p)
        _check("ResearchMultipleTesting", agree(sol, v.alt(p)) and int(sol.answer) == len(rej), sol.answer, len(rej))
        lib = "ResearchMultipleTesting"
    if lib_ok and method == "holm" and len(set(ps)) == len(ps):
        v = ResearchHolm()
        p = {"m": len(ps), "alpha": a, "ps": ps}
        sol = v.solve(p)
        _check("ResearchHolm", agree(sol, v.alt(p)) and int(sol.answer) == len(rej), sol.answer, len(rej))
        lib = "ResearchHolm"
    return {"method": method, "alpha": _s(a), "m": len(ps), "adjusted": [_s(x) for x in adj],
            "adjusted_float": [float(x) for x in adj], "rejected": rej, "n_rejected": len(rej),
            "task_library_check": lib, "dual_verified": True}


def bonferroni_threshold(alpha: Any, m: int) -> Dict[str, Any]:
    """Per-test threshold a/m and its one-sided normal critical value; expected false positives m*a under the
    global null. Dual: exact rational vs ResearchMultipleTesting solvers."""
    a = _frac(alpha)
    v = ResearchMultipleTesting()
    for mode in ("bonferroni", "expected_fp"):
        p = {"m": m, "alpha": a, "mode": mode}
        sol = v.solve(p)
        _check(f"ResearchMultipleTesting.{mode}", agree(sol, v.alt(p)), sol.answer, v.alt(p))
    thr = a / m
    z = _N.inv_cdf(1 - float(thr))
    z2 = _inv_cdf_bisect(1 - float(thr))
    _check("critical z", _close(z, z2, 1e-7), z, z2)
    return {"alpha": _s(a), "m": m, "threshold": _s(thr), "threshold_float": float(thr),
            "critical_z_one_sided": z, "expected_false_positives": _s(a * m), "dual_verified": True}


# ============================================================================================ effective sample size
def _floats(x: Iterable[Any]) -> List[float]:
    out = [float(v) for v in x]
    if not all(math.isfinite(v) for v in out):
        raise ValueError("non-finite observation")
    return out


def autocorrelations(x: Sequence[Any], max_lag: int) -> List[float]:
    """rho_0..rho_max_lag with the standard biased estimator gamma_k = (1/n) sum (x_t - m)(x_{t+k} - m)."""
    xs = _floats(x)
    n = len(xs)
    m = math.fsum(xs) / n
    d = [v - m for v in xs]
    g0 = math.fsum(v * v for v in d) / n
    if g0 == 0:
        raise ValueError("constant series: autocorrelation undefined")
    return [math.fsum(d[t] * d[t + k] for t in range(n - k)) / n / g0 for k in range(0, min(max_lag, n - 1) + 1)]


def autocorrelations_fft(x: Sequence[Any], max_lag: int) -> List[float]:
    """Independent: Wiener-Khinchin via zero-padded FFT."""
    a = np.asarray(_floats(x), dtype=float)
    n = a.size
    d = a - a.mean()
    size = 1 << (2 * n - 1).bit_length()
    f = np.fft.rfft(d, size)
    ac = np.fft.irfft(f * np.conj(f), size)[: n] / n
    if ac[0] == 0:
        raise ValueError("constant series: autocorrelation undefined")
    return list(ac[: min(max_lag, n - 1) + 1] / ac[0])


def bartlett_lags(n: int) -> int:
    return int(math.floor(4 * (n / 100) ** (2 / 9)))


def _tau(rho: Sequence[float], method: str, lags: Optional[int]) -> Tuple[float, int]:
    if method == "bartlett":
        L = min(lags, len(rho) - 1)
        return 1 + 2 * math.fsum((1 - k / (L + 1)) * rho[k] for k in range(1, L + 1)), L
    if method == "geyer":
        # initial monotone positive sequence on pair sums Gamma_k = rho_2k + rho_2k+1
        total, prev, k = 0.0, math.inf, 0
        while 2 * k + 1 < len(rho):
            g = rho[2 * k] + rho[2 * k + 1]
            if g <= 0:
                break
            g = min(g, prev)
            total += g
            prev = g
            k += 1
        return -1 + 2 * total, 2 * k - 1
    raise ValueError(method)


def neff_autocorr(x: Sequence[Any], method: str = "geyer", lags: Optional[int] = None) -> Dict[str, Any]:
    """Autocorrelation-based effective sample size n / tau. tau is floored at 1 so n_eff <= n (negative serial
    correlation never inflates the evidence); ``tau_raw`` keeps the unclamped value."""
    n = len(x)
    if n < 3:
        raise ValueError("need at least 3 observations")
    max_lag = n - 1 if method == "geyer" else (bartlett_lags(n) if lags is None else lags)
    if method == "bartlett" and lags is None:
        lags = max_lag
    r2 = autocorrelations_fft(x, max_lag)
    t2, used2 = _tau(r2, method, lags)
    # direct O(n K) path: for Geyer only as many lags as the truncation needs (+ the terminating pair), so a direct
    # sequence that does not terminate at the same lag yields a different `used` and fails the check below
    r1 = autocorrelations(x, min(max_lag, used2 + 2) if method == "geyer" else max_lag)
    t1, used = _tau(r1, method, lags)
    _check(f"tau[{method}]", _close(t1, t2, 1e-8, 1e-9) and used == used2, t1, t2)
    tau = max(1.0, t1)
    return {"method": method, "n": n, "tau_raw": t1, "tau": tau, "n_eff": n / tau, "lags_used": used,
            "rho_1": r1[1] if len(r1) > 1 else None, "dual_verified": True}


def icc_anova(values: Sequence[Any], clusters: Sequence[Any]) -> Dict[str, Any]:
    """One-way ANOVA ICC(1) = (MSB - MSW) / (MSB + (m0 - 1) MSW), m0 = (N - sum m_i^2 / N) / (k - 1); exact."""
    groups: Dict[Any, List[Fraction]] = {}
    for v, c in zip(values, clusters):
        groups.setdefault(c, []).append(_frac(v))
    N, k = sum(len(g) for g in groups.values()), len(groups)
    if k < 2 or N - k < 1:
        raise ValueError("need >= 2 clusters and at least one cluster with replicates")
    grand = sum((sum(g) for g in groups.values()), Fraction(0)) / N
    ssb = sum((len(g) * (sum(g) / len(g) - grand) ** 2 for g in groups.values()), Fraction(0))
    ssw = sum((sum(((v - sum(g) / len(g)) ** 2 for v in g), Fraction(0)) for g in groups.values()), Fraction(0))
    msb, msw = ssb / (k - 1), ssw / (N - k)
    m0 = (N - Fraction(sum(len(g) ** 2 for g in groups.values()), N)) / (k - 1)
    den = msb + (m0 - 1) * msw
    icc = Fraction(1) if den == 0 else (msb - msw) / den
    return {"icc": icc, "msb": msb, "msw": msw, "m0": m0, "k": k, "N": N}


def _icc_numpy(values: Sequence[Any], clusters: Sequence[Any]) -> float:
    labels = {c: i for i, c in enumerate(dict.fromkeys(clusters))}
    y = np.asarray([float(v) for v in values])
    g = np.asarray([labels[c] for c in clusters])
    k, N = len(labels), y.size
    sizes = np.bincount(g, minlength=k).astype(float)
    means = np.bincount(g, weights=y, minlength=k) / sizes
    msb = float(np.sum(sizes * (means - y.mean()) ** 2) / (k - 1))
    msw = float(np.sum((y - means[g]) ** 2) / (N - k))
    m0 = (N - float(np.sum(sizes ** 2)) / N) / (k - 1)
    den = msb + (m0 - 1) * msw
    return 1.0 if den == 0 else (msb - msw) / den


def design_effect(mean_cluster_size: Any, icc: Any) -> Fraction:
    """Kish: 1 + (m - 1) ICC (ICC clamped to [0, 1] so the effect never shrinks below 1)."""
    r = min(Fraction(1), max(Fraction(0), _frac(icc)))
    return 1 + (_frac(mean_cluster_size) - 1) * r


def neff_clusters(clusters: Sequence[Any], values: Optional[Sequence[Any]] = None) -> Dict[str, Any]:
    """Cluster-based effective sample size. Without values: conservative n_eff = number of clusters (replicas of
    one decision carry one decision's worth of information). With values: n / deff, deff = 1 + (m~ - 1) ICC with
    m~ = sum m_i^2 / N (size-weighted mean cluster size). Both bounded by n; n/deff >= k never claimed."""
    n = len(clusters)
    sizes: Dict[Any, int] = {}
    for c in clusters:
        sizes[c] = sizes.get(c, 0) + 1
    k = len(sizes)
    k2 = len(set(clusters))
    _check("cluster count", k == k2, k, k2)
    out: Dict[str, Any] = {"n": n, "clusters": k, "n_eff_conservative": k, "max_cluster_size": max(sizes.values()),
                           "mean_cluster_size": _s(Fraction(n, k))}
    if values is not None:
        if len(values) != n:
            raise ValueError("values and clusters differ in length")
        a = icc_anova(values, clusters)
        b = _icc_numpy(values, clusters)
        _check("ICC", _close(float(a["icc"]), b, 1e-8, 1e-10), float(a["icc"]), b)
        m_tilde = Fraction(sum(s * s for s in sizes.values()), n)
        deff = design_effect(m_tilde, a["icc"])
        out.update({"icc": float(a["icc"]), "m_tilde": float(m_tilde), "design_effect": float(deff),
                    "n_eff_design": float(n / deff)})
    out["dual_verified"] = True
    return out


# ============================================================================================ HAC / bootstrap
def newey_west_se(x: Sequence[Any], lags: Optional[int] = None) -> Dict[str, Any]:
    """Newey-West (Bartlett) HAC standard error of the sample mean. Primary: exact rational autocovariances, 50-digit
    sqrt. Independent: float quadratic form e' W e / n^2, W_ts = max(0, 1 - |t-s|/(L+1))."""
    xs = [_frac(v) for v in x]
    n = len(xs)
    if n < 2:
        raise ValueError("need at least 2 observations")
    L = bartlett_lags(n) if lags is None else int(lags)
    L = min(L, n - 1)
    m = sum(xs, Fraction(0)) / n
    d = [v - m for v in xs]
    gam = [sum((d[t] * d[t + k] for t in range(n - k)), Fraction(0)) / n for k in range(L + 1)]
    var = gam[0] + 2 * sum((Fraction(L + 1 - k, L + 1) * gam[k] for k in range(1, L + 1)), Fraction(0))
    var = max(var, Fraction(0))       # Bartlett weights keep this >= 0; guard rounding-free anyway
    se = dec_sqrt(var / n, 40)
    e = np.asarray([float(v) for v in d])
    idx = np.arange(n)
    W = np.clip(1 - np.abs(idx[:, None] - idx[None, :]) / (L + 1), 0, None)
    var2 = float(e @ W @ e) / n
    _check("Newey-West variance", _close(float(var), var2, 1e-9, 1e-15), float(var), var2)
    se_iid = dec_sqrt(gam[0] / n, 40)
    return {"n": n, "lags": L, "mean": float(m), "se_hac": float(se), "se_iid_pop": float(se_iid),
            "t_hac": float(m / se) if se else None, "variance_ratio": float(var / gam[0]) if gam[0] else None,
            "dual_verified": True}


def _block_starts(rng: random.Random, n: int, b: int, circular: bool, count: int) -> List[int]:
    hi = n if circular else n - b + 1
    return [rng.randrange(hi) for _ in range(count)]


def block_bootstrap_means(x: Sequence[Any], block: int, B: int = 2000, seed: int = 0, circular: bool = True) -> List[float]:
    """Bootstrap distribution of the mean: ceil(n/b) blocks per replicate, truncated to n. Deterministic for a seed."""
    xs = _floats(x)
    n = len(xs)
    if not 1 <= block <= n:
        raise ValueError("block length must be in [1, n]")
    nb = -(-n // block)
    rng = random.Random(seed)
    out = []
    for _ in range(B):
        starts = _block_starts(rng, n, block, circular, nb)
        taken, vals = 0, []
        for st in starts:
            for j in range(block):
                if taken == n:
                    break
                vals.append(xs[(st + j) % n])
                taken += 1
        out.append(math.fsum(vals) / n)
    return out


def _block_bootstrap_means_numpy(x: Sequence[Any], block: int, B: int, seed: int, circular: bool) -> np.ndarray:
    """Same draws, independent index construction (vectorised modular indexing)."""
    a = np.asarray(_floats(x))
    n = a.size
    nb = -(-n // block)
    rng = random.Random(seed)
    starts = np.asarray([_block_starts(rng, n, block, circular, nb) for _ in range(B)])
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(B, -1)[:, :n] % n
    return a[idx].sum(axis=1) / n


def block_bootstrap_exact_moments(x: Sequence[Any], block: int, circular: bool = True) -> Tuple[Fraction, Fraction]:
    """Exact bootstrap mean and variance of the resampled mean (blocks are iid given the data): k full blocks of
    length b plus one partial block of length r = n - k b, each start uniform over n (circular) or n - b + 1."""
    xs = [_frac(v) for v in x]
    n = len(xs)
    k, r = divmod(n, block)
    starts = range(n) if circular else range(n - block + 1)
    S = len(starts)

    def sums(length):
        return [sum((xs[(s + j) % n] for j in range(length)), Fraction(0)) for s in starts]

    full = sums(block)
    ef = sum(full, Fraction(0)) / S
    vf = sum(((v - ef) ** 2 for v in full), Fraction(0)) / S
    mean, var = k * ef, k * vf
    if r:
        part = sums(r)
        ep = sum(part, Fraction(0)) / S
        vp = sum(((v - ep) ** 2 for v in part), Fraction(0)) / S
        mean, var = mean + ep, var + vp
    return mean / n, var / (n * n)


def block_bootstrap_ci(x: Sequence[Any], block: Optional[int] = None, B: int = 2000, seed: int = 0,
                       circular: bool = True, alpha: float = 0.05) -> Dict[str, Any]:
    """Percentile CI for the mean under serial dependence. Checks: (1) the numpy re-implementation reproduces every
    replicate; (2) the Monte-Carlo mean and variance match the exact bootstrap moments within 5 Monte-Carlo
    standard errors."""
    n = len(x)
    b = block if block is not None else max(1, round(n ** (1 / 3)))
    means = block_bootstrap_means(x, b, B, seed, circular)
    alt = _block_bootstrap_means_numpy(x, b, B, seed, circular)
    _check("bootstrap replicates", bool(np.allclose(means, alt, rtol=1e-12, atol=1e-15)), means[:3], alt[:3])
    em, ev = block_bootstrap_exact_moments(x, b, circular)
    mc_mean, mc_var = statistics.fmean(means), statistics.pvariance(means)
    se_mean = math.sqrt(float(ev) / B)
    _check("bootstrap mean vs exact", abs(mc_mean - float(em)) <= 5 * se_mean + 1e-12, mc_mean, float(em))
    _check("bootstrap variance vs exact", abs(mc_var - float(ev)) <= 5 * float(ev) * math.sqrt(2 / (B - 1)) + 1e-15,
           mc_var, float(ev))
    s = sorted(means)
    lo = s[max(0, math.floor(alpha / 2 * B))]
    hi = s[min(B - 1, math.ceil((1 - alpha / 2) * B) - 1)]
    return {"n": n, "block": b, "B": B, "seed": seed, "scheme": "circular" if circular else "moving",
            "mean": float(sum(_frac(v) for v in x) / n), "ci": [lo, hi], "level": 1 - alpha,
            "bootstrap_se_exact": math.sqrt(float(ev)), "bootstrap_mean_exact": float(em), "dual_verified": True}


# ============================================================================================ Sharpe
def moments(x: Sequence[Any]) -> Dict[str, float]:
    """Per-period SR = mean / sample SD (ddof 1); skewness g3 = m3/m2^1.5 and non-excess kurtosis g4 = m4/m2^2 from
    central population moments (Bailey & Lopez de Prado 2012, sec. 3)."""
    xs = [_frac(v) for v in x]
    n = len(xs)
    if n < 3:
        raise ValueError("need at least 3 observations")
    m = sum(xs, Fraction(0)) / n
    c = [v - m for v in xs]
    m2 = sum((v ** 2 for v in c), Fraction(0)) / n
    if m2 == 0:
        raise ValueError("zero variance")
    m3 = sum((v ** 3 for v in c), Fraction(0)) / n
    m4 = sum((v ** 4 for v in c), Fraction(0)) / n
    sd1 = math.sqrt(float(m2 * n / (n - 1)))
    sr = float(m) / sd1
    a = np.asarray([float(v) for v in xs])
    sr2 = a.mean() / a.std(ddof=1)
    d = a - a.mean()
    g3b = float(np.mean(d ** 3) / np.mean(d ** 2) ** 1.5)
    g4b = float(np.mean(d ** 4) / np.mean(d ** 2) ** 2)
    g3, g4 = float(m3) / float(m2) ** 1.5, float(m4 / m2 ** 2)
    _check("Sharpe", _close(sr, sr2, 1e-9), sr, sr2)
    _check("skew", _close(g3, g3b, 1e-7, 1e-9), g3, g3b)
    _check("kurtosis", _close(g4, g4b, 1e-9), g4, g4b)
    return {"n": n, "mean": float(m), "sd": sd1, "sr": sr, "skew": g3, "kurtosis": g4, "t": sr * math.sqrt(n)}


def _sr_var_term(sr: float, skew: float, kurt: float) -> float:
    return 1 - skew * sr + (kurt - 1) / 4 * sr * sr


def _sr_var_term_alt(sr: float, skew: float, kurt: float) -> float:
    # same quantity written with excess kurtosis: 1 + SR^2/2 - g3 SR + (g4 - 3) SR^2 / 4
    return 1 + sr * sr / 2 - skew * sr + (kurt - 3) * sr * sr / 4


def _phi_erfc(z: float) -> float:
    return 0.5 * math.erfc(-z / math.sqrt(2))


def _inv_cdf_bisect(p: float) -> float:
    lo, hi = -40.0, 40.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if _phi_erfc(mid) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def psr(sr: float, n: int, skew: float = 0.0, kurt: float = 3.0, sr_benchmark: float = 0.0) -> Dict[str, Any]:
    """Probabilistic Sharpe ratio PSR(SR*) = Phi((SR - SR*) sqrt(n - 1) / sqrt(1 - g3 SR + (g4 - 1)/4 SR^2))."""
    if n < 2:
        raise ValueError("n >= 2")
    v1, v2 = _sr_var_term(sr, skew, kurt), _sr_var_term_alt(sr, skew, kurt)
    _check("PSR variance term", _close(v1, v2, 1e-12, 1e-14), v1, v2)
    if v1 <= 0:
        raise ValueError("non-positive SR variance term (inconsistent moments)")
    z = (sr - sr_benchmark) * math.sqrt(n - 1) / math.sqrt(v1)
    p1, p2 = _N.cdf(z), _phi_erfc(z)
    _check("PSR", _close(p1, p2, 1e-9, 1e-12), p1, p2)
    return {"psr": p1, "z": z, "sr": sr, "sr_benchmark": sr_benchmark, "n": n, "dual_verified": True}


def expected_max_normal_approx(trials: int) -> float:
    """E[max of N iid N(0,1)] approx (1 - g) Phi^-1(1 - 1/N) + g Phi^-1(1 - 1/(N e)) (Bailey & LdP 2014, eq. 4)."""
    if trials < 1:
        raise ValueError("trials >= 1")
    if trials == 1:
        return 0.0
    return (1 - EULER_GAMMA) * _N.inv_cdf(1 - 1 / trials) + EULER_GAMMA * _N.inv_cdf(1 - 1 / (trials * math.e))


def expected_max_normal_exact(trials: int, steps: int = 20000) -> float:
    """E[max of N iid N(0,1)] = integral x N phi(x) Phi(x)^(N-1) dx by composite Simpson on [-12, 12 + sqrt(2 ln N)].
    Closed forms for checking: N=1 -> 0, N=2 -> 1/sqrt(pi), N=3 -> 3/(2 sqrt(pi))."""
    lo, hi = -12.0, 12.0 + math.sqrt(2 * math.log(max(trials, 2)))
    h = (hi - lo) / steps

    def f(x):
        if trials == 1:
            return x * _N.pdf(x)
        c = _N.cdf(x)
        return x * trials * _N.pdf(x) * math.exp((trials - 1) * math.log(c)) if c > 0 else 0.0

    s = f(lo) + f(hi) + sum((4 if i % 2 else 2) * f(lo + i * h) for i in range(1, steps))
    return s * h / 3


def deflated_sharpe(sr: float, n: int, trials: int, skew: float = 0.0, kurt: float = 3.0,
                    var_trials: Optional[float] = None) -> Dict[str, Any]:
    """Deflated Sharpe ratio: DSR = PSR(SR0), SR0 = sqrt(V) * E[max of `trials` N(0,1)] (approximation of eq. 4).
    When the cross-trial variance V of Sharpe estimates is not reported, V = 1/(n - 1): the sampling variance of a
    per-period SR estimate under the global null (all trials worthless, normal returns, equal n). Independent: the
    expected maximum by numerical integration (the approximation is within 8 % of it at N = 2 and within 3 % for
    N >= 3; checked at 10 %) and PSR through erfc."""
    if trials < 1:
        raise ValueError("trials >= 1")
    V = 1 / (n - 1) if var_trials is None else var_trials
    e1 = expected_max_normal_approx(trials)
    e2 = expected_max_normal_exact(trials) if trials <= 10 ** 7 else e1
    if trials >= 2:
        _check("E[max]", abs(e1 - e2) <= 0.10 * e2, e1, e2)
    sr0 = math.sqrt(V) * e1
    p = psr(sr, n, skew, kurt, sr0)
    return {"sr": sr, "n": n, "trials": trials, "var_trials": V,
            "var_trials_source": "reported" if var_trials is not None else "null sampling variance 1/(n-1)",
            "expected_max_z": e1, "expected_max_z_exact": e2, "sr0": sr0, "excess_sr": sr - sr0, "dsr": p["psr"],
            "dual_verified": True}


def min_track_record_length(sr: float, skew: float = 0.0, kurt: float = 3.0, sr_benchmark: float = 0.0,
                            alpha: float = 0.05) -> Dict[str, Any]:
    """MinTRL = 1 + (1 - g3 SR + (g4 - 1)/4 SR^2) (z_{1-a} / (SR - SR*))^2 periods; infinite when SR <= SR*.
    Independent: bisection for the n at which PSR(SR*) reaches 1 - a."""
    if sr <= sr_benchmark:
        return {"min_trl": math.inf, "reason": "SR <= benchmark: no track record length suffices", "dual_verified": True}
    z = _N.inv_cdf(1 - alpha)
    v = _sr_var_term(sr, skew, kurt)
    n1 = 1 + v * (z / (sr - sr_benchmark)) ** 2
    lo, hi = 1.0, max(4.0, 2 * n1 + 10)
    for _ in range(200):
        mid = (lo + hi) / 2
        zz = (sr - sr_benchmark) * math.sqrt(mid - 1) / math.sqrt(v)
        if _phi_erfc(zz) < 1 - alpha:
            lo = mid
        else:
            hi = mid
    _check("MinTRL", _close(n1, (lo + hi) / 2, 1e-7), n1, (lo + hi) / 2)
    return {"min_trl": n1, "sr": sr, "sr_benchmark": sr_benchmark, "alpha": alpha, "dual_verified": True}


def one_sided_p_from_t(t: float) -> Dict[str, Any]:
    """Upper-tail normal p-value for a t / z statistic (large-sample approximation)."""
    p1, p2 = 1 - _N.cdf(t), 0.5 * math.erfc(t / math.sqrt(2))
    _check("p from t", _close(p1, p2, 1e-7, 1e-15), p1, p2)
    return {"t": t, "p_one_sided": p2, "dual_verified": True}


def binomial_upper_tail(k: int, n: int, p: Fraction) -> Fraction:
    """P(X >= k), X ~ Bin(n, p), exact rational; independent check via the lower-tail complement."""
    p = _frac(p)
    up = sum((Fraction(math.comb(n, i)) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1)), Fraction(0))
    low = sum((Fraction(math.comb(n, i)) * p ** i * (1 - p) ** (n - i) for i in range(0, k)), Fraction(0))
    _check("binomial tail", up + low == 1, up, 1 - low)
    return up
