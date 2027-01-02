"""Scientific hypothesis evaluation on experimental data: frequentist tests, Bayes factors, confounding checks.

Math.
  * Welch t-test: t = (mean_x - mean_y) / sqrt(s_x^2/n_x + s_y^2/n_y), Welch-Satterthwaite
    df = (a+b)^2 / (a^2/(n_x-1) + b^2/(n_y-1)) with a = s_x^2/n_x, b = s_y^2/n_y; two-sided p = 2 P(T_df > |t|).
  * Chi-square independence: X^2 = sum (O-E)^2/E, E_ij = r_i c_j / N, df = (R-1)(C-1).
  * OLS y = a + b x: b = Sxy/Sxx, se(b) = sqrt(RSS/(n-2) / Sxx), CI = b +- t_{n-2,1-alpha/2} se(b).
  * Bayes factors. Binomial: H0 p=p0 vs H1 p ~ Beta(a,b):  BF10 = B(k+a, n-k+b) / B(a,b) / (p0^k (1-p0)^(n-k)) (exact).
    Two-sample means: BIC approximation BF10 ~= exp((BIC_0 - BIC_1)/2) with Gaussian likelihoods (unit-information
    prior, Schwarz/Kass-Raftery); |log BF| < log 3 is "anecdotal".
  * Confounding / Simpson's paradox: for binary treatment T, outcome Y and stratum Z, compare the pooled risk
    difference RD = P(Y|T=1) - P(Y|T=0) with the stratum-specific RD_z and the Mantel-Haenszel common odds ratio
    OR_MH = sum_z a_z d_z / n_z  /  sum_z b_z c_z / n_z.  A reversal (sign(RD) != sign(log OR_MH), with every
    stratum agreeing with OR_MH) is flagged as Simpson's paradox: the pooled association is confounded by Z.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import special, stats


@dataclass
class TestResult:
    test: str
    statistic: float
    p_value: float
    effect: float
    ci: Optional[Tuple[float, float]] = None
    extra: Dict[str, Any] = field(default_factory=dict)


def welch_t(x: Sequence[float], y: Sequence[float]) -> TestResult:
    x, y = np.asarray(x, float), np.asarray(y, float)
    a, b = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y)
    t = (x.mean() - y.mean()) / math.sqrt(a + b)
    df = (a + b) ** 2 / (a ** 2 / (len(x) - 1) + b ** 2 / (len(y) - 1))
    p = 2 * stats.t.sf(abs(t), df)
    sp = math.sqrt(((len(x) - 1) * x.var(ddof=1) + (len(y) - 1) * y.var(ddof=1)) / (len(x) + len(y) - 2))
    half = stats.t.ppf(0.975, df) * math.sqrt(a + b)
    diff = x.mean() - y.mean()
    return TestResult("welch_t", float(t), float(p), float(diff / sp), (diff - half, diff + half), {"df": df, "diff": diff})


def chi2_independence(table: Sequence[Sequence[float]]) -> TestResult:
    O = np.asarray(table, float)
    E = O.sum(1, keepdims=True) * O.sum(0, keepdims=True) / O.sum()
    x2 = float(((O - E) ** 2 / E).sum())
    df = (O.shape[0] - 1) * (O.shape[1] - 1)
    v = math.sqrt(x2 / (O.sum() * (min(O.shape) - 1)))      # Cramer's V
    return TestResult("chi2", x2, float(stats.chi2.sf(x2, df)), v, None, {"df": df, "expected": E.tolist()})


def ols(x: Sequence[float], y: Sequence[float], alpha: float = 0.05) -> TestResult:
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    sxx = ((x - x.mean()) ** 2).sum()
    b = ((x - x.mean()) * (y - y.mean())).sum() / sxx
    a = y.mean() - b * x.mean()
    rss = ((y - a - b * x) ** 2).sum()
    se = math.sqrt(rss / (n - 2) / sxx)
    t = b / se
    q = stats.t.ppf(1 - alpha / 2, n - 2)
    r2 = 1 - rss / ((y - y.mean()) ** 2).sum()
    return TestResult("ols", float(t), float(2 * stats.t.sf(abs(t), n - 2)), float(b), (b - q * se, b + q * se),
                      {"intercept": a, "se": se, "r2": r2})


def bf_binomial(k: int, n: int, p0: float = 0.5, a: float = 1.0, b: float = 1.0) -> float:
    """Exact BF10 for H1: p ~ Beta(a,b) vs H0: p = p0."""
    log_m1 = special.betaln(k + a, n - k + b) - special.betaln(a, b)
    log_m0 = k * math.log(p0) + (n - k) * math.log(1 - p0)
    return float(math.exp(log_m1 - log_m0))


def bf_two_sample_bic(x: Sequence[float], y: Sequence[float]) -> float:
    """BF10 (different means vs common mean, common variance) by the BIC approximation."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    z = np.concatenate([x, y])
    n = len(z)
    rss0 = ((z - z.mean()) ** 2).sum()
    rss1 = ((x - x.mean()) ** 2).sum() + ((y - y.mean()) ** 2).sum()
    bic0 = n * math.log(rss0 / n) + 2 * math.log(n)
    bic1 = n * math.log(rss1 / n) + 3 * math.log(n)
    return float(math.exp(np.clip((bic0 - bic1) / 2, -700, 700)))


# ------------------------------------------------------------------ confounding
@dataclass
class SimpsonReport:
    paradox: bool
    pooled_rd: float
    strata_rd: List[float]
    or_mh: float
    detail: str = ""


def stratified_analysis(t: Sequence[int], y: Sequence[int], z: Sequence[Any]) -> SimpsonReport:
    t, y, z = np.asarray(t), np.asarray(y), np.asarray(z)

    def rd(mask: np.ndarray) -> float:
        a, b = y[mask & (t == 1)], y[mask & (t == 0)]
        return float(a.mean() - b.mean()) if len(a) and len(b) else 0.0

    pooled = rd(np.ones(len(t), bool))
    srd, num, den = [], 0.0, 0.0
    for lev in sorted(set(z.tolist())):
        m = z == lev
        A = ((t == 1) & (y == 1) & m).sum() + .5
        B = ((t == 1) & (y == 0) & m).sum() + .5
        C = ((t == 0) & (y == 1) & m).sum() + .5
        D = ((t == 0) & (y == 0) & m).sum() + .5
        nz = A + B + C + D
        num += A * D / nz
        den += B * C / nz
        srd.append(rd(m))
    or_mh = num / den
    lor = math.log(or_mh)
    strata_agree = all(np.sign(r) == np.sign(lor) for r in srd if abs(r) > 1e-12)
    paradox = bool(abs(pooled) > 0.02 and abs(lor) > 0.1 and np.sign(pooled) != np.sign(lor) and strata_agree)
    return SimpsonReport(paradox, pooled, srd, float(or_mh),
                         "pooled association reverses within strata" if paradox else "no reversal")


# ------------------------------------------------------------------ hypothesis evaluation
@dataclass
class Hypothesis:
    """kind: 'difference' (group a > b / != b), 'association' (categorical), 'trend' (y increases with x),
    'proportion' (rate != p0). direction: +1 (increase / greater), -1, or 0 (two-sided)."""
    kind: str
    direction: int = 0
    p0: float = 0.5


@dataclass
class Evaluation:
    verdict: str                 # supported | refuted | inconclusive
    result: TestResult
    bayes_factor: Optional[float] = None
    confounded: Optional[bool] = None
    notes: List[str] = field(default_factory=list)


def evaluate(h: Hypothesis, data: Dict[str, Any], alpha: float = 0.05) -> Evaluation:
    """Pick the test from the hypothesis kind, apply it, combine with a Bayes factor and a confounding check.
    'refuted' means a significant effect in the OPPOSITE direction (or, for directional hypotheses checked
    against strata, a Simpson reversal); a non-significant result is 'inconclusive' (absence of evidence)."""
    notes: List[str] = []
    bf = None
    conf = None
    if h.kind == "difference":
        r = welch_t(data["a"], data["b"])
        bf = bf_two_sample_bic(data["a"], data["b"])
        sign = np.sign(r.extra["diff"])
    elif h.kind == "trend":
        r = ols(data["x"], data["y"], alpha)
        sign = np.sign(r.effect)
    elif h.kind == "association":
        r = chi2_independence(data["table"])
        sign = 1
    elif h.kind == "proportion":
        k, n = int(data["k"]), int(data["n"])
        p = float(stats.binomtest(k, n, h.p0).pvalue)
        r = TestResult("binomial", float(k / n), p, float(k / n - h.p0))
        bf = bf_binomial(k, n, h.p0)
        sign = np.sign(k / n - h.p0)
    elif h.kind == "treatment":       # binary treatment/outcome with optional strata
        t, y = np.asarray(data["t"]), np.asarray(data["y"])
        tab = [[((t == 1) & (y == 1)).sum(), ((t == 1) & (y == 0)).sum()], [((t == 0) & (y == 1)).sum(), ((t == 0) & (y == 0)).sum()]]
        r = chi2_independence(tab)
        rd = y[t == 1].mean() - y[t == 0].mean()
        sign = np.sign(rd)
        if "z" in data:
            s = stratified_analysis(t, y, data["z"])
            conf = s.paradox
            if s.paradox:
                notes.append(f"Simpson reversal: pooled RD={s.pooled_rd:+.3f}, OR_MH={s.or_mh:.2f}")
                sign = np.sign(math.log(s.or_mh))
    else:
        raise ValueError(h.kind)
    sig = r.p_value < alpha
    if conf:
        sig = True
    if not sig:
        verdict = "inconclusive"
    elif h.direction == 0 or sign == h.direction:
        verdict = "supported"
    else:
        verdict = "refuted"
    return Evaluation(verdict, r, bf, conf, notes)


# ------------------------------------------------------------------ synthetic data with ground truth
def make_difference(effect: float, n: int, rng: np.random.Generator) -> Dict[str, Any]:
    return {"a": rng.normal(effect, 1.0, n), "b": rng.normal(0.0, 1.0, n)}


def make_trend(slope: float, n: int, rng: np.random.Generator) -> Dict[str, Any]:
    x = rng.uniform(0, 10, n)
    return {"x": x, "y": 2 + slope * x + rng.normal(0, 2.0, n)}


def make_simpson(paradox: bool, n: int, rng: np.random.Generator) -> Dict[str, Any]:
    """Treatment truly helps (+0.1 within each stratum). With paradox=True, sicker patients (z=1, low baseline
    recovery) are much more likely to be treated, which reverses the pooled association."""
    z = rng.binomial(1, 0.5, n)
    if paradox:
        pt = np.where(z == 1, 0.85, 0.15)
    else:
        pt = np.full(n, 0.5)
    t = rng.binomial(1, pt)
    base = np.where(z == 1, 0.2, 0.8)
    y = rng.binomial(1, np.clip(base + 0.1 * t, 0, 1))
    return {"t": t, "y": y, "z": z}
