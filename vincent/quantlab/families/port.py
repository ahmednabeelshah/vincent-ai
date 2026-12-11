"""Portfolio construction: two-asset minimum-variance weights, two-asset equal-risk-contribution (risk parity)
weights, portfolio volatility (2 or 3 assets), and risk-contribution share (held out).

Independent solvers: inverse-covariance formula Σ⁻¹1 / 1ᵀΣ⁻¹1 (min-variance), bisection on the risk-contribution
balance in floats (risk parity), float matrix products (portfolio vol).
"""
from __future__ import annotations

import math
from fractions import Fraction

from ..base import QLFamily, QLVariant, band_split, banded, banded_int, fmt, fsqrt, numsol, show


def _pairs(n):
    return [(i, j) for i in range(n) for j in range(i + 1, n)]


def _two(rng, split):
    s1 = banded_int(rng, split, 5.0, 150.0)
    s2 = Fraction(rng.randint(5, 150))
    rho = Fraction(rng.randint(-80, 90), 100)
    return {"s1": s1, "s2": s2, "rho": rho}


class MinVar(QLVariant):
    name = "port.minvar"
    alt_kind = "exact-inverse-covariance"
    cf_keys = ("rho", "s2")
    templates = (
        "Two assets: A with volatility {s1}% and B with volatility {s2}%, correlation {rho}. Fully invested, long/short allowed. What weight in A minimizes portfolio variance? Answer in %, 2 decimals.",
        "Minimum-variance two-asset portfolio: σ_A = {s1}%, σ_B = {s2}%, ρ = {rho}. Weights sum to 1 (shorting allowed). Weight of A in percent, 2 dp?",
        "Compute w_A = (σ_B² - ρσ_Aσ_B) / (σ_A² + σ_B² - 2ρσ_Aσ_B) for σ_A = {s1}%, σ_B = {s2}%, ρ = {rho}. Report in %, 2 decimals.",
        "Global minimum-variance mix of two coins (vols {s1}% and {s2}%, correlation {rho}): share of the first coin in %, 2 dp?",
    )

    def band_params(self):
        return {"s1": (5.0, 150.0)}

    def sample(self, rng, split):
        return _two(rng, split)

    def valid(self, p):
        a, b, r = p["s1"], p["s2"], p["rho"]
        return a > 0 and b > 0 and -1 < r < 1 and a * a + b * b - 2 * r * a * b != 0 and band_split(a, 5.0, 150.0) is not None

    def fields(self, p):
        return {"s1": fmt(p["s1"]), "s2": fmt(p["s2"]), "rho": fmt(p["rho"])}

    def solve(self, p):
        a, b, r = p["s1"], p["s2"], p["rho"]
        num, den = b * b - r * a * b, a * a + b * b - 2 * r * a * b
        w = num / den * 100
        steps = [f"σ_A² = {fmt(a * a)}, σ_B² = {fmt(b * b)}, cov = ρσ_Aσ_B = {fmt(r * a * b)}.",
                 f"w_A = ({fmt(b * b)} - {fmt(r * a * b)}) / ({fmt(a * a)} + {fmt(b * b)} - 2 × {fmt(r * a * b)}) = {fmt(num)} / {fmt(den)} = {show(num / den)}.",
                 f"In percent: {show(w)}%."]
        return numsol(w, 2, steps, unit="%", difficulty=2 + (r < 0) + (w < 0 or w > 100), signature=(int(r > 0),))

    def alt(self, p):
        a, b, r = p["s1"], p["s2"], p["rho"]
        c = r * a * b
        det = a * a * b * b - c * c
        inv = [[b * b / det, -c / det], [-c / det, a * a / det]]
        x = [sum(row) for row in inv]
        return x[0] / sum(x) * 100

    def neg(self, p, sol):
        a, b, r = p["s1"], p["s2"], p["rho"]
        return {"MISSING_TERM": (b * b / (a * a + b * b) * 100, "Correlation ignored: w_A = σ_B²/(σ_A² + σ_B²)."),
                "INVERTED_RATIO": ((a * a - r * a * b) / (a * a + b * b - 2 * r * a * b) * 100, "Numerator built from σ_A instead of σ_B.")}


class RiskParity(QLVariant):
    name = "port.risk_parity"
    nonneg = True
    alt_kind = "float-bisection"
    cf_keys = ("s1", "s2")
    templates = (
        "Equal risk contribution (risk parity) with two long-only assets: volatilities {s1}% and {s2}%, correlation {rho}. Weights sum to 100%. What is the weight of the first asset (%, 2 decimals)?",
        "Two-asset risk parity: σ1 = {s1}%, σ2 = {s2}%, ρ = {rho}. Find w1 such that both assets contribute equally to portfolio variance (w1 + w2 = 1, long only). Report in %, 2 dp.",
        "Allocate between a {s1}%-vol trend sleeve and a {s2}%-vol carry sleeve (correlation {rho}) so that their risk contributions are equal. First sleeve weight in %, 2 decimals?",
        "ERC weights for two assets with vols {s1}% / {s2}% and correlation {rho}: weight of asset 1 (percent, 2 dp)?",
    )

    def band_params(self):
        return {"s1": (5.0, 150.0)}

    def sample(self, rng, split):
        return _two(rng, split)

    def valid(self, p):
        return p["s1"] > 0 and p["s2"] > 0 and -1 < p["rho"] < 1 and band_split(p["s1"], 5.0, 150.0) is not None

    fields = MinVar.fields

    def solve(self, p):
        a, b = p["s1"], p["s2"]
        w = b / (a + b) * 100
        steps = ["With two assets, RC1 = w1(w1σ1² + w2ρσ1σ2) and RC2 = w2(w2σ2² + w1ρσ1σ2) are equal exactly when w1σ1 = w2σ2;",
                 "the correlation term is common to both and cancels.",
                 f"w1 = σ2/(σ1 + σ2) = {fmt(b)}/({fmt(a)} + {fmt(b)}) = {show(b / (a + b))} = {show(w)}%."]
        return numsol(w, 2, steps, unit="%", difficulty=3, signature=(int(a > b),), alt_tol="1e-9")

    def alt(self, p):
        a, b, r = float(p["s1"]), float(p["s2"]), float(p["rho"])
        f = lambda w: w * (w * a * a + (1 - w) * r * a * b) - (1 - w) * ((1 - w) * b * b + w * r * a * b)
        lo, hi = 0.0, 1.0
        for _ in range(200):
            mid = (lo + hi) / 2
            if f(mid) < 0:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2 * 100

    def neg(self, p, sol):
        a, b = p["s1"], p["s2"]
        return {"INVERTED_RATIO": (a / (a + b) * 100, "w1 = σ1/(σ1 + σ2)."),
                "WRONG_FORMULA": (b * b / (a * a + b * b) * 100, "Inverse-variance weights used.")}


class PortVol(QLVariant):
    name = "port.vol"
    nonneg = True
    cf_keys = ("w1",)
    templates = (
        "Portfolio weights {w}, annual volatilities {s}, correlations {c}. What is the portfolio's annual volatility in %? 2 decimals.",
        "Compute σ_p = sqrt(wᵀΣw) for weights {w}, vols {s} and pairwise correlations {c}. Answer in %, 2 dp.",
        "A book holds {w} of its capital in assets with vols {s}; correlations: {c}. Portfolio volatility (%, 2 decimals)?",
        "Given weights {w}, individual volatilities {s} and the correlations {c}, find the portfolio standard deviation in percent (2 dp).",
    )

    def band_params(self):
        return {"w1": (0.05, 0.95)}

    def sample(self, rng, split):
        n = 2 if rng.random() < 0.7 else 3
        w1 = banded(rng, split, 0.05, 0.95, 2)
        if n == 2:
            w = [w1, 1 - w1]
        else:
            w2 = Fraction(rng.randint(1, max(1, int((1 - w1) * 100) - 1)), 100)
            w = [w1, w2, 1 - w1 - w2]
        s = [Fraction(rng.randint(5, 120)) for _ in range(n)]
        c = [Fraction(rng.randint(-50, 90), 100) for _ in _pairs(n)]
        return {"w1": w1, "w": w, "s": s, "c": c}

    def valid(self, p):
        n = len(p["w"])
        if any(x <= 0 for x in p["w"]) or sum(p["w"]) != 1:
            return False
        if n == 3:     # correlation matrix must be positive semi-definite
            a, b, c = p["c"]
            if 1 + 2 * a * b * c - a * a - b * b - c * c <= 0:
                return False
        return p["w"][0] == p["w1"]

    def fields(self, p):
        n = len(p["w"])
        names = "ABC"[:n]
        return {"w": ", ".join(f"{names[i]} {fmt(x * 100)}%" for i, x in enumerate(p["w"])),
                "s": ", ".join(f"{names[i]} {fmt(x)}%" for i, x in enumerate(p["s"])),
                "c": ", ".join(f"ρ({names[i]},{names[j]}) = {fmt(v)}" for (i, j), v in zip(_pairs(n), p["c"]))}

    def variance(self, p, corr=True):
        w, s, n = p["w"], p["s"], len(p["w"])
        v = sum(w[i] ** 2 * s[i] ** 2 for i in range(n))
        if corr:
            v += sum(2 * w[i] * w[j] * r * s[i] * s[j] for (i, j), r in zip(_pairs(n), p["c"]))
        return v

    def solve(self, p):
        w, s, n = p["w"], p["s"], len(p["w"])
        own = sum(w[i] ** 2 * s[i] ** 2 for i in range(n))
        v = self.variance(p)
        steps = [f"Own-variance terms Σ w_i² σ_i² = {fmt(own)}.",
                 f"Cross terms Σ 2 w_i w_j ρ_ij σ_i σ_j = {fmt(v - own)}.",
                 f"Variance = {fmt(v)} (%²); σ_p = sqrt({fmt(v)}) = {show(fsqrt(v))}%."]
        return numsol(fsqrt(v), 2, steps, irrational=True, unit="%", difficulty=2 + 2 * (n == 3), signature=(n,))

    def alt(self, p):
        n = len(p["w"])
        cm = dict(zip(_pairs(n), p["c"]))
        C = [[1.0 if i == j else float(cm[(min(i, j), max(i, j))]) for j in range(n)] for i in range(n)]
        S = [[C[i][j] * float(p["s"][i]) * float(p["s"][j]) for j in range(n)] for i in range(n)]
        w = [float(x) for x in p["w"]]
        return math.sqrt(sum(w[i] * S[i][j] * w[j] for i in range(n) for j in range(n)))

    def neg(self, p, sol):
        out = {"MISSING_TERM": (fsqrt(self.variance(p, corr=False)), "Correlation terms dropped.")}
        out["WRONG_FORMULA"] = (sum(a * b for a, b in zip(p["w"], p["s"])), "Weighted average of the volatilities.")
        return out


class RiskShare(QLVariant):
    name = "port.risk_share"
    holdout = True
    alt_kind = "exact-euler"
    templates = (
        "Two-asset portfolio: weights {w1}% / {w2}%, vols {s1}% / {s2}%, correlation {rho}. What share (%) of total portfolio variance comes from the first asset (Euler risk contribution w1(Σw)_1 / wᵀΣw)? 2 decimals.",
        "Risk decomposition: w = ({w1}%, {w2}%), σ = ({s1}%, {s2}%), ρ = {rho}. Percentage risk contribution of asset 1, 2 dp?",
        "Compute asset 1's fraction of portfolio variance (Euler allocation) for weights {w1}%/{w2}%, vols {s1}%/{s2}%, correlation {rho}. 2 decimals, in %.",
    )

    def sample(self, rng, split):
        w1 = Fraction(rng.randint(10, 90), 100)
        return {"w1": w1, "w2": 1 - w1, "s1": Fraction(rng.randint(5, 120)), "s2": Fraction(rng.randint(5, 120)),
                "rho": Fraction(rng.randint(-50, 90), 100)}

    def fields(self, p):
        return {"w1": fmt(p["w1"] * 100), "w2": fmt(p["w2"] * 100), "s1": fmt(p["s1"]), "s2": fmt(p["s2"]), "rho": fmt(p["rho"])}

    def solve(self, p):
        w1, w2, a, b, r = p["w1"], p["w2"], p["s1"], p["s2"], p["rho"]
        m1 = w1 * a * a + w2 * r * a * b
        tot = w1 * w1 * a * a + w2 * w2 * b * b + 2 * w1 * w2 * r * a * b
        v = w1 * m1 / tot * 100
        steps = [f"(Σw)_1 = w1σ1² + w2ρσ1σ2 = {fmt(m1)}.", f"Total variance = {fmt(tot)}.",
                 f"Share = w1 (Σw)_1 / total = {fmt(w1 * m1)} / {fmt(tot)} = {show(v)}%."]
        return numsol(v, 2, steps, unit="%", difficulty=4)

    def alt(self, p):
        w1, w2, a, b, r = p["w1"], p["w2"], p["s1"], p["s2"], p["rho"]
        rc2 = w2 * (w2 * b * b + w1 * r * a * b)
        tot = w1 * w1 * a * a + w2 * w2 * b * b + 2 * w1 * w2 * r * a * b
        return (1 - rc2 / tot) * 100


class Port(QLFamily):
    name = "ql_port"
    description = "portfolio construction"
    variants = (MinVar(), RiskParity(), PortVol(), RiskShare())
