"""Statistics and econometrics on small given series: OLS beta, t-statistic of the mean, sample autocorrelation,
AR(1) half-life (given phi or fitted), cointegration hedge ratio and spread residual.

Independent solvers: Cramer's rule on raw-sum normal equations (vs. centred moments), raw-sum expansions of
autocovariances, float ``statistics`` / ``math`` for square roots and logarithms.
"""
from __future__ import annotations

import math
import statistics
from fractions import Fraction

from ..base import QLFamily, QLVariant, band_split, banded, fl, fln, fmt, fsqrt, numsol, pick_symbol, show, split_int

N_RANGE = {"train": (5, 10), "validation": (11, 12), "test": (13, 16)}


def _series(rng, n, scale, places=2, drift=0.0):
    return [Fraction(round(rng.gauss(drift, 1) * scale * 10 ** places), 10 ** places) for _ in range(n)]


def mean(xs):
    return sum(xs) / len(xs)


def cov(x, y):
    mx, my = mean(x), mean(y)
    return sum((a - mx) * (b - my) for a, b in zip(x, y))


def cramer_slope_intercept(x, y):
    n = len(x)
    sx, sy, sxx, sxy = sum(x), sum(y), sum(a * a for a in x), sum(a * b for a, b in zip(x, y))
    det = n * sxx - sx * sx
    return (n * sxy - sx * sy) / det, (sxx * sy - sx * sxy) / det


class OLSBeta(QLVariant):
    name = "stats.ols_beta"
    alt_kind = "exact-cramer"
    cf_keys = ("y[]",)
    templates = (
        "Paired period returns (%) of {sym} and the market index: {sym} = [{y}], market = [{x}]. Estimate the OLS beta of {sym} on the market (with intercept). 4 decimals.",
        "Regress the asset returns y = [{y}] on market returns x = [{x}] (both in %, ordinary least squares with a constant). What is the slope coefficient? Round to 4 dp.",
        "Market returns: [{x}]; {sym} returns over the same periods: [{y}] (percent). Compute beta = Cov(asset, market) / Var(market). 4 decimals.",
        "Estimate the market beta of a coin from these aligned returns in %: coin [{y}], benchmark [{x}]. OLS with intercept; 4 dp.",
    )

    def band_params(self):
        return {"scale": (0.5, 6.0)}

    def sample(self, rng, split):
        n = split_int(rng, split, N_RANGE)
        scale = banded(rng, split, 0.5, 6.0, 2)
        x = _series(rng, n, float(scale))
        b = rng.uniform(0.3, 2.0)
        y = [Fraction(round((float(a) * b + rng.gauss(0, float(scale) * 0.6)) * 100), 100) for a in x]
        return {"scale": scale, "x": x, "y": y, "sym": pick_symbol(rng, split)}

    def valid(self, p):
        return len(set(p["x"])) > 1

    def fields(self, p):
        return {"x": fl(p["x"]), "y": fl(p["y"]), "sym": p["sym"]}

    def solve(self, p):
        x, y = p["x"], p["y"]
        n = len(x)
        mx, my = mean(x), mean(y)
        sxy, sxx = cov(x, y), cov(x, x)
        b = sxy / sxx
        steps = [f"n = {n}; mean(market) = {show(mx)}, mean(asset) = {show(my)}.",
                 f"Σ(x - x̄)(y - ȳ) = {show(sxy)}; Σ(x - x̄)^2 = {show(sxx)}.",
                 f"beta = {show(sxy)} / {show(sxx)} = {show(b)}."]
        return numsol(b, 4, steps, difficulty=2 + (n > 8) + (n > 12), signature=(int(b > 1),))

    def alt(self, p):
        return cramer_slope_intercept(p["x"], p["y"])[0]

    def neg(self, p, sol):
        x, y = p["x"], p["y"]
        out = {}
        if cov(y, y):
            out["INVERTED_RATIO"] = (cov(x, y) / cov(y, y), "beta = Σ(x - x̄)(y - ȳ) / Σ(y - ȳ)^2 (regressed market on asset).")
        return out


class TStatMean(QLVariant):
    name = "stats.tstat_mean"
    cf_keys = ("r[]",)
    templates = (
        "A strategy's daily returns (%) were [{r}]. Test whether the mean return differs from zero: compute t = mean / (s / sqrt(n)) with the sample standard deviation s (n - 1). 3 decimals.",
        "Returns in percent: [{r}]. What is the one-sample t-statistic of the mean against 0 (sample SD, ddof = 1)? Round to 3 dp.",
        "Compute the t-statistic for H0: mean = 0 using the return sample [{r}] (%). Use s with n − 1 in the denominator. 3 decimals.",
        "Given period P&L returns [{r}] in %, report the t-stat of the average return (t = x̄ √n / s, s = sample SD). 3 dp.",
    )

    def band_params(self):
        return {"scale": (0.3, 5.0)}

    def sample(self, rng, split):
        n = split_int(rng, split, N_RANGE)
        scale = banded(rng, split, 0.3, 5.0, 2)
        return {"scale": scale, "r": _series(rng, n, float(scale), drift=rng.uniform(-0.6, 0.9))}

    def valid(self, p):
        return len(set(p["r"])) > 1 and sum(p["r"]) != 0

    def fields(self, p):
        return {"r": fl(p["r"])}

    def solve(self, p):
        r = p["r"]
        n, m = len(r), mean(p["r"])
        var = cov(r, r) / (n - 1)
        s = fsqrt(var)
        t = m * fsqrt(Fraction(n)) / s
        steps = [f"n = {n}; mean = {show(m)}%.", f"Sample variance = Σ(r - r̄)^2/(n - 1) = {show(var)}; s = {show(s)}.",
                 f"t = {show(m)} × sqrt({n}) / {show(s)} = {show(t)}."]
        return numsol(t, 3, steps, irrational=True, difficulty=2 + (n > 8) + (n > 12), signature=(int(t > 0),))

    def alt(self, p):
        r = [float(x) for x in p["r"]]
        return statistics.fmean(r) / (statistics.stdev(r) / math.sqrt(len(r)))

    def neg(self, p, sol):
        r = p["r"]
        n, m = len(r), mean(r)
        s = fsqrt(cov(r, r) / (n - 1))
        sp = fsqrt(cov(r, r) / n)
        return {"OFF_BY_ONE": (m * fsqrt(Fraction(n)) / sp, f"Population SD used: s = sqrt(Σ(r - r̄)^2 / {n}) = {show(sp)}."),
                "MISSING_TERM": (m / s, "t = mean / s (no sqrt(n) factor).")}


class Autocorr(QLVariant):
    name = "stats.autocorr"
    alt_kind = "exact-raw-sums"
    cf_keys = ("k", "r[]")
    templates = (
        "Hourly returns (%): [{r}]. Compute the lag-{k} sample autocorrelation r_{k} = Σ_(t>{k}) (x_t - x̄)(x_(t-{k}) - x̄) / Σ_t (x_t - x̄)^2. 4 decimals.",
        "For the series [{r}], what is the sample autocorrelation at lag {k} (full-sample mean, denominator = total sum of squared deviations)? 4 dp.",
        "Estimate ρ({k}) of the return series [{r}] using the standard sample ACF estimator (numerator over the n − {k} overlapping pairs, denominator over all n terms). Round to 4 decimals.",
        "Lag-{k} autocorrelation (standard ACF, centred on the full-sample mean) of [{r}]? Report to 4 dp.",
    )

    def band_params(self):
        return {"scale": (0.2, 4.0)}

    def sample(self, rng, split):
        n = split_int(rng, split, {"train": (6, 12), "validation": (13, 14), "test": (15, 18)})
        scale = banded(rng, split, 0.2, 4.0, 2)
        phi = rng.uniform(-0.6, 0.8)
        x, prev = [], 0.0
        for _ in range(n):
            prev = phi * prev + rng.gauss(0, float(scale))
            x.append(Fraction(round(prev * 100), 100))
        return {"scale": scale, "r": x, "k": rng.choice([1, 1, 1, 2, 3])}

    def valid(self, p):
        return len(set(p["r"])) > 1 and 1 <= p["k"] < len(p["r"]) - 2

    def fields(self, p):
        return {"r": fl(p["r"]), "k": p["k"]}

    def value(self, r, k):
        m = mean(r)
        num = sum((r[t] - m) * (r[t - k] - m) for t in range(k, len(r)))
        return num / sum((x - m) ** 2 for x in r)

    def solve(self, p):
        r, k = p["r"], p["k"]
        m = mean(r)
        num = sum((r[t] - m) * (r[t - k] - m) for t in range(k, len(r)))
        den = sum((x - m) ** 2 for x in r)
        steps = [f"n = {len(r)}, mean = {show(m)}.", f"Numerator over {len(r) - k} lagged pairs: {show(num)}.",
                 f"Denominator Σ(x - x̄)^2 = {show(den)}.", f"r_{k} = {show(num / den)}."]
        return numsol(num / den, 4, steps, difficulty=2 + (k > 1) + (len(r) > 10), signature=(k,))

    def alt(self, p):
        r, k = p["r"], p["k"]
        n, s = len(r), sum(r)
        m = s / n
        # expand Σ (a - m)(b - m) = Σab - m(Σa + Σb) + (n-k) m^2
        a, b = r[k:], r[:n - k]
        num = sum(x * y for x, y in zip(a, b)) - m * (sum(a) + sum(b)) + (n - k) * m * m
        den = sum(x * x for x in r) - s * s / n
        return num / den

    def neg(self, p, sol):
        r, k = p["r"], p["k"]
        out = {}
        if k + 1 < len(r) - 1:
            out["OFF_BY_ONE"] = (self.value(r, k + 1), f"Pairs taken at lag {k + 1} instead of {k}.")
        return out


class AR1HalfLife(QLVariant):
    name = "stats.ar1_halflife"
    nonneg = True
    cf_keys = ("phi",)
    templates = (
        "A spread follows an AR(1) process s_t = φ s_(t-1) + ε_t with φ = {phi} per {unit}. What is the half-life of a deviation, in {unit}s? 2 decimals.",
        "Mean-reverting basis modelled as AR(1) with coefficient {phi} ({unit}ly data). Compute the half-life ln(0.5)/ln(φ) in {unit}s, to 2 dp.",
        "Estimated AR(1) persistence of a pair spread: φ = {phi} per {unit}. How many {unit}s until half of a shock has decayed? Round to 2 decimals.",
        "Half-life (in {unit}s, 2 dp) of an AR(1) deviation with autoregressive coefficient {phi}?",
    )

    def band_params(self):
        return {"phi": (0.3, 0.995)}

    def sample(self, rng, split):
        return {"phi": banded(rng, split, 0.3, 0.995, 3), "unit": rng.choice(["day", "hour", "bar"])}

    def valid(self, p):
        return 0 < p["phi"] < 1 and band_split(p["phi"], 0.3, 0.995) is not None

    def fields(self, p):
        return {"phi": fmt(p["phi"]), "unit": p["unit"]}

    def solve(self, p):
        phi = p["phi"]
        h = fln(Fraction(1, 2)) / fln(phi)
        steps = [f"Deviation decays as φ^t; solve φ^h = 0.5.", f"h = ln(0.5) / ln({fmt(phi)}) = {show(fln(Fraction(1, 2)))} / {show(fln(phi))} = {show(h)}."]
        return numsol(h, 2, steps, irrational=True, unit=None, difficulty=2, signature=(int(phi > Fraction(9, 10)),))

    def alt(self, p):
        return -math.log(2) / math.log(float(p["phi"]))

    def neg(self, p, sol):
        phi = p["phi"]
        return {"WRONG_FORMULA": (fln(Fraction(2)) / (1 - phi), "Half-life approximated as ln 2 / (1 - φ)."),
                "SIGN_ERROR": (-fln(Fraction(1, 2)) / fln(phi), "h = ln(2)/ln(φ).")}


class AR1FitHalfLife(QLVariant):
    name = "stats.ar1_fit_halflife"
    nonneg = True
    cf_keys = ("s[]",)
    templates = (
        "Daily spread values: [{s}]. Fit s_t = a + φ s_(t-1) by OLS (with intercept) and report the half-life -ln(2)/ln(φ) in days, to 2 decimals.",
        "A pair spread was observed as [{s}]. Estimate the AR(1) coefficient by regressing s_t on s_(t-1) with a constant, then compute the half-life of mean reversion in periods (2 dp).",
        "From the spread series [{s}], regress each value on its predecessor (OLS, intercept included) and convert φ into a half-life ln(0.5)/ln(φ). 2 decimals.",
        "Spread observations [{s}]: OLS of s_t on (1, s_(t-1)) gives φ; what half-life in periods does it imply? Round to 2 dp.",
    )

    def band_params(self):
        return {"phi0": (0.3, 0.95)}

    def sample(self, rng, split):
        n = split_int(rng, split, {"train": (8, 14), "validation": (15, 16), "test": (17, 20)})
        phi0 = banded(rng, split, 0.3, 0.95, 3)
        x, prev = [], rng.uniform(-3, 3)
        for _ in range(n):
            prev = float(phi0) * prev + rng.gauss(0, 1)
            x.append(Fraction(round(prev * 100), 100))
        return {"phi0": phi0, "s": x}

    def phi(self, p):
        x, y = p["s"][:-1], p["s"][1:]
        return cov(x, y) / cov(x, x)

    def valid(self, p):
        if len(set(p["s"][:-1])) < 2:
            return False
        ph = self.phi(p)
        return Fraction(1, 20) < ph < Fraction(99, 100)

    def fields(self, p):
        return {"s": fl(p["s"])}

    def solve(self, p):
        ph = self.phi(p)
        h = -fln(Fraction(2)) / fln(ph)
        x, y = p["s"][:-1], p["s"][1:]
        steps = [f"Pairs (s_(t-1), s_t): {len(x)}; mean(s_(t-1)) = {show(mean(x))}, mean(s_t) = {show(mean(y))}.",
                 f"φ = Σ(x - x̄)(y - ȳ) / Σ(x - x̄)^2 = {show(cov(x, y))} / {show(cov(x, x))} = {show(ph)}.",
                 f"Half-life = -ln 2 / ln φ = {show(h)}."]
        return numsol(h, 2, steps, irrational=True, difficulty=4 + (len(p["s"]) > 14), signature=(len(p["s"]) // 5,))

    def alt(self, p):
        b, _ = cramer_slope_intercept(p["s"][:-1], p["s"][1:])
        return -math.log(2) / math.log(float(b))

    def neg(self, p, sol):
        ph = self.phi(p)
        return {"WRONG_FORMULA": (fln(Fraction(2)) / (1 - ph), "Half-life approximated as ln 2 / (1 - φ).")}


class HedgeRatio(QLVariant):
    name = "stats.hedge_ratio"
    alt_kind = "exact-cramer"
    cf_keys = ("y[]",)
    templates = (
        "Prices of {a} (y) and {b} (x) on the same days: y = [{y}], x = [{x}]. For a cointegration-style pair, estimate the hedge ratio β from the OLS regression y = α + β x. {ask}",
        "Engle–Granger first step: regress {a} prices [{y}] on {b} prices [{x}] with an intercept. {ask}",
        "Pair trade between {a} and {b}. Observed prices: {a} [{y}], {b} [{x}]. Fit y = α + βx by least squares. {ask}",
        "Estimate the static hedge for long {a} / short {b} from prices y = [{y}] and x = [{x}] via OLS with intercept. {ask}",
    )
    ASK = {"beta": "Report β to 4 decimals.", "resid": "Report the last-day spread residual y_n - α - β x_n to 4 decimals."}

    def band_params(self):
        return {"px": (5.0, 500.0)}

    def sample(self, rng, split):
        n = split_int(rng, split, N_RANGE)
        px = banded(rng, split, 5.0, 500.0, 2)
        beta = rng.uniform(0.4, 2.5)
        x, v = [], float(px)
        for _ in range(n):
            v *= 1 + rng.gauss(0, 0.02)
            x.append(Fraction(round(v * 100), 100))
        y = [Fraction(round((float(a) * beta + 3 + rng.gauss(0, float(px) * 0.01)) * 100), 100) for a in x]
        syms = rng.sample(["ALPHA", "BRAVO", "COBALT", "DELTA", "EMBER", "FALCON", "GRANITE", "HARBOR"], 2)
        return {"px": px, "x": x, "y": y, "a": syms[0], "b": syms[1], "ask": rng.choice(["beta", "beta", "resid"])}

    def valid(self, p):
        return len(set(p["x"])) > 1

    def fields(self, p):
        return {"x": fl(p["x"]), "y": fl(p["y"]), "a": p["a"], "b": p["b"], "ask": self.ASK[p["ask"]]}

    def solve(self, p):
        x, y = p["x"], p["y"]
        b = cov(x, y) / cov(x, x)
        a = mean(y) - b * mean(x)
        steps = [f"x̄ = {show(mean(x))}, ȳ = {show(mean(y))}.",
                 f"β = Σ(x - x̄)(y - ȳ)/Σ(x - x̄)^2 = {show(cov(x, y))} / {show(cov(x, x))} = {show(b)}.",
                 f"α = ȳ - β x̄ = {show(a)}."]
        if p["ask"] == "beta":
            return numsol(b, 4, steps, difficulty=3 + (len(x) > 10), signature=("beta",))
        e = y[-1] - a - b * x[-1]
        steps.append(f"Residual on the last day: {fmt(y[-1])} - {show(a)} - {show(b)} × {fmt(x[-1])} = {show(e)}.")
        return numsol(e, 4, steps, difficulty=4 + (len(x) > 10), signature=("resid",))

    def alt(self, p):
        b, a = cramer_slope_intercept(p["x"], p["y"])
        return b if p["ask"] == "beta" else p["y"][-1] - a - b * p["x"][-1]

    def neg(self, p, sol):
        x, y = p["x"], p["y"]
        if p["ask"] == "beta":
            return {"INVERTED_RATIO": (cov(x, y) / cov(y, y), "β = Σ(x - x̄)(y - ȳ)/Σ(y - ȳ)^2 (x regressed on y)."),
                    "MISSING_TERM": (sum(a * b for a, b in zip(x, y)) / sum(a * a for a in x), "β = Σxy / Σx^2 (regression without intercept).")}
        b = cov(x, y) / cov(x, x)
        a = mean(y) - b * mean(x)
        return {"MISSING_TERM": (y[-1] - b * x[-1], "Residual = y_n - β x_n (intercept dropped).")}


class Stats(QLFamily):
    name = "ql_stats"
    description = "statistics and econometrics"
    variants = (OLSBeta(), TStatMean(), Autocorr(), AR1HalfLife(), AR1FitHalfLife(), HedgeRatio())
