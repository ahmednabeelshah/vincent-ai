"""Risk-adjusted performance on given return series: Sharpe with a per-period risk-free rate, Sortino with a target,
maximum drawdown of compounded returns, CAGR, Calmar ratio.

Conventions are stated in every prompt. Independent solvers: float ``statistics`` (square roots), O(n^2) brute-force
drawdown over compounded equity, float power/log for CAGR.
"""
from __future__ import annotations

import math
import statistics
from fractions import Fraction

from ..base import QLFamily, QLVariant, banded, fl, fmt, fpow, fsqrt, numsol, show, split_int

PPY = {365: "daily returns, 365 periods per year (crypto)", 252: "daily returns, 252 periods per year",
       52: "weekly returns, 52 periods per year", 12: "monthly returns, 12 periods per year"}
N_RANGE = {"train": (6, 16), "validation": (17, 19), "test": (20, 26)}


def _rets(rng, n, scale, drift):
    return [Fraction(round(rng.gauss(drift, 1) * scale * 100), 100) for _ in range(n)]


def _equity(rets):
    e, out = Fraction(1), [Fraction(1)]
    for r in rets:
        e *= 1 + r / 100
        out.append(e)
    return out


def _mdd(eq):
    peak, best = eq[0], Fraction(0)
    for v in eq:
        peak = max(peak, v)
        best = max(best, (peak - v) / peak)
    return best


class Sharpe(QLVariant):
    name = "perf.sharpe"
    cf_keys = ("r[]", "rf")
    templates = (
        "Period returns (%): [{r}] ({ppy}). The risk-free rate is {rf}% per period. Compute the annualized Sharpe ratio: mean excess return / sample SD of returns (n - 1) × sqrt(periods per year). 2 decimals.",
        "Strategy returns in % [{r}], {ppy}, per-period risk-free {rf}%. Annualized Sharpe = (mean(r) - rf) / stdev(r, ddof = 1) × sqrt(N). Round to 2 dp.",
        "Evaluate the Sharpe ratio (annualized with the square root of {k}; returns are {ppy}) for [{r}] % with a per-period risk-free rate of {rf}%. Sample standard deviation. 2 decimals.",
        "Given {ppy} returns [{r}] (in %) and rf = {rf}% per period, what is the annualized Sharpe ratio (ddof = 1)? 2 dp.",
    )

    def band_params(self):
        return {"scale": (0.2, 8.0)}

    def sample(self, rng, split):
        k = rng.choice(list(PPY))
        scale = banded(rng, split, 0.2, 8.0, 3)
        n = split_int(rng, split, N_RANGE)
        return {"scale": scale, "k": k, "rf": Fraction(rng.choice([0, 0, 1, 2, 5, 10, 20]), 1000 if k >= 252 else 100),
                "r": _rets(rng, n, float(scale), rng.uniform(-0.3, 0.6))}

    def valid(self, p):
        return len(set(p["r"])) > 1

    def fields(self, p):
        return {"r": fl(p["r"]), "ppy": PPY[p["k"]], "rf": fmt(p["rf"]), "k": p["k"]}

    def solve(self, p):
        r, n, k = p["r"], len(p["r"]), p["k"]
        m = sum(r) / n
        var = sum((x - m) ** 2 for x in r) / (n - 1)
        sd = fsqrt(var)
        sr = (m - p["rf"]) / sd * fsqrt(Fraction(k))
        steps = [f"n = {n}; mean = {show(m)}%; excess mean = {show(m)} - {fmt(p['rf'])} = {show(m - p['rf'])}%.",
                 f"Sample variance = {show(var)}; SD = {show(sd)}%.",
                 f"Per-period Sharpe = {show((m - p['rf']) / sd)}; × sqrt({k}) = {show(sr)}."]
        return numsol(sr, 2, steps, irrational=True, difficulty=2 + (p["rf"] != 0) + (n > 12), signature=(k, int(p["rf"] != 0)))

    def accept(self, p, sol):
        return sum(p["r"]) / len(p["r"]) != p["rf"]

    def alt(self, p):
        r = [float(x) for x in p["r"]]
        return (statistics.fmean(r) - float(p["rf"])) / statistics.stdev(r) * math.sqrt(p["k"])

    def neg(self, p, sol):
        r, n, k = p["r"], len(p["r"]), p["k"]
        m = sum(r) / n
        sd = fsqrt(sum((x - m) ** 2 for x in r) / (n - 1))
        out = {"ANNUALIZATION_ERROR": ((m - p["rf"]) / sd * k, f"Annualized by × {k} instead of × sqrt({k})."),
               "OFF_BY_ONE": ((m - p["rf"]) / fsqrt(sum((x - m) ** 2 for x in r) / n) * fsqrt(Fraction(k)), "Population SD (÷ n).")}
        if p["rf"]:
            out["MISSING_TERM"] = (m / sd * fsqrt(Fraction(k)), "Risk-free rate not subtracted.")
        return out


class Sortino(QLVariant):
    name = "perf.sortino"
    cf_keys = ("r[]", "T")
    templates = (
        "Returns (%): [{r}] ({ppy}). Sortino ratio with target {T}% per period: (mean - target) / downside deviation, where DD = sqrt(Σ min(r - target, 0)² / n) over all n periods; annualize with sqrt({k}). 2 decimals.",
        "Compute the annualized Sortino ratio of [{r}] % ({ppy}) using minimum acceptable return {T}% per period and downside deviation sqrt((1/n) Σ min(0, r - MAR)²). 2 dp.",
        "Sortino (target {T}%/period, downside deviation over all n observations, × sqrt({k})) for the series [{r}] in percent? Round to 2 decimals.",
        "Downside-risk-adjusted return: Sortino ratio with MAR {T}%, DD averaged over all {n} periods, annualization factor sqrt({k}), returns [{r}] %. 2 dp.",
    )

    def band_params(self):
        return {"scale": (0.2, 8.0)}

    def sample(self, rng, split):
        k = rng.choice(list(PPY))
        scale = banded(rng, split, 0.2, 8.0, 3)
        n = split_int(rng, split, N_RANGE)
        return {"scale": scale, "k": k, "T": Fraction(rng.choice([0, 0, 0, 1, 5, 10]), 100),
                "r": _rets(rng, n, float(scale), rng.uniform(-0.2, 0.6))}

    def valid(self, p):
        return any(x < p["T"] for x in p["r"])

    def fields(self, p):
        return {"r": fl(p["r"]), "ppy": PPY[p["k"]], "T": fmt(p["T"]), "k": p["k"], "n": len(p["r"])}

    def solve(self, p):
        r, n, T, k = p["r"], len(p["r"]), p["T"], p["k"]
        m = sum(r) / n
        dsq = sum(min(x - T, 0) ** 2 for x in r) / n
        dd = fsqrt(dsq)
        so = (m - T) / dd * fsqrt(Fraction(k))
        steps = [f"Mean = {show(m)}%; mean - target = {show(m - T)}%.",
                 f"Shortfalls below {fmt(T)}%: {', '.join(fmt(x - T) for x in r if x < T)}; Σ squares / {n} = {show(dsq)}.",
                 f"DD = {show(dd)}%; Sortino = {show((m - T) / dd)} × sqrt({k}) = {show(so)}."]
        return numsol(so, 2, steps, irrational=True, difficulty=3 + (T != 0) + (n > 14), signature=(k, int(T != 0)))

    def accept(self, p, sol):
        return sum(p["r"]) / len(p["r"]) != p["T"]

    def alt(self, p):
        r, T = [float(x) for x in p["r"]], float(p["T"])
        dd = math.sqrt(math.fsum(min(x - T, 0.0) ** 2 for x in r) / len(r))
        return (statistics.fmean(r) - T) / dd * math.sqrt(p["k"])

    def neg(self, p, sol):
        r, n, T, k = p["r"], len(p["r"]), p["T"], p["k"]
        m = sum(r) / n
        neg = [x - T for x in r if x < T]
        dd_sub = fsqrt(sum(x * x for x in neg) / len(neg))
        return {"OFF_BY_ONE": ((m - T) / dd_sub * fsqrt(Fraction(k)), f"Downside variance averaged over the {len(neg)} losing periods only."),
                "ANNUALIZATION_ERROR": ((m - T) / fsqrt(sum(min(x - T, 0) ** 2 for x in r) / n), "Not annualized.")}


class MaxDD(QLVariant):
    name = "perf.mdd_returns"
    nonneg = True
    alt_kind = "exact-brute-force"
    cf_keys = ("r[]",)
    templates = (
        "A strategy's {per} returns were [{r}] (%), compounded. Starting from equity 1, what is the maximum drawdown (largest peak-to-trough fall relative to the running peak) in %? 2 decimals.",
        "Compound the returns [{r}] % into an equity curve starting at 1 (include the starting point). Report the maximum drawdown in percent, 2 dp.",
        "Max drawdown of the compounded return path [{r}] (percent per {per}; initial equity counts as a peak). Round to 2 decimals.",
        "From the {per} return sequence [{r}] %, build the equity curve multiplicatively and compute its maximum drawdown (%), 2 dp.",
    )

    def band_params(self):
        return {"scale": (0.3, 10.0)}

    def sample(self, rng, split):
        scale = banded(rng, split, 0.3, 10.0, 3)
        n = split_int(rng, split, N_RANGE)
        return {"scale": scale, "r": _rets(rng, n, float(scale), rng.uniform(-0.2, 0.4)), "per": rng.choice(["daily", "weekly", "monthly"])}

    def valid(self, p):
        return any(x < 0 for x in p["r"]) and all(x > -100 for x in p["r"])

    def fields(self, p):
        return {"r": fl(p["r"]), "per": p["per"]}

    def solve(self, p):
        eq = _equity(p["r"])
        peak, best, at = eq[0], Fraction(0), None
        for i, v in enumerate(eq):
            if v > peak:
                peak = v
            dd = (peak - v) / peak
            if dd > best:
                best, at = dd, (peak, v, i)
        steps = [f"Equity path (×(1 + r)): " + ", ".join(show(v, 4) for v in eq) + "."]
        steps.append(f"Largest decline: from peak {show(at[0])} to {show(at[1])} (after period {at[2]}).")
        steps.append(f"MDD = 1 - {show(at[1])}/{show(at[0])} = {show(best * 100)}%.")
        return numsol(best * 100, 2, steps, unit="%", difficulty=2 + (len(p["r"]) > 10) + (len(p["r"]) > 18), signature=(len(p["r"]) // 6,))

    def accept(self, p, sol):
        return _mdd(_equity(p["r"])) > 0

    def alt(self, p):
        e = _equity(p["r"])
        return max(((e[i] - e[j]) / e[i] for i in range(len(e)) for j in range(i, len(e))), default=Fraction(0)) * 100

    def neg(self, p, sol):
        e = _equity(p["r"])
        cum = Fraction(0)
        peak_add, worst = Fraction(0), Fraction(0)
        for x in p["r"]:
            cum += x
            peak_add = max(peak_add, cum)
            worst = max(worst, peak_add - cum)
        out = {"COMPOUNDING_ERROR": (worst, "Returns summed arithmetically; drawdown = max(peak of cumulative sum - cumulative sum).")}
        out["WRONG_FORMULA"] = (-min(p["r"]), "Reported the single worst period return.")
        return out


class CAGR(QLVariant):
    name = "perf.cagr"
    cf_keys = ("r[]",)
    templates = (
        "A fund's {per} returns over {n} periods were [{r}] (%). With {k} periods per year, what is the compound annual growth rate ((Π(1 + r))^({k}/n) - 1) in %? 2 decimals.",
        "Annualize the compounded performance of [{r}] % ({per}, {k} per year): CAGR in percent to 2 dp.",
        "Geometric annualized return of the {per} return series [{r}] (%), using {k} periods per year. Round to 2 decimals.",
        "Compute the CAGR (%) implied by {n} {per} returns [{r}] %, {k} periods per year, 2 dp.",
    )
    PER = {"daily": 365, "weekly": 52, "monthly": 12}

    def band_params(self):
        return {"scale": (0.3, 10.0)}

    def sample(self, rng, split):
        per = rng.choice(list(self.PER))
        scale = banded(rng, split, 0.3, 10.0, 3)
        n = split_int(rng, split, N_RANGE)
        return {"scale": scale, "per": per, "r": _rets(rng, n, float(scale) / (4 if per == "daily" else 1), rng.uniform(-0.1, 0.3))}

    def valid(self, p):
        return all(x > -100 for x in p["r"])

    def fields(self, p):
        return {"r": fl(p["r"]), "per": p["per"], "n": len(p["r"]), "k": self.PER[p["per"]]}

    def growth(self, p):
        g = Fraction(1)
        for x in p["r"]:
            g *= 1 + x / 100
        return g

    def solve(self, p):
        g, n, k = self.growth(p), len(p["r"]), self.PER[p["per"]]
        c = (fpow(g, Fraction(k, n)) - 1) * 100
        steps = [f"Growth factor Π(1 + r) = {show(g)} over {n} periods.",
                 f"CAGR = {show(g)}^({k}/{n}) - 1 = {show(c / 100)} = {show(c)}%."]
        return numsol(c, 2, steps, irrational=True, unit="%", difficulty=3 + (k == 365), signature=(k,))

    def accept(self, p, sol):
        return abs(Fraction(sol.exact)) < 10 ** 6

    def alt(self, p):
        n, k = len(p["r"]), self.PER[p["per"]]
        lg = math.fsum(math.log1p(float(x) / 100) for x in p["r"])
        return math.expm1(lg * k / n) * 100

    def neg(self, p, sol):
        n, k = len(p["r"]), self.PER[p["per"]]
        mean = sum(p["r"]) / n
        return {"COMPOUNDING_ERROR": (mean * k, f"Arithmetic mean × {k}."),
                "MISSING_TERM": ((self.growth(p) - 1) * 100, "Total (not annualized) return.")}


class Calmar(CAGR):
    name = "perf.calmar"
    holdout = True
    templates = (
        "{per} returns (%): [{r}], {k} periods per year. Calmar ratio = CAGR / maximum drawdown of the compounded equity curve (starting equity 1). 2 decimals.",
        "Compute the Calmar ratio (annualized geometric return divided by max drawdown, both from the compounded path, {k} periods/yr) of [{r}] %. 2 dp.",
        "Calmar for the return stream [{r}] % ({per}, {k} per year): CAGR / MDD. Round to 2 decimals.",
    )

    def valid(self, p):
        return all(x > -100 for x in p["r"]) and any(x < 0 for x in p["r"])

    def solve(self, p):
        g, n, k = self.growth(p), len(p["r"]), self.PER[p["per"]]
        c = fpow(g, Fraction(k, n)) - 1
        mdd = _mdd(_equity(p["r"]))
        steps = [f"Growth Π(1 + r) = {show(g)}; CAGR = {show(g)}^({k}/{n}) - 1 = {show(c)}.",
                 f"Max drawdown of the compounded curve = {show(mdd)}.",
                 f"Calmar = {show(c)} / {show(mdd)} = {show(c / mdd)}."]
        return numsol(c / mdd, 2, steps, irrational=True, difficulty=5, signature=(k,))

    def accept(self, p, sol):
        return _mdd(_equity(p["r"])) > Fraction(1, 1000) and abs(Fraction(sol.exact)) < 10 ** 5

    def alt(self, p):
        cg = super().alt(p) / 100
        e = _equity(p["r"])
        mdd = max(((e[i] - e[j]) / e[i] for i in range(len(e)) for j in range(i, len(e))))
        return cg / float(mdd)

    def neg(self, p, sol):
        g, n, k = self.growth(p), len(p["r"]), self.PER[p["per"]]
        mdd = _mdd(_equity(p["r"]))
        return {"UNIT_SCALE": ((fpow(g, Fraction(k, n)) - 1) * 100 / mdd, "CAGR in % divided by MDD as a fraction.")}


class Perf(QLFamily):
    name = "ql_perf"
    description = "risk-adjusted performance"
    variants = (Sharpe(), Sortino(), MaxDD(), CAGR(), Calmar())
