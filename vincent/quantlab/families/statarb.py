"""Stat-arb and backtest validation: spread z-score and entry signal, multiple-testing corrections
(Bonferroni / Holm), Sharpe haircut for multiple testing, look-ahead leakage detection in a described procedure,
and overfitting detection from in-sample vs. out-of-sample results.

Independent solvers: float z-scores (signal decided on squared quantities exactly), Holm by a recursive
implementation, ``math.erfc`` + ``statistics.NormalDist.inv_cdf`` for the haircut, a time-index audit of structured procedure steps for
leakage (vs. the primary's per-step flags), and sort-based re-selection for overfitting.
"""
from __future__ import annotations

import math
import statistics
from fractions import Fraction

from ..base import (QLFamily, QLVariant, band_split, banded, banded_int, finv_phi, fl, fmt, fphi, fsqrt, labelsol, numsol,
                    pick_symbol, show, split_int)


def _spread(rng, n, scale):
    v, out = rng.gauss(0, 1), []
    for _ in range(n):
        v = 0.7 * v + rng.gauss(0, 1)
        out.append(Fraction(round(v * scale * 100), 100))
    return out


class ZScore(QLVariant):
    name = "sa.zscore"
    cf_keys = ("now", "s[]")
    templates = (
        "Pair spread over the last {n} days (lookback window): [{s}]. Today's spread is {now}. Compute today's z-score relative to the window (mean and sample SD with n - 1 of the lookback values only). 3 decimals.",
        "Rolling z-score: lookback spread values [{s}]; current value {now}. z = (current - mean) / stdev(ddof = 1) of the lookback. Round to 3 dp.",
        "A stat-arb model standardizes the spread with a {n}-observation window [{s}] (excluding today). Today's spread: {now}. z-score to 3 decimals?",
        "Lookback [{s}], new observation {now}: what is the z-score of the new observation versus the lookback's mean and sample standard deviation? 3 dp.",
    )

    def band_params(self):
        return {"scale": (0.05, 50.0)}

    def sample(self, rng, split):
        n = split_int(rng, split, {"train": (6, 15), "validation": (16, 18), "test": (19, 24)})
        scale = banded(rng, split, 0.05, 50.0, 3)
        s = _spread(rng, n + 1, float(scale))
        return {"scale": scale, "s": s[:-1], "now": s[-1] + Fraction(round(rng.gauss(0, 2) * float(scale) * 100), 100)}

    def valid(self, p):
        return len(set(p["s"])) > 1

    def fields(self, p):
        return {"s": fl(p["s"]), "now": fmt(p["now"]), "n": len(p["s"])}

    def stats(self, p):
        s = p["s"]
        m = sum(s) / len(s)
        var = sum((x - m) ** 2 for x in s) / (len(s) - 1)
        return m, var

    def solve(self, p):
        m, var = self.stats(p)
        z = (p["now"] - m) / fsqrt(var)
        steps = [f"Window mean = {show(m)}.", f"Sample variance = {show(var)}; SD = {show(fsqrt(var))}.",
                 f"z = ({fmt(p['now'])} - {show(m)}) / {show(fsqrt(var))} = {show(z)}."]
        return numsol(z, 3, steps, irrational=True, difficulty=2 + (len(p["s"]) > 12), signature=(int(z > 0),))

    def alt(self, p):
        s = [float(x) for x in p["s"]]
        return (float(p["now"]) - statistics.fmean(s)) / statistics.stdev(s)

    def neg(self, p, sol):
        m, var = self.stats(p)
        s = p["s"] + [p["now"]]
        m2 = sum(s) / len(s)
        v2 = sum((x - m2) ** 2 for x in s) / (len(s) - 1)
        n = len(p["s"])
        return {"OFF_BY_ONE": ((p["now"] - m) / fsqrt(var * (n - 1) / n), "Population SD (÷ n) of the window."),
                "WRONG_FORMULA": ((p["now"] - m2) / fsqrt(v2), "Today's value included in the window statistics (look-ahead).")}


class Signal(ZScore):
    name = "sa.signal"
    cf_keys = ("now", "e")
    templates = (
        "Mean-reversion rule on a pair spread: compute z = (today - mean) / sample SD over the lookback [{s}] (today excluded). Today's spread is {now}. If z > {e} → SHORT_SPREAD, if z < -{e} → LONG_SPREAD, otherwise NO_TRADE.",
        "Lookback spread values [{s}]; current spread {now}; entry threshold |z| > {e} (z from the lookback mean and ddof-1 SD). Signal: SHORT_SPREAD (rich), LONG_SPREAD (cheap) or NO_TRADE?",
        "Stat-arb entry check: window [{s}], live spread {now}, entry at ±{e} standard deviations. What does the rule say: LONG_SPREAD, SHORT_SPREAD or NO_TRADE?",
        "Given the spread history [{s}] and today's value {now}, apply: z above +{e} sell the spread (SHORT_SPREAD), below -{e} buy it (LONG_SPREAD), else NO_TRADE.",
    )
    LABELS = ("LONG_SPREAD", "SHORT_SPREAD", "NO_TRADE")

    def sample(self, rng, split):
        p = super().sample(rng, split)
        p["e"] = Fraction(rng.choice([10, 15, 20, 25, 30]), 10)
        return p

    def valid(self, p):
        return super().valid(p) and p["e"] > 0

    def fields(self, p):
        return dict(super().fields(p), e=fmt(p["e"]))

    def label(self, p):
        m, var = self.stats(p)
        d = p["now"] - m
        if d * d > p["e"] ** 2 * var:
            return "SHORT_SPREAD" if d > 0 else "LONG_SPREAD"
        return "NO_TRADE"

    def solve(self, p):
        m, var = self.stats(p)
        z = (p["now"] - m) / fsqrt(var)
        lab = self.label(p)
        steps = [f"Window mean = {show(m)}, sample SD = {show(fsqrt(var))}.", f"z = {show(z, 3)}.",
                 f"Compare with ±{fmt(p['e'])} → {lab}."]
        return labelsol(lab, self.LABELS, steps, opposites={"LONG_SPREAD": "SHORT_SPREAD", "SHORT_SPREAD": "LONG_SPREAD"},
                        difficulty=2 + (len(p["s"]) > 12), signature=(lab,))

    def accept(self, p, sol):
        m, var = self.stats(p)
        z = abs(float((p["now"] - m) / fsqrt(var)))
        return abs(z - float(p["e"])) > 0.08

    def alt(self, p):
        z = super().alt(p)
        e = float(p["e"])
        return "SHORT_SPREAD" if z > e else "LONG_SPREAD" if z < -e else "NO_TRADE"


class MultipleTesting(QLVariant):
    name = "sa.multiple_testing"
    nonneg = True
    alt_kind = "exact-recursive"
    cf_keys = ("a",)
    templates = (
        "A researcher backtested {m} strategy variants. The p-values of the {k} best were [{pv}]; all other variants had p > 0.5. At family-wise error rate α = {a}, how many variants remain significant under the {meth} correction?",
        "{m} hypotheses were tested (one per parameter set). Smallest p-values: [{pv}] (every other p-value exceeds 0.5). Count the discoveries at FWER {a} using the {meth} correction.",
        "Multiple-testing control: m = {m} trials, α = {a}, reported p-values for the top candidates [{pv}] (the remaining ones are above 0.5). How many survive the {meth} correction?",
        "After a grid search over {m} configurations you have p-values [{pv}] for the leaders (rest > 0.5). Apply the {meth} correction at α = {a}: number of significant strategies?",
    )
    METH = {"bonf": "Bonferroni", "holm": "Holm step-down"}

    def band_params(self):
        return {"m": (5.0, 2000.0)}

    def sample(self, rng, split):
        m = int(banded_int(rng, split, 5.0, 2000.0))
        a = Fraction(rng.choice([1, 5, 10]), 100)
        k = min(m, rng.randint(3, 7))
        thr = float(a) / m
        pv = sorted(Fraction(max(1, round(thr * rng.uniform(0.05, 3) * 1e6)), 10 ** 6) for _ in range(k))
        return {"m": m, "a": a, "pv": pv, "meth": rng.choice(["bonf", "holm"])}

    def valid(self, p):
        return (p["m"] >= len(p["pv"]) and len(set(p["pv"])) == len(p["pv"]) and 0 < p["a"] < 1
                and band_split(p["m"], 5.0, 2000.0) is not None)

    def fields(self, p):
        return {"m": p["m"], "k": len(p["pv"]), "pv": fl(p["pv"]), "a": fmt(p["a"]), "meth": self.METH[p["meth"]]}

    def count(self, p, meth=None):
        meth = meth or p["meth"]
        m, a = p["m"], p["a"]
        if meth == "bonf":
            return sum(1 for x in p["pv"] if x <= a / m)
        c = 0
        for i, x in enumerate(sorted(p["pv"])):
            if x <= a / (m - i):
                c += 1
            else:
                break
        return c

    def solve(self, p):
        m, a = p["m"], p["a"]
        c = self.count(p)
        if p["meth"] == "bonf":
            steps = [f"Bonferroni threshold = α/m = {fmt(a)}/{m} = {show(a / m)}.",
                     f"p-values at or below it: {sum(1 for x in p['pv'] if x <= a / m)}."]
        else:
            steps = ["Holm: sort p-values ascending and compare p_(i) with α/(m - i + 1), stopping at the first failure."]
            for i, x in enumerate(sorted(p["pv"])):
                ok = x <= a / (m - i)
                steps.append(f"p_({i + 1}) = {fmt(x)} vs {show(a / (m - i))}: {'reject' if ok else 'stop'}.")
                if not ok:
                    break
        steps.append(f"Significant: {c}.")
        return numsol(Fraction(c), 0, steps, difficulty=2 + (p["meth"] == "holm") * 2, signature=(p["meth"], c))

    def accept(self, p, sol):
        m, a = p["m"], p["a"]
        thr = [a / m] + [a / (m - i) for i in range(len(p["pv"]))]
        return all(x != t for x in p["pv"] for t in thr)

    def alt(self, p):
        m, a = p["m"], p["a"]
        if p["meth"] == "bonf":
            return Fraction(len([x for x in sorted(p["pv"]) if x * m <= a]))

        def holm(ps, rem):
            if not ps or ps[0] * rem > a:
                return 0
            return 1 + holm(ps[1:], rem - 1)
        return Fraction(holm(sorted(p["pv"]), m))

    def neg(self, p, sol):
        raw = Fraction(sum(1 for x in p["pv"] if x <= p["a"]))
        out = {"MISSING_TERM": (raw, "No correction: p ≤ α.")}
        if p["meth"] == "holm":
            out["WRONG_FORMULA"] = (Fraction(self.count(p, "bonf")), "Plain Bonferroni threshold used.")
        return out


class Haircut(QLVariant):
    name = "sa.sharpe_haircut"
    nonneg = True
    cf_keys = ("sr", "m", "T")
    templates = (
        "A backtest shows an annualized Sharpe ratio of {sr} over {T} years, the best of {m} independent trials. Haircut it with Bonferroni: t = SR × sqrt(T), two-sided p = 2(1 - Φ(t)), adjusted p* = min(1, m p), haircut t* = Φ⁻¹(1 - p*/2), haircut SR = t*/sqrt(T). Report the haircut Sharpe to 2 decimals.",
        "Multiple-testing haircut (Bonferroni) of a Sharpe ratio: observed SR {sr} (annual), sample length {T} years, {m} strategies tried. Use t = SR√T, p = 2[1 - N(t)], p_adj = min(m p, 1), SR_adj = N⁻¹(1 - p_adj/2)/√T. 2 dp.",
        "Deflate an in-sample Sharpe of {sr} measured over {T} years when {m} trials were run: convert to a two-sided p-value via t = SR·√T, multiply by {m} (cap 1), and map back to a Sharpe. Round to 2 decimals.",
        "Bonferroni-adjusted Sharpe for SR = {sr}, T = {T} years, m = {m} trials (normal approximation, two-sided test). 2 dp.",
    )

    def band_params(self):
        return {"sr": (0.5, 4.0)}

    def sample(self, rng, split):
        return {"sr": banded(rng, split, 0.5, 4.0, 2), "T": rng.choice([2, 3, 4, 5, 6, 8, 10]),
                "m": rng.choice([2, 5, 10, 20, 50, 100, 200])}

    def valid(self, p):
        if band_split(p["sr"], 0.5, 4.0) is None or p["m"] < 1 or p["T"] < 1:
            return False
        pv = 2 * (1 - fphi(p["sr"] * fsqrt(Fraction(p["T"]))))
        return Fraction(1, 10 ** 12) < pv and p["m"] * pv < Fraction(99, 100)

    def fields(self, p):
        return {"sr": fmt(p["sr"]), "T": p["T"], "m": p["m"]}

    def solve(self, p):
        T = Fraction(p["T"])
        t = p["sr"] * fsqrt(T)
        pv = 2 * (1 - fphi(t))
        padj = min(Fraction(1), p["m"] * pv)
        tstar = finv_phi(1 - padj / 2) if padj < 1 else Fraction(0)
        h = tstar / fsqrt(T)
        steps = [f"t = {fmt(p['sr'])} × sqrt({p['T']}) = {show(t)}.", f"p = 2(1 - Φ(t)) = {float(pv):.6e}.",
                 f"p* = min(1, {p['m']} × p) = {float(padj):.6e}.",
                 f"t* = Φ⁻¹(1 - p*/2) = {show(tstar)}; haircut SR = t*/sqrt({p['T']}) = {show(h)}."]
        return numsol(h, 2, steps, irrational=True, difficulty=5, signature=(int(padj >= 1),), alt_tol="1e-7")

    def alt(self, p):
        nd = statistics.NormalDist()
        t = float(p["sr"]) * math.sqrt(p["T"])
        pv = math.erfc(t / math.sqrt(2))     # two-sided tail via erfc: no cancellation for large t
        padj = min(1.0, p["m"] * pv)
        return -nd.inv_cdf(padj / 2) / math.sqrt(p["T"])

    def neg(self, p, sol):
        T = Fraction(p["T"])
        t = p["sr"] * fsqrt(T)
        pv = 2 * (1 - fphi(t))
        padj = min(Fraction(1), p["m"] * pv)
        tstar = finv_phi(1 - padj / 2)
        return {"MISSING_TERM": (tstar, "Haircut t-statistic reported without dividing by sqrt(T).")}


STEPS_OK = [
    ("Compute the signal at the close of day t from prices up to and including day t.", 0, 0),
    ("Execute trades at the open of day t+1.", 1, 1),
    ("Standardize each feature with a rolling mean and standard deviation over days t-60 .. t-1.", -1, 0),
    ("Select the trading universe on each rebalance date using market caps known on that date.", 0, 0),
    ("Fit model parameters on 2019-2021 data and evaluate them only on 2022-2023.", 0, 0),
    ("Lag the funding-rate feature by one settlement before using it.", -1, 0),
    ("Charge a fee of 5 bps on every fill.", 0, 0),
    ("Use the previous day's realized volatility to size positions for day t.", -1, 0),
]
STEPS_LEAK = [
    ("Compute the signal at the close of day t and fill the trades at that same close of day t.", 0, -1),
    ("Standardize each feature using the mean and standard deviation of the entire 2019-2023 sample.", 99, 0),
    ("Select the universe as the coins still listed at the end of the backtest period.", 99, 0),
    ("Include the next day's return as one of the model features.", 1, 0),
    ("Choose the stop-loss level that maximizes the full-period backtest Sharpe, then report that Sharpe as out-of-sample.", 99, 0),
    ("Size positions for day t using day t's full-day realized volatility, with orders placed at the open of day t.", 1, 0),
    ("Shuffle all days randomly before splitting into train and test sets.", 99, 0),
]


class Leakage(QLVariant):
    name = "sa.leakage"
    alt_kind = "time-index-audit"
    templates = (
        "Review this backtest procedure for look-ahead bias:\n{steps}\nWhich single step (if any) uses information that would not be available at decision time? Answer STEP_<k> or NONE.",
        "A junior quant describes the backtest:\n{steps}\nIdentify the step that introduces look-ahead / future information leakage, or NONE if the procedure is clean.",
        "Audit the following research pipeline. At most one step leaks future data.\n{steps}\nReport the leaking step as STEP_<k>, or NONE.",
        "Backtest description:\n{steps}\nDoes any step peek into the future? Give STEP_<k> for the offending step or NONE.",
    )

    def sample(self, rng, split):
        n = split_int(rng, split, {"train": (3, 5), "validation": (6, 6), "test": (7, 7)})
        ok = rng.sample(range(len(STEPS_OK)), n)
        steps = [("ok", i) for i in ok]
        if rng.random() < 0.7:
            steps[rng.randrange(n)] = ("leak", rng.randrange(len(STEPS_LEAK)))
        return {"steps": steps}

    def text(self, s):
        return (STEPS_OK if s[0] == "ok" else STEPS_LEAK)[s[1]]

    def fields(self, p):
        return {"steps": "\n".join(f"{k}. {self.text(s)[0]}" for k, s in enumerate(p["steps"], 1))}

    def labels(self, p):
        return tuple(f"STEP_{k}" for k in range(1, len(p["steps"]) + 1)) + ("NONE",)

    def solve(self, p):
        lab, steps = "NONE", []
        for k, s in enumerate(p["steps"], 1):
            leak = s[0] == "leak"
            steps.append(f"Step {k}: {'uses information unavailable at decision time' if leak else 'only uses information available at decision time'}.")
            if leak:
                lab = f"STEP_{k}"
        steps.append(f"Leaking step: {lab}.")
        return labelsol(lab, self.labels(p), steps, difficulty=2 + (len(p["steps"]) > 4) + (lab != "NONE"),
                        signature=(lab == "NONE",))

    def alt(self, p):
        # structured audit: each step records (latest information time used, decision time) relative to t;
        # 99 marks information from the end of the whole sample. Leak iff information time > decision time.
        for k, s in enumerate(p["steps"], 1):
            _, info, dec = self.text(s)
            if info > dec:
                return f"STEP_{k}"
        return "NONE"


class Overfit(QLVariant):
    name = "sa.overfit"
    alt_kind = "sort-reselect"
    cf_keys = ("r",)
    templates = (
        "A grid search produced these (in-sample Sharpe, out-of-sample Sharpe) pairs: {rows}. The configuration with the best in-sample Sharpe is selected. Flag OVERFIT if its out-of-sample Sharpe is below {r} × its in-sample Sharpe, otherwise ROBUST.",
        "Parameter sweep results, IS / OOS Sharpe: {rows}. Pick the best IS configuration. Rule: OOS/IS < {r} → OVERFIT, else ROBUST. Which label applies?",
        "Walk-forward check. Candidates (IS Sharpe, OOS Sharpe): {rows}. For the in-sample winner, compute the degradation ratio OOS/IS; below {r} is OVERFIT, otherwise ROBUST.",
        "Train/test Sharpe pairs from a strategy search: {rows}. Select by train Sharpe; classify OVERFIT when test < {r} × train, ROBUST otherwise.",
    )
    LABELS = ("OVERFIT", "ROBUST")

    def band_params(self):
        return {"top": (0.5, 5.0)}

    def sample(self, rng, split):
        k = split_int(rng, split, {"train": (3, 6), "validation": (7, 7), "test": (8, 10)})
        top = banded(rng, split, 0.5, 5.0, 2)
        rows = []
        for i in range(k):
            is_ = top if i == 0 else Fraction(round(float(top) * rng.uniform(0.3, 0.97) * 100), 100)
            oos = Fraction(round(float(is_) * rng.uniform(-0.4, 1.0) * 100), 100)
            rows.append((is_, oos))
        rng.shuffle(rows)
        return {"top": top, "rows": rows, "r": Fraction(rng.choice([3, 4, 5, 6]), 10)}

    def valid(self, p):
        ins = [a for a, _ in p["rows"]]
        return ins.count(max(ins)) == 1 and max(ins) > 0 and 0 < p["r"] < 1

    def fields(self, p):
        return {"rows": "; ".join(f"({fmt(a)}, {fmt(b)})" for a, b in p["rows"]), "r": fmt(p["r"])}

    def solve(self, p):
        best = max(p["rows"], key=lambda x: x[0])
        lab = "OVERFIT" if best[1] < p["r"] * best[0] else "ROBUST"
        steps = [f"Best in-sample: IS = {fmt(best[0])}, OOS = {fmt(best[1])}.",
                 f"Ratio OOS/IS = {show(best[1] / best[0])} vs threshold {fmt(p['r'])} → {lab}."]
        return labelsol(lab, self.LABELS, steps, difficulty=2 + (len(p["rows"]) > 5), signature=(lab,))

    def accept(self, p, sol):
        best = max(p["rows"], key=lambda x: x[0])
        return best[1] != p["r"] * best[0]

    def alt(self, p):
        rows = sorted(p["rows"], key=lambda x: -x[0])
        is_, oos = rows[0]
        return "ROBUST" if oos - p["r"] * is_ >= 0 else "OVERFIT"


class StatArb(QLFamily):
    name = "ql_statarb"
    description = "stat-arb and backtest validation"
    variants = (ZScore(), Signal(), MultipleTesting(), Haircut(), Leakage(), Overfit())
