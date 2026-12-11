"""Time series and volatility: EWMA (RiskMetrics) volatility, realized volatility with annualization, horizon
conversion of volatility, GARCH(1,1) one-step forecast and long-run level, threshold regime classification.

Variances are exact Fractions; square roots are 70-digit decimals cross-checked by float loops. Regime labels are
decided by exact comparison of squared quantities (no square root needed) and cross-checked in floats.
"""
from __future__ import annotations

import math
from fractions import Fraction

from ..base import QLFamily, QLVariant, band_split, banded, banded_int, fl, fmt, fsqrt, labelsol, numsol, pick_symbol, show, split_int

PPY = {"day (crypto, 365 days per year)": 365, "day (equities, 252 trading days per year)": 252,
       "hour (24 × 365 hours per year)": 8760, "week (52 weeks per year)": 52}


def _rets(rng, n, scale):
    return [Fraction(round(rng.gauss(0, 1) * scale * 100), 100) for _ in range(n)]


class EWMA(QLVariant):
    name = "vol.ewma"
    nonneg = True
    cf_keys = ("lam", "s0")
    templates = (
        "RiskMetrics EWMA volatility: σ²_t = λ σ²_(t-1) + (1 - λ) r²_(t-1) with λ = {lam}. Current daily volatility estimate is {s0}% and the next daily returns are [{r}] (%). What is the daily volatility estimate after incorporating all of them, in %, to 3 decimals?",
        "Update an exponentially weighted variance with decay λ = {lam}. Start: σ = {s0}% per day. Feed the returns [{r}] (percent) in order. Report the resulting volatility σ in % (3 dp).",
        "A risk engine tracks {sym} volatility with an EWMA (λ = {lam}, zero-mean returns). Starting from σ0 = {s0}%, apply the returns [{r}] (%). New σ in %? 3 decimals.",
        "EWMA vol recursion (λ = {lam}): initial σ {s0}%, observed returns [{r}] %. Compute the updated volatility estimate, 3 dp, in percent.",
    )

    def band_params(self):
        return {"s0": (0.5, 8.0)}

    def sample(self, rng, split):
        s0 = banded(rng, split, 0.5, 8.0, 2)
        k = split_int(rng, split, {"train": (1, 5), "validation": (6, 6), "test": (7, 9)})
        return {"lam": Fraction(rng.choice([90, 92, 94, 95, 96, 97, 98]), 100), "s0": s0,
                "r": _rets(rng, k, float(s0)), "sym": pick_symbol(rng, split)}

    def valid(self, p):
        return 0 < p["lam"] < 1 and p["s0"] > 0 and band_split(p["s0"], 0.5, 8.0) is not None

    def fields(self, p):
        return {"lam": fmt(p["lam"]), "s0": fmt(p["s0"]), "r": fl(p["r"]), "sym": p["sym"]}

    def var(self, p, lam=None):
        lam = p["lam"] if lam is None else lam
        v = p["s0"] ** 2
        for r in p["r"]:
            v = lam * v + (1 - lam) * r * r
        return v

    def solve(self, p):
        lam, v = p["lam"], p["s0"] ** 2
        steps = [f"σ²_0 = {fmt(p['s0'])}^2 = {show(v)}."]
        for i, r in enumerate(p["r"], 1):
            v = lam * v + (1 - lam) * r * r
            steps.append(f"Return {fmt(r)}%: σ² = {fmt(lam)} × prev + {fmt(1 - lam)} × {fmt(r * r)} = {show(v)}.")
        s = fsqrt(v)
        steps.append(f"σ = sqrt({show(v)}) = {show(s)}%.")
        return numsol(s, 3, steps, irrational=True, unit="%", difficulty=1 + min(4, len(p["r"])), signature=(len(p["r"]),))

    def alt(self, p):
        lam, v = float(p["lam"]), float(p["s0"]) ** 2
        for r in p["r"]:
            v = lam * v + (1 - lam) * float(r) ** 2
        return math.sqrt(v)

    def neg(self, p, sol):
        return {"INVERTED_RATIO": (fsqrt(self.var(p, 1 - p["lam"])), "Weights swapped: σ² = (1 - λ) prev + λ r²."),
                "MISSING_TERM": (self.var(p), "Reported the variance σ² instead of σ.")}


class RealizedVol(QLVariant):
    name = "vol.realized"
    nonneg = True
    cf_keys = ()
    templates = (
        "Returns of {sym} per {per}: [{r}] (%). Compute zero-mean realized volatility sqrt(Σ r² / n) and annualize it. Answer in % per year, 2 decimals.",
        "Realized vol (no demeaning, divide by n) from the {per} returns [{r}] in percent, scaled to an annual figure with the square-root-of-time rule. 2 dp, %.",
        "Given {per} log returns (%) [{r}], estimate annualized volatility as sqrt(mean of squared returns) × sqrt(periods per year). Round to 2 decimals.",
        "Annualized realized volatility, %, 2 dp: returns sampled once per {per}: [{r}]; use RV = sqrt(Σr²/n), zero mean, sqrt-time scaling.",
    )

    def band_params(self):
        return {"scale": (0.05, 6.0)}

    def sample(self, rng, split):
        per = rng.choice(list(PPY))
        scale = banded(rng, split, 0.05, 6.0, 3)
        n = split_int(rng, split, {"train": (4, 12), "validation": (13, 14), "test": (15, 20)})
        return {"scale": scale, "per": per, "r": _rets(rng, n, float(scale) * (0.2 if "hour" in per else 1))}

    def valid(self, p):
        return any(p["r"])

    def fields(self, p):
        return {"per": p["per"], "r": fl(p["r"]), "sym": "the asset"}

    def solve(self, p):
        r, k = p["r"], PPY[p["per"]]
        ms = sum(x * x for x in r) / len(r)
        rv = fsqrt(ms)
        ann = rv * fsqrt(Fraction(k))
        steps = [f"Σ r² = {show(sum(x * x for x in r))}; n = {len(r)}; mean square = {show(ms)}.",
                 f"Per-period RV = sqrt({show(ms)}) = {show(rv)}%.",
                 f"Periods per year = {k}; annualized = {show(rv)} × sqrt({k}) = {show(ann)}%."]
        return numsol(ann, 2, steps, irrational=True, unit="%", difficulty=2 + (len(r) > 8) + (k == 8760), signature=(k,))

    def alt(self, p):
        r = [float(x) for x in p["r"]]
        return math.sqrt(math.fsum(x * x for x in r) / len(r) * PPY[p["per"]])

    def neg(self, p, sol):
        r, k = p["r"], PPY[p["per"]]
        rv = fsqrt(sum(x * x for x in r) / len(r))
        return {"ANNUALIZATION_ERROR": (rv * k, f"Annualized = RV × {k} (linear instead of square-root time scaling)."),
                "MISSING_TERM": (rv, "Annualization omitted.")}


class VolHorizon(QLVariant):
    name = "vol.horizon"
    nonneg = True
    cf_keys = ("vol",)
    HZ = {"annual": Fraction(365), "30-day": Fraction(30), "weekly": Fraction(7), "daily": Fraction(1),
          "8-hour": Fraction(1, 3), "hourly": Fraction(1, 24)}
    templates = (
        "The {src} volatility of {sym} is {vol}%. Using square-root-of-time scaling with a 365-day year, what is the {dst} volatility? % to 3 decimals.",
        "Convert a {src} volatility of {vol}% to a {dst} volatility (sqrt-time rule, 365 days per year, i.i.d. returns). 3 dp.",
        "If the {src} vol of a perpetual is {vol}%, what {dst} vol does the square-root rule imply (365-day year)? Round to 3 decimals, in %.",
        "Square-root-of-time: σ({dst}) from σ({src}) = {vol}%, assuming 365 calendar days a year. 3 decimals.",
    )

    def band_params(self):
        return {"vol": (0.1, 150.0)}

    def sample(self, rng, split):
        src, dst = rng.sample(list(self.HZ), 2)
        return {"vol": banded(rng, split, 0.1, 150.0, 2), "src": src, "dst": dst, "sym": pick_symbol(rng, split)}

    def valid(self, p):
        return p["vol"] > 0 and band_split(p["vol"], 0.1, 150.0) is not None

    def fields(self, p):
        return {"vol": fmt(p["vol"]), "src": p["src"], "dst": p["dst"], "sym": p["sym"]}

    def solve(self, p):
        ratio = self.HZ[p["dst"]] / self.HZ[p["src"]]
        v = p["vol"] * fsqrt(ratio)
        steps = [f"Horizon in days: {p['src']} = {show(self.HZ[p['src']])}, {p['dst']} = {show(self.HZ[p['dst']])}.",
                 f"σ_dst = σ_src × sqrt({show(self.HZ[p['dst']])} / {show(self.HZ[p['src']])}) = {fmt(p['vol'])} × {show(fsqrt(ratio))} = {show(v)}%."]
        return numsol(v, 3, steps, irrational=True, unit="%", difficulty=1 + ("hour" in p["src"] + p["dst"]) + (ratio.denominator > 1 and ratio.numerator > 1),
                      signature=(p["src"], p["dst"]))

    def alt(self, p):
        return float(p["vol"]) * math.sqrt(float(self.HZ[p["dst"]]) / float(self.HZ[p["src"]]))

    def neg(self, p, sol):
        ratio = self.HZ[p["dst"]] / self.HZ[p["src"]]
        return {"ANNUALIZATION_ERROR": (p["vol"] * ratio, f"σ_dst = σ_src × {show(ratio)} (variance-style linear scaling applied to vol)."),
                "INVERTED_RATIO": (p["vol"] * fsqrt(1 / ratio), "σ_dst = σ_src × sqrt(src / dst).")}


class Garch(QLVariant):
    name = "vol.garch"
    nonneg = True
    cf_keys = ("alpha", "beta", "r")
    templates = (
        "GARCH(1,1) in daily %² units: σ²_(t+1) = ω + α r_t² + β σ²_t with ω = {omega}, α = {alpha}, β = {beta}. Today's return r_t = {r}% and today's conditional volatility σ_t = {s}%. {ask}",
        "A GARCH(1,1) model for {sym} has parameters ω = {omega} (%²), α = {alpha}, β = {beta}. Given r_t = {r}% and σ_t = {s}%, {ask_lc}",
        "Fitted GARCH(1,1): omega {omega}, alpha {alpha}, beta {beta} (returns in %). Last return {r}%, last conditional vol {s}%. {ask}",
        "Volatility forecasting with GARCH(1,1) (ω = {omega}, α = {alpha}, β = {beta}; percent units). Inputs: r_t = {r}%, σ_t = {s}%. {ask}",
    )
    ASK = {"next": "What is the one-step-ahead volatility forecast σ_(t+1) in %, to 3 decimals?",
           "longrun": "What is the long-run (unconditional) daily volatility sqrt(ω / (1 - α - β)) in %, to 3 decimals?"}

    def band_params(self):
        return {"s": (0.5, 8.0)}

    def sample(self, rng, split):
        s = banded(rng, split, 0.5, 8.0, 2)
        alpha = Fraction(rng.randint(3, 15), 100)
        beta = Fraction(rng.randint(70, 95 - int(alpha * 100)), 100)
        omega = Fraction(rng.randint(1, 60), 1000)
        return {"omega": omega, "alpha": alpha, "beta": beta, "s": s,
                "r": Fraction(round(rng.gauss(0, float(s)) * 100), 100), "ask": rng.choice(["next", "next", "longrun"]),
                "sym": pick_symbol(rng, split)}

    def valid(self, p):
        return p["alpha"] > 0 and p["beta"] > 0 and p["alpha"] + p["beta"] < 1 and p["omega"] > 0 and p["s"] > 0

    def fields(self, p):
        a = self.ASK[p["ask"]]
        return {"omega": fmt(p["omega"]), "alpha": fmt(p["alpha"]), "beta": fmt(p["beta"]), "r": fmt(p["r"]),
                "s": fmt(p["s"]), "ask": a, "ask_lc": a[0].lower() + a[1:], "sym": p["sym"]}

    def solve(self, p):
        o, a, b = p["omega"], p["alpha"], p["beta"]
        if p["ask"] == "next":
            v = o + a * p["r"] ** 2 + b * p["s"] ** 2
            steps = [f"r_t² = {fmt(p['r'] ** 2)}, σ_t² = {fmt(p['s'] ** 2)}.",
                     f"σ²_(t+1) = {fmt(o)} + {fmt(a)} × {fmt(p['r'] ** 2)} + {fmt(b)} × {fmt(p['s'] ** 2)} = {show(v)}.",
                     f"σ_(t+1) = sqrt({show(v)}) = {show(fsqrt(v))}%."]
            return numsol(fsqrt(v), 3, steps, irrational=True, unit="%", difficulty=3, signature=("next",))
        v = o / (1 - a - b)
        steps = [f"Persistence α + β = {fmt(a + b)} < 1, so the process is covariance-stationary.",
                 f"Long-run variance = ω / (1 - α - β) = {fmt(o)} / {fmt(1 - a - b)} = {show(v)}.",
                 f"Long-run vol = sqrt({show(v)}) = {show(fsqrt(v))}%."]
        return numsol(fsqrt(v), 3, steps, irrational=True, unit="%", difficulty=3, signature=("longrun",))

    def alt(self, p):
        o, a, b = float(p["omega"]), float(p["alpha"]), float(p["beta"])
        if p["ask"] == "next":
            return math.sqrt(o + a * float(p["r"]) ** 2 + b * float(p["s"]) ** 2)
        return math.sqrt(o / (1 - a - b))

    def neg(self, p, sol):
        o, a, b = p["omega"], p["alpha"], p["beta"]
        if p["ask"] == "next":
            v = o + a * p["r"] ** 2 + b * p["s"] ** 2
            out = {"MISSING_TERM": (v, "Reported σ²_(t+1) (variance) as the volatility.")}
            if p["r"] != 0:
                out["WRONG_FORMULA"] = (fsqrt(o + a * abs(p["r"]) + b * p["s"] ** 2), "Used |r_t| instead of r_t² in the ARCH term.")
            return out
        return {"MISSING_TERM": (o / (1 - a - b), "Reported the long-run variance instead of its square root."),
                "WRONG_FORMULA": (fsqrt(o / (1 - a)), "Long-run variance = ω / (1 - α) (β omitted from persistence).")}


class Regime(QLVariant):
    name = "vol.regime"
    alt_kind = "float"
    templates = (
        "A regime filter classifies the market by annualized realized volatility (zero mean, sqrt(Σr²/n) × sqrt(365)): LOW_VOL below {lo}%, HIGH_VOL above {hi}%, otherwise NORMAL_VOL. Daily returns (%): [{r}]. Which regime applies?",
        "Daily returns of {sym} (%): [{r}]. Annualize the zero-mean realized volatility with sqrt(365) and classify: < {lo}% → LOW_VOL, > {hi}% → HIGH_VOL, else NORMAL_VOL.",
        "Volatility regime rule: annualized RV (sqrt of mean squared daily return, × sqrt(365)) under {lo}% is LOW_VOL, over {hi}% is HIGH_VOL, in between NORMAL_VOL. Returns: [{r}] %. Regime?",
        "Classify the volatility regime (LOW_VOL < {lo}% ≤ NORMAL_VOL ≤ {hi}% < HIGH_VOL, annualized zero-mean RV with a 365-day year) for daily returns [{r}] in percent.",
    )
    LABELS = ("LOW_VOL", "NORMAL_VOL", "HIGH_VOL")

    def band_params(self):
        return {"lo": (10.0, 80.0)}

    def sample(self, rng, split):
        lo = banded_int(rng, split, 10.0, 80.0)
        hi = lo * 2
        target = rng.uniform(float(lo) * 0.4, float(hi) * 1.6)
        daily = target / math.sqrt(365)
        n = split_int(rng, split, {"train": (5, 10), "validation": (11, 12), "test": (13, 16)})
        return {"lo": lo, "hi": hi, "r": _rets(rng, n, daily), "sym": pick_symbol(rng, split)}

    def valid(self, p):
        return any(p["r"]) and p["lo"] > 0

    def fields(self, p):
        return {"lo": fmt(p["lo"]), "hi": fmt(p["hi"]), "r": fl(p["r"]), "sym": p["sym"]}

    def ann_var(self, p):
        r = p["r"]
        return sum(x * x for x in r) / len(r) * 365

    def solve(self, p):
        v = self.ann_var(p)
        lab = "LOW_VOL" if v < p["lo"] ** 2 else "HIGH_VOL" if v > p["hi"] ** 2 else "NORMAL_VOL"
        steps = [f"Mean squared daily return = {show(v / 365)}; annualized variance = × 365 = {show(v)}.",
                 f"Annualized vol = sqrt({show(v)}) = {show(fsqrt(v), 2)}%.",
                 f"Compare with {fmt(p['lo'])}% and {fmt(p['hi'])}% → {lab}."]
        return labelsol(lab, self.LABELS, steps, opposites={"LOW_VOL": "HIGH_VOL", "HIGH_VOL": "LOW_VOL"},
                        difficulty=2 + (len(p["r"]) > 8), signature=(lab,))

    def accept(self, p, sol):
        vol = math.sqrt(float(self.ann_var(p)))
        return all(abs(vol - float(t)) / float(t) > 0.03 for t in (p["lo"], p["hi"]))

    def alt(self, p):
        vol = math.sqrt(math.fsum(float(x) ** 2 for x in p["r"]) / len(p["r"])) * math.sqrt(365)
        return "LOW_VOL" if vol < float(p["lo"]) else "HIGH_VOL" if vol > float(p["hi"]) else "NORMAL_VOL"


class Vol(QLFamily):
    name = "ql_vol"
    description = "time series and volatility"
    variants = (EWMA(), RealizedVol(), VolHorizon(), Garch(), Regime())
