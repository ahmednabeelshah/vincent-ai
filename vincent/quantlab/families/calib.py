"""Forecast calibration: Brier score, expected calibration error (from a bin table or from raw forecasts),
calibration direction label, and log loss (held out).

Independent solvers: the Murphy-style expansion Σp² - 2Σpy + Σy for Brier, re-binning raw forecasts with integer
arithmetic for ECE, per-bin signed gaps aggregated differently for the direction label, float logs for log loss.
"""
from __future__ import annotations

import math
from fractions import Fraction

from ..base import QLFamily, QLVariant, dec_places, fl, fln, fmt, labelsol, numsol, show, split_int

N_RANGE = {"train": (6, 16), "validation": (17, 19), "test": (20, 26)}


def _forecasts(rng, n, bias):
    ps, ys = [], []
    for _ in range(n):
        p = Fraction(rng.randint(2, 98), 100)
        truth = min(0.99, max(0.01, float(p) + bias + rng.gauss(0, 0.1)))
        ps.append(p)
        ys.append(1 if rng.random() < truth else 0)
    return ps, ys


class Brier(QLVariant):
    name = "cal.brier"
    nonneg = True
    alt_kind = "exact-expansion"
    cf_keys = ("p[]",)
    templates = (
        "A signal model issued up-move probabilities [{p}] for {n} days; the outcomes (1 = up, 0 = not) were [{y}]. Compute the Brier score (mean squared difference between probability and outcome). 4 decimals.",
        "Forecasts p = [{p}], realized outcomes y = [{y}]. Brier score = (1/n) Σ (p - y)². Round to 4 dp.",
        "Score these probability forecasts with the Brier score: probabilities [{p}], outcomes [{y}]. 4 decimals.",
        "Brier score (lower is better) of forecasts [{p}] against binary outcomes [{y}]? 4 dp.",
    )

    def sample(self, rng, split):
        n = split_int(rng, split, N_RANGE)
        ps, ys = _forecasts(rng, n, rng.uniform(-0.15, 0.15))
        return {"p": ps, "y": ys}

    def valid(self, p):
        return all(0 < x < 1 for x in p["p"]) and len(p["p"]) == len(p["y"])

    def fields(self, p):
        return {"p": fl(p["p"]), "y": ", ".join(map(str, p["y"])), "n": len(p["p"])}

    def solve(self, p):
        terms = [(a - b) ** 2 for a, b in zip(p["p"], p["y"])]
        v = sum(terms) / len(terms)
        steps = ["Squared errors: " + ", ".join(fmt(t) for t in terms) + ".",
                 f"Sum = {fmt(sum(terms))}; n = {len(terms)}; Brier = {show(v)}."]
        return numsol(v, 4, steps, difficulty=1 + (len(terms) > 10) + (len(terms) > 18), signature=(len(terms) // 6,))

    def alt(self, p):
        P, Y, n = p["p"], p["y"], len(p["p"])
        return (sum(a * a for a in P) - 2 * sum(a * b for a, b in zip(P, Y)) + sum(Y)) / n

    def neg(self, p, sol):
        n = len(p["p"])
        return {"WRONG_FORMULA": (sum(abs(a - b) for a, b in zip(p["p"], p["y"])) / n, "Mean absolute error used instead of squared error."),
                "OFF_BY_ONE": (sum((a - b) ** 2 for a, b in zip(p["p"], p["y"])) / (n - 1), "Divided by n - 1.")}


class ECETable(QLVariant):
    name = "cal.ece_table"
    nonneg = True
    alt_kind = "exact-regroup"
    templates = (
        "Reliability table of a probability model (per bin: number of forecasts, mean forecast, observed frequency): {rows}. Compute the expected calibration error ECE = Σ (n_b / N) |freq_b - conf_b|. 4 decimals.",
        "Calibration bins (count, avg confidence, accuracy): {rows}. What is the ECE (count-weighted mean absolute gap)? Round to 4 dp.",
        "Expected calibration error from the binned summary {rows} (each bin: n, mean predicted probability, empirical hit rate). 4 decimals.",
        "Given the reliability bins {rows} as (count, confidence, frequency), compute ECE weighted by bin counts. 4 dp.",
    )

    def sample(self, rng, split):
        k = split_int(rng, split, {"train": (3, 6), "validation": (7, 7), "test": (8, 10)})
        rows = []
        for b in range(k):
            conf = Fraction(round((b + rng.uniform(0.2, 0.8)) / k * 100), 100)
            rows.append((rng.randint(5, 400), conf, Fraction(max(0, min(100, round((float(conf) + rng.gauss(0, 0.08)) * 100))), 100)))
        return {"rows": rows}

    def valid(self, p):
        return any(c != f for _, c, f in p["rows"])

    def fields(self, p):
        return {"rows": "; ".join(f"({n}, {fmt(c)}, {fmt(f)})" for n, c, f in p["rows"])}

    def solve(self, p):
        N = sum(n for n, _, _ in p["rows"])
        v = sum(Fraction(n, N) * abs(f - c) for n, c, f in p["rows"])
        steps = [f"N = {N}.", "Gaps |freq - conf|: " + ", ".join(fmt(abs(f - c)) for _, c, f in p["rows"]) + ".",
                 f"ECE = Σ n_b |gap_b| / N = {fmt(sum(n * abs(f - c) for n, c, f in p['rows']))} / {N} = {show(v)}."]
        return numsol(v, 4, steps, difficulty=2 + (len(p["rows"]) > 5), signature=(len(p["rows"]),))

    def alt(self, p):
        over = sum(n * (c - f) for n, c, f in p["rows"] if c > f)
        under = sum(n * (f - c) for n, c, f in p["rows"] if f > c)
        return (over + under) / sum(n for n, _, _ in p["rows"])

    def neg(self, p, sol):
        k = len(p["rows"])
        N = sum(n for n, _, _ in p["rows"])
        return {"MISSING_TERM": (sum(abs(f - c) for _, c, f in p["rows"]) / k, "Unweighted mean of the bin gaps."),
                "WRONG_FORMULA": (abs(sum(n * (f - c) for n, c, f in p["rows"])) / N, "Signed gaps netted before taking the absolute value.")}


class ECERaw(QLVariant):
    name = "cal.ece_raw"
    nonneg = True
    alt_kind = "exact-integer-binning"
    cf_keys = ("p[]",)
    templates = (
        "Forecast probabilities [{p}] with outcomes [{y}]. Group forecasts into {b} equal-width bins on [0, 1] (bin j covers [j/{b}, (j+1)/{b}), the last bin includes 1). ECE = Σ_bins (n_b/N) |mean outcome - mean forecast|. 4 decimals.",
        "Compute the expected calibration error with {b} equal-width probability bins for predictions [{p}] and binary results [{y}] (left-closed bins). Round to 4 dp.",
        "Bin the predicted probabilities [{p}] into {b} equal bins over [0,1) (left-closed), compare each bin's average prediction with its hit rate from outcomes [{y}], and report the count-weighted ECE. 4 dp.",
        "ECE ({b} uniform bins, left-closed) for probabilities [{p}] and outcomes [{y}]? 4 decimals.",
    )

    def sample(self, rng, split):
        n = split_int(rng, split, N_RANGE)
        ps, ys = _forecasts(rng, n, rng.uniform(-0.2, 0.2))
        return {"p": ps, "y": ys, "b": rng.choice([2, 4, 5, 10])}

    def valid(self, p):
        return all(0 < x < 1 and dec_places(x) <= 2 for x in p["p"])

    def fields(self, p):
        return {"p": fl(p["p"]), "y": ", ".join(map(str, p["y"])), "b": p["b"]}

    def bins(self, p):
        out = {}
        for a, y in zip(p["p"], p["y"]):
            j = min(p["b"] - 1, int(a * p["b"]))
            out.setdefault(j, []).append((a, y))
        return out

    def solve(self, p):
        N = len(p["p"])
        steps, v = [], Fraction(0)
        for j, xs in sorted(self.bins(p).items()):
            conf = sum(a for a, _ in xs) / len(xs)
            acc = Fraction(sum(y for _, y in xs), len(xs))
            v += Fraction(len(xs), N) * abs(acc - conf)
            steps.append(f"Bin {j} (n = {len(xs)}): mean forecast {show(conf)}, hit rate {show(acc)}, gap {show(abs(acc - conf))}.")
        steps.append(f"ECE = Σ (n_b/{N}) gap_b = {show(v)}.")
        return numsol(v, 4, steps, difficulty=3 + (N > 12) + (p["b"] == 10), signature=(p["b"],))

    def alt(self, p):
        # integer binning: forecast in hundredths h -> bin floor(h * b / 100); per-bin |Σy - Σp| summed / N
        sums = {}
        for a, y in zip(p["p"], p["y"]):
            h = int(a * 100)
            j = min(p["b"] - 1, h * p["b"] // 100)
            s = sums.setdefault(j, [Fraction(0), 0])
            s[0] += a
            s[1] += y
        return sum(abs(s[1] - s[0]) for s in sums.values()) / len(p["p"])

    def neg(self, p, sol):
        bins = self.bins(p)
        un = sum(abs(Fraction(sum(y for _, y in xs), len(xs)) - sum(a for a, _ in xs) / len(xs)) for xs in bins.values()) / len(bins)
        return {"MISSING_TERM": (un, "Bins averaged without count weights.")}


class Direction(ECETable):
    name = "cal.direction"
    alt_kind = "exact-signed-gaps"
    cf_keys = ("t",)
    templates = (
        "Reliability bins (count, mean forecast, observed frequency): {rows}. Compute the count-weighted mean of (mean forecast - observed frequency). If it exceeds {t}, the model is OVERCONFIDENT_UP (forecasts too high); below -{t}, UNDERFORECAST; otherwise CALIBRATED.",
        "Binned calibration summary {rows} as (n, conf, freq). Weighted average bias B = Σ n (conf - freq) / Σ n. Label: B > {t} → OVERCONFIDENT_UP, B < -{t} → UNDERFORECAST, else CALIBRATED.",
        "Classify the forecast bias from the bins {rows} (count, average probability, hit rate): weighted bias above {t} is OVERCONFIDENT_UP, below -{t} is UNDERFORECAST, otherwise CALIBRATED.",
        "Is the model CALIBRATED, OVERCONFIDENT_UP or UNDERFORECAST? Bins (n, confidence, frequency): {rows}; tolerance ±{t} on the count-weighted bias conf − freq.",
    )
    LABELS = ("CALIBRATED", "OVERCONFIDENT_UP", "UNDERFORECAST")

    def sample(self, rng, split):
        p = super().sample(rng, split)
        shift = rng.choice([-1, 0, 1]) * rng.uniform(0.03, 0.12)
        p["rows"] = [(n, c, Fraction(max(0, min(100, round((float(f) - shift) * 100))), 100)) for n, c, f in p["rows"]]
        p["t"] = Fraction(rng.choice([1, 2, 3]), 100)
        return p

    def valid(self, p):
        return super().valid(p) and p["t"] > 0

    def fields(self, p):
        return dict(super().fields(p), t=fmt(p["t"]))

    def bias(self, p):
        return sum(n * (c - f) for n, c, f in p["rows"]) / sum(n for n, _, _ in p["rows"])

    def solve(self, p):
        b = self.bias(p)
        lab = "OVERCONFIDENT_UP" if b > p["t"] else "UNDERFORECAST" if b < -p["t"] else "CALIBRATED"
        steps = [f"Weighted bias = Σ n (conf - freq) / Σ n = {show(b)}.", f"Compare with ±{fmt(p['t'])} → {lab}."]
        return labelsol(lab, self.LABELS, steps, opposites={"OVERCONFIDENT_UP": "UNDERFORECAST", "UNDERFORECAST": "OVERCONFIDENT_UP"},
                        difficulty=2 + (len(p["rows"]) > 5), signature=(lab,))

    def accept(self, p, sol):
        b = self.bias(p)
        return abs(abs(b) - p["t"]) > Fraction(2, 1000)

    def alt(self, p):
        N = sum(n for n, _, _ in p["rows"])
        conf = sum(n * c for n, c, _ in p["rows"]) / N
        freq = sum(n * f for n, _, f in p["rows"]) / N
        d = conf - freq
        return "OVERCONFIDENT_UP" if d > p["t"] else "UNDERFORECAST" if d < -p["t"] else "CALIBRATED"


class LogLoss(Brier):
    name = "cal.logloss"
    nonneg = True
    holdout = True
    alt_kind = "float"
    templates = (
        "Forecast probabilities [{p}] for binary outcomes [{y}]. Compute the mean log loss -(1/n) Σ [y ln p + (1 - y) ln(1 - p)] (natural log). 4 decimals.",
        "Cross-entropy (natural log, averaged) of predictions [{p}] against outcomes [{y}]? 4 dp.",
        "Average negative log-likelihood of the outcomes [{y}] under forecasts [{p}] (ln). Round to 4 decimals.",
    )

    def solve(self, p):
        terms = [-(fln(a) if y else fln(1 - a)) for a, y in zip(p["p"], p["y"])]
        v = sum(terms) / len(terms)
        steps = ["Per-forecast losses -ln(p) for y = 1 and -ln(1 - p) for y = 0: " + ", ".join(show(t, 4) for t in terms) + ".",
                 f"Mean = {show(v)}."]
        return numsol(v, 4, steps, irrational=True, difficulty=4)

    def alt(self, p):
        return -math.fsum(math.log(float(a)) if y else math.log1p(-float(a)) for a, y in zip(p["p"], p["y"])) / len(p["p"])

    def neg(self, p, sol):
        return {"WRONG_FORMULA": (-sum(fln(a) for a in p["p"]) / len(p["p"]), "Used -ln(p) for every forecast regardless of outcome.")}


class Calib(QLFamily):
    name = "ql_calib"
    description = "forecast calibration"
    variants = (Brier(), ECETable(), ECERaw(), Direction(), LogLoss())
