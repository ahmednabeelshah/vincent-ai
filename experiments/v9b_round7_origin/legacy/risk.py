"""Risk and performance metrics with explicitly stated conventions.

* Sharpe = mean / sample standard deviation (n - 1) × sqrt(periods per year), risk-free 0.
* Sortino (held out) = mean / downside deviation, DD = sqrt(Σ min(r, 0)^2 / n) over ALL n periods, target 0.
* Max drawdown = max over t of (running peak - equity_t) / running peak, in percent.
* Profit factor = gross profit / gross loss; win rate counts only strictly positive trades as wins.
* Historical VaR(α) = -(k-th smallest return), k = ceil((1 - α) n); ES = -(mean of the k smallest returns).
Second solvers: float ``statistics`` (sqrt quantities), O(n^2) brute force drawdown, counting-based quantiles.
"""
from __future__ import annotations

import math
import statistics
from fractions import Fraction

from .core import Family, Solution, Variant, banded, dec_sqrt, exact_str, fmt, near_tie, show


def _returns(rng, n, scale, drift):
    return [Fraction(round(rng.gauss(drift, 1) * scale * 100)) / 100 for _ in range(n)]


def _fmt_list(xs):
    return ", ".join(fmt(x) for x in xs)


ANN = {1: "no annualization (per-period Sharpe)", 12: "monthly returns, annualize with sqrt(12)",
       52: "weekly returns, annualize with sqrt(52)", 252: "daily returns, annualize with sqrt(252)",
       365: "daily returns (crypto trades every day), annualize with sqrt(365)"}


class RiskSharpe(Variant):
    name = "risk.sharpe"
    templates = (
        "Period returns (%): {rets}. Using {ann}, risk-free rate 0, mean divided by the sample standard deviation (n − 1), what is the Sharpe ratio to 2 decimals?",
        "A strategy's returns in percent were {rets}. Compute its Sharpe ratio: mean / sample SD (ddof = 1), {ann}, zero risk-free rate. Two decimals.",
        "Sharpe ratio (2 dp) for the return series {rets} (percent per period). Convention: {ann}; sample standard deviation; no risk-free deduction.",
        "Returns per period: {rets} (%). Sharpe = average / standard deviation with n−1 in the denominator, {ann}, rf = 0. Report to 2 decimals.",
        "Evaluate the Sharpe ratio of {rets} (period returns in %), {ann}, sample SD, rf 0. Round to 2 dp.",
    )

    def band_params(self):
        return {"scale": (0.2, 12.0)}

    def sample(self, rng, split):
        scale = banded(rng, split, 0.2, 12.0, 3)
        while True:
            rets = _returns(rng, rng.randint(8, 24), float(scale), rng.uniform(-0.4, 0.6))
            if len(set(rets)) > 1 and sum(rets) != 0:
                return {"scale": scale, "rets": rets, "k": rng.choice(list(ANN))}

    def fields(self, p):
        return {"rets": _fmt_list(p["rets"]), "ann": ANN[p["k"]]}

    def solve(self, p):
        r, n = p["rets"], len(p["rets"])
        mean = sum(r) / n
        var = sum((x - mean) ** 2 for x in r) / (n - 1)
        sd = dec_sqrt(var)
        sr = mean / sd * dec_sqrt(Fraction(p["k"]))
        steps = [f"n = {n}; mean = {show(sum(r))} / {n} = {show(mean, maxp=6)}%.",
                 f"Sample variance = {show(var, maxp=6)}; SD = {show(sd, maxp=6)}%.",
                 f"Per-period Sharpe = {show(mean / sd, maxp=6)}" + ("." if p["k"] == 1 else f"; × sqrt({p['k']}) = {show(sr, maxp=6)}."),
                 f"Rounded: {fmt(sr, 2)}."]
        pop = mean / dec_sqrt(sum((x - mean) ** 2 for x in r) / n) * dec_sqrt(Fraction(p["k"]))
        return Solution(fmt(sr, 2), "decimal", steps, exact=fmt(sr, 30), tolerance={"abs": "0.005"},
                        confusions={"wrong_value": [fmt(pop, 2)]} if fmt(pop, 2) != fmt(sr, 2) else {},
                        difficulty=3 + (p["k"] != 1), signature=(p["k"], int(mean > 0)), alt_tol="1e-9")

    def accept(self, p, sol):
        return len(set(p["rets"])) > 1 and not near_tie(Fraction(sol.exact), 2, Fraction(1, 100))

    def alt(self, p):
        r = [float(x) for x in p["rets"]]
        return statistics.fmean(r) / statistics.stdev(r) * math.sqrt(p["k"])


class RiskMaxDrawdown(Variant):
    name = "risk.max_drawdown"
    templates = (
        "Account equity at the end of each day (USDT): {eq}. What is the maximum drawdown, as a percentage of the running peak, to 2 decimals?",
        "Equity curve: {eq}. Max drawdown = largest (peak − trough)/peak where the peak precedes the trough. Report in % to 2 dp.",
        "Compute the maximum peak-to-trough decline in percent (2 decimals) for the equity series {eq}.",
        "Daily equity marks: {eq}. Report the maximum drawdown relative to the prior running maximum, %, 2 dp.",
        "What is the max drawdown (%) of this equity path, measured from the running high: {eq}? Two decimals.",
    )

    def band_params(self):
        return {"e0": (1000.0, 1000000.0)}

    def sample(self, rng, split):
        e0 = banded(rng, split, 1000.0, 1000000.0, 2)
        n = rng.randint(8, 30)
        eq, v = [e0], float(e0)
        for _ in range(n - 1):
            v *= 1 + rng.gauss(0.002, 0.03)
            eq.append(Fraction(f"{v:.2f}"))
        return {"e0": e0, "eq": eq}

    def fields(self, p):
        return {"eq": _fmt_list(p["eq"])}

    def solve(self, p):
        peak, best, at = p["eq"][0], Fraction(0), None
        for v in p["eq"]:
            peak = max(peak, v)
            dd = (peak - v) / peak
            if dd > best:
                best, at = dd, (peak, v)
        mdd = best * 100
        if at is None:
            steps = ["The equity never falls below a prior peak, so the drawdown is 0."]
        else:
            steps = [f"Track the running peak; the largest decline is from peak {fmt(at[0])} to {fmt(at[1])}.",
                     f"Drawdown = ({fmt(at[0])} - {fmt(at[1])}) / {fmt(at[0])} = {show(best, maxp=8)} = {show(mdd, maxp=6)}%."]
        steps.append(f"Rounded: {fmt(mdd, 2)}%.")
        return Solution(fmt(mdd, 2), "decimal", steps, exact=exact_str(mdd), tolerance={"abs": "0.005"}, unit="%",
                        difficulty=2 + (len(p["eq"]) > 15), signature=(len(p["eq"]) // 8,))

    def accept(self, p, sol):
        return Fraction(sol.exact) > 0 and not near_tie(Fraction(sol.exact), 2, Fraction(1, 1000))

    def alt(self, p):
        e = p["eq"]
        return max(((e[i] - e[j]) / e[i] for i in range(len(e)) for j in range(i, len(e))), default=Fraction(0)) * 100


def _trades(rng, scale, n):
    """n non-zero trade PnLs containing at least one win and one loss."""
    while True:
        out = []
        for _ in range(n):
            win = rng.random() < 0.5
            v = Fraction(round(rng.uniform(0.1, 1.0) * scale * (1.6 if win else 1.0) * 100)) / 100
            out.append(v if win else -v)
        if any(x > 0 for x in out) and any(x < 0 for x in out):
            return out


class RiskProfitFactor(Variant):
    name = "risk.profit_factor"
    templates = (
        "Closed trade PnLs (USDT): {pnl}. What is the profit factor (gross profit / gross loss), to 3 decimals?",
        "Trade results: {pnl}. Profit factor = sum of winning trades / absolute sum of losing trades. Give 3 dp.",
        "Compute the profit factor of this trade list (USDT): {pnl}. Three decimals.",
        "A backtest produced the per-trade PnL {pnl}. Report its profit factor to 3 decimal places.",
        "Profit factor (3 dp) for trades {pnl}?",
    )

    def band_params(self):
        return {"scale": (5.0, 50000.0)}

    def sample(self, rng, split):
        scale = banded(rng, split, 5.0, 50000.0, 2)
        return {"scale": scale, "pnl": _trades(rng, float(scale), rng.randint(6, 20))}

    def fields(self, p):
        return {"pnl": _fmt_list(p["pnl"])}

    def solve(self, p):
        gp = sum(x for x in p["pnl"] if x > 0)
        gl = -sum(x for x in p["pnl"] if x < 0)
        pf = gp / gl
        steps = [f"Gross profit = {show(gp)}; gross loss = {show(gl)}.", f"PF = {show(gp)} / {show(gl)} = {show(pf, maxp=8)} ≈ {fmt(pf, 3)}."]
        return Solution(fmt(pf, 3), "decimal", steps, exact=exact_str(pf), tolerance={"abs": "0.0005"},
                        difficulty=2, signature=(int(pf > 1), len(p["pnl"]) // 5))

    def accept(self, p, sol):
        return any(x > 0 for x in p["pnl"]) and any(x < 0 for x in p["pnl"]) and not near_tie(Fraction(sol.exact), 3, Fraction(1, 1000))

    def alt(self, p):
        s = sorted(p["pnl"])
        neg = [x for x in s if x < 0]
        pos = s[len(neg):]
        return sum(pos) / abs(sum(neg))


class RiskWinRate(Variant):
    name = "risk.win_rate"
    templates = (
        "Trade PnLs (USDT): {pnl}. Counting only strictly positive trades as wins (zero is not a win), what is the win rate {how}?",
        "Out of these trades {pnl}, what is the win rate {how}? A trade with PnL exactly 0 is not a win.",
        "Win rate {how} for the trade list {pnl} (wins are PnL > 0)?",
        "Given per-trade results {pnl}, report the share of winning trades (PnL > 0) {how}.",
        "Compute the hit rate {how} of {pnl}; breakeven trades count as non-wins.",
    )

    def band_params(self):
        return {"scale": (5.0, 50000.0)}

    def sample(self, rng, split):
        scale = banded(rng, split, 5.0, 50000.0, 2)
        pnl = _trades(rng, float(scale), rng.randint(6, 25))
        if rng.random() < 0.3:
            pnl[rng.randrange(len(pnl))] = Fraction(0)
        return {"scale": scale, "pnl": pnl, "frac": rng.random() < 0.4}

    def fields(self, p):
        return {"pnl": _fmt_list(p["pnl"]), "how": "as a reduced fraction" if p["frac"] else "in percent, to 2 decimals"}

    def solve(self, p):
        w, n = sum(1 for x in p["pnl"] if x > 0), len(p["pnl"])
        v = Fraction(w, n)
        steps = [f"Wins (PnL > 0) = {w} of {n} trades" + (" (the 0 trade is not a win)." if any(x == 0 for x in p["pnl"]) else ".")]
        if p["frac"]:
            ans = f"{v.numerator}/{v.denominator}"
            steps.append(f"Win rate = {w}/{n} = {ans}.")
            return Solution(ans, "fraction", steps, difficulty=1, signature=("frac",))
        pctv = v * 100
        steps.append(f"Win rate = {w}/{n} × 100 = {show(pctv, maxp=6)} ≈ {fmt(pctv, 2)}%.")
        return Solution(fmt(pctv, 2), "decimal", steps, exact=exact_str(pctv), tolerance={"abs": "0.005"}, unit="%",
                        difficulty=1 + any(x == 0 for x in p["pnl"]), signature=("pct",))

    def accept(self, p, sol):
        return p["frac"] or not near_tie(Fraction(sol.exact), 2, Fraction(1, 1000))

    def alt(self, p):
        w = len([1 for x in sorted(p["pnl"], reverse=True) if x > 0])
        return Fraction(w, len(p["pnl"])) * (1 if p["frac"] else 100)


class RiskExpectancy(Variant):
    name = "risk.expectancy"
    templates = (
        "A setup wins {wr}% of the time; the average win is {aw}R and the average loss is {al}R. What is its expectancy per trade in R, {fmt_hint}?",
        "Expectancy (R per trade) = win rate × average win − loss rate × average loss. Win rate {wr}%, average win {aw}R, average loss {al}R. Answer {fmt_hint}.",
        "With a {wr}% hit rate, +{aw}R average winners and −{al}R average losers, what is the expected R per trade ({fmt_hint})?",
        "Per-trade expectancy in R for: win rate {wr}%, avg win {aw}R, avg loss {al}R ({fmt_hint}).",
        "What does each trade earn on average, in R, if {wr}% of trades win {aw}R on average and the rest lose {al}R on average? {Fmt_hint}.",
    )

    def band_params(self):
        return {"aw": (0.3, 8.0)}

    def sample(self, rng, split):
        return {"wr": Fraction(rng.randint(150, 800), 10), "aw": banded(rng, split, 0.3, 8.0, 2),
                "al": Fraction(rng.randint(30, 150), 100)}

    def fields(self, p):
        return {"wr": fmt(p["wr"]), "aw": fmt(p["aw"]), "al": fmt(p["al"]), "fmt_hint": "exactly (as a decimal)",
                "Fmt_hint": "Give the exact decimal"}

    def solve(self, p):
        w = p["wr"] / 100
        e = w * p["aw"] - (1 - w) * p["al"]
        steps = [f"Win rate = {show(w)}, loss rate = {show(1 - w)}.",
                 f"E = {show(w)} × {fmt(p['aw'])} - {show(1 - w)} × {fmt(p['al'])} = {show(w * p['aw'])} - {show((1 - w) * p['al'])} = {fmt(e)} R."]
        return Solution(fmt(e), "decimal", steps, unit="R", confusions={"wrong_value": [fmt(w * p["aw"] - w * p["al"])]},
                        difficulty=2 + (e < 0), signature=(int(e > 0),))

    def accept(self, p, sol):
        return Fraction(sol.answer) != 0

    def alt(self, p):
        # simulate 1000 trades with exact counts
        wins = p["wr"] * 10
        return (wins * p["aw"] - (1000 - wins) * p["al"]) / 1000


class _Tail(Variant):
    def band_params(self):
        return {"scale": (0.2, 15.0)}

    def sample(self, rng, split):
        scale = banded(rng, split, 0.2, 15.0, 3)
        n = rng.randint(20, 40)
        return {"scale": scale, "rets": _returns(rng, n, float(scale), 0.05), "alpha": rng.choice((90, 95, 95, 99)) if n >= 30 else rng.choice((90, 95))}

    def fields(self, p):
        return {"rets": _fmt_list(p["rets"]), "alpha": p["alpha"], "n": len(p["rets"])}

    def k(self, p):
        return math.ceil((100 - p["alpha"]) * len(p["rets"]) / 100)


class RiskVaR(_Tail):
    name = "risk.var_hist"
    templates = (
        "Daily returns (%) of a strategy over {n} days: {rets}. Historical {alpha}% VaR convention: sort ascending, take the k-th smallest return with k = ceil((1 − {alpha}%) × n), and report VaR as its negative (a positive loss in %). What is the VaR?",
        "Return sample (n = {n}, in %): {rets}. Compute historical VaR at {alpha}% confidence as −r_(k), where r_(k) is the k-th order statistic (ascending) and k = ceil(n × (1 − {alpha}/100)). Answer in %.",
        "Using the empirical distribution {rets} (percent, {n} observations), what is the {alpha}% historical value-at-risk? Rule: k = ceil((1-α)·n), VaR = negative of the k-th lowest return.",
        "{n} observed returns (%): {rets}. Historical VaR({alpha}%) defined as minus the ceil((1−α)n)-th smallest return. Report it in percent.",
        "Empirical {alpha}% VaR (positive loss in %) of the series {rets}, using the k-th smallest return with k = ceil((1 − α)·n), n = {n}.",
    )

    def solve(self, p):
        s = sorted(p["rets"])
        k = self.k(p)
        v = -s[k - 1]
        steps = [f"n = {len(s)}, k = ceil({(100 - p['alpha'])}% × {len(s)}) = {k}.",
                 f"Sorted lowest returns: {_fmt_list(s[:k + 1])} …; the {k}-th smallest is {fmt(s[k - 1])}.",
                 f"VaR = -({fmt(s[k - 1])}) = {fmt(v)}%."]
        return Solution(fmt(v), "decimal", steps, unit="%", difficulty=2 + (k > 2), signature=(p["alpha"], k))

    def accept(self, p, sol):
        s = sorted(p["rets"])
        return s[self.k(p) - 1] < 0 and len(set(s[:self.k(p) + 1])) == len(s[:self.k(p) + 1])

    def alt(self, p):
        k = self.k(p)
        for c in sorted(set(p["rets"])):
            if sum(1 for x in p["rets"] if x <= c) >= k:
                return -c


class RiskES(_Tail):
    name = "risk.es_hist"
    templates = (
        "Daily returns (%) over {n} days: {rets}. Historical expected shortfall at {alpha}%: average the k smallest returns, k = ceil((1 − {alpha}%) × n), and report the negative of that average (positive loss, %, 4 decimals).",
        "Return sample (n = {n}, %): {rets}. ES({alpha}%) = −mean of the ceil(n(1−α)) lowest returns. Four decimal places.",
        "What is the {alpha}% historical expected shortfall of {rets} (percent returns, {n} obs)? Use the k = ceil((1-α)n) worst returns, average them, negate. 4 dp.",
        "{n} returns in %: {rets}. Report historical ES at {alpha}% (mean of the k worst outcomes with k = ceil((1−α)·n), sign flipped), to 4 dp.",
        "Expected shortfall ({alpha}%, historical, k = ceil((1 − α)·n) tail observations) of the series {rets}; give a positive % to 4 decimals.",
    )

    def solve(self, p):
        s = sorted(p["rets"])
        k = self.k(p)
        es = -sum(s[:k]) / k
        steps = [f"n = {len(s)}, k = ceil({(100 - p['alpha'])}% × {len(s)}) = {k}.",
                 f"The {k} smallest returns: {_fmt_list(s[:k])}; mean = {show(sum(s[:k]))} / {k} = {show(-es, maxp=8)}.",
                 f"ES = {show(es, maxp=8)} ≈ {fmt(es, 4)}%."]
        return Solution(fmt(es, 4), "decimal", steps, exact=exact_str(es), tolerance={"abs": "0.00005"}, unit="%",
                        confusions={"wrong_value": [fmt(-s[k - 1], 4)]}, difficulty=3, signature=(p["alpha"], k))

    def accept(self, p, sol):
        return Fraction(sol.exact) > 0 and not near_tie(Fraction(sol.exact), 4, Fraction(1, 1000))

    def alt(self, p):
        k = self.k(p)
        rest, tot = list(p["rets"]), Fraction(0)
        for _ in range(k):
            m = min(rest)
            rest.remove(m)
            tot += m
        return -tot / k


class RiskSortino(Variant):
    """HELD OUT (test only)."""
    name = "risk.sortino"
    holdout = True
    templates = (
        "Period returns (%): {rets}. Sortino ratio convention: target 0, downside deviation = sqrt(Σ min(r, 0)² / n) over ALL n periods, Sortino = mean / downside deviation, no annualization. Report to 2 decimals.",
        "Compute the per-period Sortino ratio of {rets} (percent returns) with target return 0 and downside deviation sqrt(mean over all periods of min(r,0)^2). Two decimals.",
    )

    def band_params(self):
        return {"scale": (0.2, 12.0)}

    def sample(self, rng, split):
        scale = banded(rng, split, 0.2, 12.0, 3)
        while True:
            rets = _returns(rng, rng.randint(8, 24), float(scale), rng.uniform(0.0, 0.6))
            if any(x < 0 for x in rets):
                return {"scale": scale, "rets": rets}

    def fields(self, p):
        return {"rets": _fmt_list(p["rets"])}

    def solve(self, p):
        r, n = p["rets"], len(p["rets"])
        mean = sum(r) / n
        dd2 = sum((min(x, Fraction(0)) ** 2 for x in r), Fraction(0)) / n
        dd = dec_sqrt(dd2)
        s = mean / dd
        steps = [f"Mean = {show(mean, maxp=6)}%.", f"Downside: Σ min(r,0)² / {n} = {show(dd2, maxp=6)}; DD = {show(dd, maxp=6)}.",
                 f"Sortino = {show(mean, maxp=6)} / {show(dd, maxp=6)} = {show(s, maxp=6)} ≈ {fmt(s, 2)}."]
        return Solution(fmt(s, 2), "decimal", steps, exact=fmt(s, 30), tolerance={"abs": "0.005"}, difficulty=4,
                        signature=(int(mean > 0),), alt_tol="1e-9")

    def accept(self, p, sol):
        return any(x < 0 for x in p["rets"]) and not near_tie(Fraction(sol.exact), 2, Fraction(1, 100))

    def alt(self, p):
        r = [float(x) for x in p["rets"]]
        return statistics.fmean(r) / math.sqrt(statistics.fmean([min(x, 0.0) ** 2 for x in r]))


class Risk(Family):
    name = "risk"
    description = "Sharpe, max drawdown, profit factor, win rate, expectancy, historical VaR/ES (Sortino held out)."
    variants = (RiskSharpe(), RiskMaxDrawdown(), RiskProfitFactor(), RiskWinRate(), RiskExpectancy(), RiskVaR(), RiskES(),
                RiskSortino())
