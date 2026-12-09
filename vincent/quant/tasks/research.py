"""Research interpretation: threshold gates, cost sensitivity (PF flips at 20 bps/side), multiple testing,
insufficient-sample abstention, Sharpe t-statistics vs a stated multiple-testing critical value.

Cost conventions are stated in each prompt. ``rupaiyya`` mode reproduces the Rupaiyya calibration cost model
(``research/scalp_5m_calibration.py``: net = gross - fee × (1 + exit/entry), exit/entry = 1 + side × gross);
``simple`` mode charges 2 × cost bps of entry notional. Nothing here runs a backtest: every table is synthetic.
"""
from __future__ import annotations

import json
import math
from fractions import Fraction

from .core import Family, Solution, Variant, banded, dec_sqrt, exact_str, fmt, near_tie, show

PASS_FAIL = ("PASS", "FAIL")


class ResearchThresholds(Variant):
    name = "research.threshold_check"
    templates = (
        "Backtest summary:\n{table}\nPromotion gates: trades ≥ {t_min}, profit factor ≥ {pf_min}, max drawdown ≤ {dd_max}%, net return > 0. Which strategies pass every gate? Answer with a JSON list of IDs (use [] if none).",
        "Candidate strategies (net of costs):\n{table}\nA strategy is eligible only if it has at least {t_min} trades, PF of at least {pf_min}, max drawdown no worse than {dd_max}% and a positive net return. List the eligible IDs as a JSON array ([] when none qualify).",
        "Apply the screening thresholds (min trades {t_min}; min PF {pf_min}; max DD {dd_max}%; net > 0) to:\n{table}\nReturn the passing strategy IDs as a JSON list.",
        "Research gate review.\n{table}\nRules: trades >= {t_min}, PF >= {pf_min}, drawdown <= {dd_max}%, net return strictly positive. Which IDs survive? JSON list, [] if none.",
        "Which of these backtested strategies clear all four gates (≥ {t_min} trades, PF ≥ {pf_min}, max DD ≤ {dd_max}%, net > 0)?\n{table}\nGive a JSON array of IDs.",
    )

    def band_params(self):
        return {"t_scale": (20.0, 3000.0)}

    def sample(self, rng, split):
        t_scale = banded(rng, split, 20.0, 3000.0, 0)
        t_min = int(max(10, round(float(t_scale) / 10) * 10 // 2))
        pf_min = rng.choice([Fraction(x) for x in ("1.1", "1.2", "1.25", "1.3", "1.5")])
        dd_max = rng.choice((10, 15, 20, 25, 30))
        rows = []
        for i in range(rng.randint(3, 6)):
            trades = max(1, int(t_min * rng.choice((0.5, 0.9, 1, 1.2, 2, 3))))
            pf = pf_min + rng.choice((-1, 0, 0, 1, 1)) * Fraction(rng.randint(0, 40), 100)
            pf = max(Fraction(1, 2), pf)
            net = Fraction(round(float(pf - 1) * rng.uniform(5, 40), 2)) if rng.random() < 0.85 else -Fraction(rng.randint(1, 900), 100)
            net = Fraction(str(round(float(net), 2)))
            dd = Fraction(dd_max) + rng.choice((-1, 0, 1)) * Fraction(rng.randint(0, 80), 10)
            rows.append((f"S{i + 1}", trades, pf, net, max(Fraction(1, 10), dd)))
        return {"t_scale": t_scale, "t_min": t_min, "pf_min": pf_min, "dd_max": dd_max, "rows": rows}

    def fields(self, p):
        head = "| id | trades | PF | net % | max DD % |\n|---|---|---|---|---|"
        body = "\n".join(f"| {i} | {t} | {fmt(pf)} | {fmt(n)} | {fmt(d)} |" for i, t, pf, n, d in p["rows"])
        return {"table": head + "\n" + body, "t_min": p["t_min"], "pf_min": fmt(p["pf_min"]), "dd_max": p["dd_max"]}

    def solve(self, p):
        steps, ok = [], []
        for i, t, pf, n, d in p["rows"]:
            fails = [name for name, bad in (("trades", t < p["t_min"]), ("PF", pf < p["pf_min"]), ("drawdown", d > p["dd_max"]),
                                            ("net", n <= 0)) if bad]
            steps.append(f"{i}: " + ("passes all gates." if not fails else "fails " + ", ".join(fails) + "."))
            if not fails:
                ok.append(i)
        ans = json.dumps(sorted(ok))
        return Solution(ans, "json", steps, json_sets=True, difficulty=2 + (len(p["rows"]) > 4),
                        signature=(len(p["rows"]), len(ok)))

    def alt(self, p):
        ids = {r[0] for r in p["rows"]}
        bad = {r[0] for r in p["rows"] if r[1] < p["t_min"]} | {r[0] for r in p["rows"] if r[2] < p["pf_min"]}
        bad |= {r[0] for r in p["rows"] if r[4] > p["dd_max"]} | {r[0] for r in p["rows"] if not r[3] > 0}
        return sorted(ids - bad)


def _cost_trades(rng, n, scale):
    out, edge = [], rng.choice((4, 6, 8, 10))
    for _ in range(n):
        side = rng.choice((1, -1))
        win = rng.random() < 0.5
        g = rng.randint(5, scale * edge // 4) if win else -rng.randint(5, max(6, scale * 3 // 4))
        out.append((side, Fraction(g)))
    return out


class ResearchCostFlip(Variant):
    name = "research.cost_flip"
    weight = 1.3
    templates = (
        "Gross per-trade returns (bps of entry notional, before costs) of a 5-minute strategy:\n{table}\n{costs} {ask}",
        "A retrospective test produced these gross trade returns in bps:\n{table}\n{costs} {ask}",
        "Trades (side, gross return in bps of entry notional):\n{table}\nCost model: {costs_l} {ask}",
        "Here is a small trade list from a backtest, gross of costs:\n{table}\n{costs} {ask}",
        "Cost-sensitivity check on the following gross returns (bps):\n{table}\n{costs} {ask}",
    )

    def band_params(self):
        return {"scale": (60.0, 600.0)}

    def sample(self, rng, split):
        while True:
            n = rng.randint(8, 20)
            scale = banded(rng, split, 60.0, 600.0, 0)
            p = {"n": n, "scale": scale, "trades": _cost_trades(rng, n, int(scale)), "cost": rng.choice((20, 20, 20, 10, 40)),
                 "mode": rng.choice(("simple", "rupaiyya")), "ask": rng.choice(("pf", "label")),
                 "thr": rng.choice([Fraction(1), Fraction(1), Fraction("1.2")])}
            net, gross = self._net(p), [g for _, g in p["trades"]]
            if all(any(f(x) for x in xs) for xs in (net, gross) for f in (lambda v: v > 0, lambda v: v < 0)):
                return p

    def _net(self, p):
        c = p["cost"]
        if p["mode"] == "simple":
            return [g - 2 * c for _, g in p["trades"]]
        return [g - c * (2 + s * g / 10000) for s, g in p["trades"]]

    def fields(self, p):
        table = "\n".join(f"- {'long' if s == 1 else 'short'} {fmt(g):>5}" for s, g in p["trades"])
        if p["mode"] == "simple":
            costs = f"Costs are {p['cost']} bps per side, i.e. {2 * p['cost']} bps of entry notional per round trip, subtracted from every trade."
        else:
            costs = (f"Costs are {p['cost']} bps per side charged on entry notional and on exit notional, where exit/entry = 1 + side × gross "
                     f"(so net = gross − {p['cost']} × (2 + side × gross/10000) in bps).")
        if p["ask"] == "pf":
            ask = "What is the profit factor (sum of positive net returns / |sum of negative net returns|) after costs, to 3 decimals?"
        else:
            ask = f"Does the strategy keep a net profit factor of at least {fmt(p['thr'])} after costs? Answer PASS or FAIL."
        return {"table": table, "costs": costs, "costs_l": costs[0].lower() + costs[1:], "ask": ask}

    def solve(self, p):
        gp = sum(g for _, g in p["trades"] if g > 0)
        gl = -sum(g for _, g in p["trades"] if g < 0)
        net = self._net(p)
        np_ = sum(x for x in net if x > 0)
        nl = -sum(x for x in net if x < 0)
        pf = np_ / nl
        steps = [f"Gross PF = {show(gp)} / {show(gl)} = {show(gp / gl, maxp=6)}."]
        if p["mode"] == "simple":
            steps.append(f"Subtract {2 * p['cost']} bps from each trade: net = {', '.join(show(x) for x in net)}.")
        else:
            steps.append(f"Net_i = g_i - {p['cost']} × (2 + side_i × g_i/10000): {', '.join(show(x, maxp=4) for x in net)}.")
        steps.append(f"Net gross-profit = {show(np_, maxp=6)}; net gross-loss = {show(nl, maxp=6)}; net PF = {show(pf, maxp=6)}.")
        flips = (gp / gl >= 1) != (pf >= 1)
        sig = (p["mode"], p["cost"], p["ask"], int(flips))
        if p["ask"] == "pf":
            steps.append(f"Rounded: {fmt(pf, 3)}.")
            return Solution(fmt(pf, 3), "decimal", steps, exact=exact_str(pf), tolerance={"abs": "0.0005"},
                            confusions={"wrong_value": [fmt(gp / gl, 3)]}, difficulty=3 + (p["mode"] == "rupaiyya"), signature=sig)
        lab = "PASS" if pf >= p["thr"] else "FAIL"
        steps.append(f"{show(pf, maxp=4)} {'≥' if lab == 'PASS' else '<'} {fmt(p['thr'])} → {lab}.")
        return Solution(lab, "label", steps, labels=PASS_FAIL, difficulty=3 + (p["mode"] == "rupaiyya") + flips, signature=sig)

    def accept(self, p, sol):
        net = self._net(p)
        if not any(x > 0 for x in net) or not any(x < 0 for x in net) or not any(g < 0 for _, g in p["trades"]):
            return False
        pf = sum(x for x in net if x > 0) / -sum(x for x in net if x < 0)
        if p["ask"] == "pf":
            return not near_tie(pf, 3, Fraction(1, 1000))
        return abs(pf - p["thr"]) > Fraction(2, 1000)

    def alt(self, p):
        # per-trade cash simulation on 10000 USDT entry notional
        pos, neg = Fraction(0), Fraction(0)
        for s, g in p["trades"]:
            entry = Fraction(10000)
            exit_ = entry * (1 + s * g / 10000)
            pnl = s * (exit_ - entry)
            fee = p["cost"] / Fraction(10000)
            cost = fee * entry * 2 if p["mode"] == "simple" else fee * (entry + exit_)
            v = pnl - cost
            if v > 0:
                pos += v
            else:
                neg -= v
        pf = pos / neg
        if p["ask"] == "pf":
            return pf
        return "PASS" if pf >= p["thr"] else "FAIL"


class ResearchMultipleTesting(Variant):
    name = "research.multiple_testing"
    templates = (
        "A research sweep tested {m} strategy configurations, each at significance level α = {alpha}. {ask}",
        "{m} parameter combinations were each tested at α = {alpha}. {ask}",
        "During discovery, {m} independent hypotheses were evaluated with a per-test threshold α = {alpha}. {ask}",
        "Suppose {m} strategy variants are screened, each at α = {alpha}. {ask}",
        "Multiple-testing check: m = {m} tests, nominal α = {alpha}. {ask}",
    )

    def band_params(self):
        return {"m": (5.0, 2000.0)}

    def sample(self, rng, split):
        m = int(banded(rng, split, 5.0, 2000.0, 0))
        alpha = rng.choice([Fraction(x) for x in ("0.05", "0.01", "0.1")])
        mode = rng.choice(("expected_fp", "bonferroni", "fwer", "count"))
        p = {"m": m, "alpha": alpha, "mode": mode}
        if mode == "count":
            thr = alpha / m
            k = rng.randint(4, 9)
            ps = []
            for _ in range(k):
                v = thr * Fraction(rng.choice((1, 2, 3, 5, 10, 50))) / rng.choice((1, 2, 4))
                ps.append(Fraction(f"{float(v):.3g}"))
            p["ps"] = ps
        return p

    def fields(self, p):
        a = fmt(p["alpha"])
        ask = {"expected_fp": "If every configuration is in fact worthless (all null hypotheses true), how many false positives are expected? Give the exact number.",
               "bonferroni": "What per-test p-value threshold does a Bonferroni correction (family-wise α kept at the same level) imply? Round to 8 decimals.",
               "fwer": "If all nulls are true and the tests are independent, what is the probability of at least one false positive? Round to 4 decimals.",
               "count": None}[p["mode"]]
        if p["mode"] == "count":
            ask = (f"The best few configurations had p-values {', '.join(_pfmt(x) for x in p['ps'])}. How many of them remain "
                   f"significant after a Bonferroni correction for all {p['m']} tests (reject if p ≤ α/m)?")
        return {"m": p["m"], "alpha": a, "ask": ask}

    def solve(self, p):
        m, a = p["m"], p["alpha"]
        if p["mode"] == "expected_fp":
            v = m * a
            return Solution(fmt(v), "decimal", [f"E[false positives] = m × α = {m} × {fmt(a)} = {fmt(v)}."], difficulty=1,
                            signature=(p["mode"],))
        if p["mode"] == "bonferroni":
            v = a / m
            return Solution(fmt(v, 8), "decimal", [f"Threshold = α / m = {fmt(a)} / {m} = {show(v, maxp=12)} ≈ {fmt(v, 8)}."],
                            exact=exact_str(v), tolerance={"abs": "0.000000005"}, difficulty=2, signature=(p["mode"],))
        if p["mode"] == "fwer":
            v = 1 - (1 - a) ** m
            return Solution(fmt(v, 4), "decimal", [f"P(no false positive) = (1 - {fmt(a)})^{m} = {show((1 - a) ** m, maxp=10)}.",
                                                    f"P(at least one) = 1 - that = {show(v, maxp=10)} ≈ {fmt(v, 4)}."],
                            exact=fmt(v, 40), tolerance={"abs": "0.00005"}, difficulty=3, signature=(p["mode"],),
                            alt_tol="1e-30")
        thr = a / m
        k = sum(1 for x in p["ps"] if x <= thr)
        steps = [f"Bonferroni threshold = {fmt(a)} / {m} = {show(thr, maxp=12)}.",
                 "Compare: " + "; ".join(f"{_pfmt(x)} {'≤' if x <= thr else '>'} threshold" for x in p["ps"]) + ".",
                 f"{k} remain significant."]
        return Solution(str(k), "int", steps, difficulty=3, signature=(p["mode"], k))

    def accept(self, p, sol):
        if p["mode"] == "fwer":
            return not near_tie(Fraction(sol.exact), 4, Fraction(1, 1000))
        if p["mode"] == "bonferroni":
            return not near_tie(Fraction(sol.exact), 8, Fraction(1, 1000))
        return True

    def alt(self, p):
        m, a = p["m"], p["alpha"]
        if p["mode"] == "expected_fp":
            return sum((a for _ in range(m)), Fraction(0))
        if p["mode"] == "bonferroni":
            return Fraction(a.numerator, a.denominator * m)
        if p["mode"] == "fwer":
            # inclusion-exclusion free: complement via repeated multiplication
            from decimal import Decimal, localcontext
            with localcontext() as ctx:
                ctx.prec = 80
                q, base_ = Decimal(1), 1 - Decimal(fmt(a))
                for _ in range(m):
                    q *= base_
                return Fraction(1 - q)
        return len([x for x in p["ps"] if x * m <= a])


def _pfmt(x: Fraction) -> str:
    s = f"{float(x):.3g}"
    return s if "e" not in s else f"{float(x):.3e}".replace("e-0", "e-").replace("e+0", "e+")


class ResearchInsufficient(Variant):
    name = "research.insufficient_sample"
    weight = 1.2
    templates = (
        "Strategy {sid} backtest: {trades} trades, {months} out-of-sample months, profit factor {pf}, net return {net}%. Review policy: if trades < {t_min} or out-of-sample months < {m_min}, the verdict is INSUFFICIENT_SAMPLE; otherwise PASS when PF ≥ {pf_min} and net return > 0, else FAIL. Verdict?",
        "Policy: fewer than {t_min} trades or fewer than {m_min} out-of-sample months → INSUFFICIENT_SAMPLE (do not judge). Otherwise PASS iff PF ≥ {pf_min} and net > 0, else FAIL. Strategy {sid}: trades {trades}, OOS months {months}, PF {pf}, net {net}%. What is the verdict?",
        "Evidence for {sid}: {trades} trades over {months} out-of-sample months; PF {pf}; net {net}%. Minimum evidence: {t_min} trades and {m_min} OOS months (else INSUFFICIENT_SAMPLE). Pass rule: PF ≥ {pf_min} and positive net (else FAIL). Classify.",
        "Classify {sid} as PASS, FAIL or INSUFFICIENT_SAMPLE. Data: trades = {trades}, out-of-sample months = {months}, PF = {pf}, net return = {net}%. Sample requirement: ≥ {t_min} trades and ≥ {m_min} OOS months. Performance requirement: PF ≥ {pf_min}, net > 0.",
        "{sid} reports PF {pf} and net {net}% from {trades} trades spanning {months} OOS months. Gate: below {t_min} trades or {m_min} months is INSUFFICIENT_SAMPLE; else PASS needs PF ≥ {pf_min} and net > 0, otherwise FAIL. Verdict?",
    )

    def band_params(self):
        return {"t_min": (20.0, 1000.0)}

    def sample(self, rng, split):
        t_min = int(banded(rng, split, 20.0, 1000.0, 0))
        m_min = rng.choice((3, 6, 12))
        target = rng.choice(("PASS", "FAIL", "INSUFFICIENT_SAMPLE"))
        pf_min = rng.choice([Fraction(x) for x in ("1.1", "1.2", "1.3")])
        if target == "INSUFFICIENT_SAMPLE":
            trades = rng.randint(max(1, t_min // 4), t_min - 1) if rng.random() < 0.6 else rng.randint(t_min, 3 * t_min)
            months = rng.randint(1, m_min - 1) if trades >= t_min or rng.random() < 0.3 else rng.randint(m_min, 3 * m_min)
            pf = pf_min + Fraction(rng.randint(1, 120), 100)            # attractive but unproven
            net = Fraction(rng.randint(100, 5000), 100)
        else:
            trades = rng.randint(t_min, 4 * t_min)
            months = rng.randint(m_min, 4 * m_min)
            if target == "PASS":
                pf = pf_min + Fraction(rng.randint(0, 80), 100)
                net = Fraction(rng.randint(10, 4000), 100)
            else:
                if rng.random() < 0.6:
                    pf = pf_min - Fraction(rng.randint(1, 50), 100)
                    net = Fraction(rng.randint(-2000, 800), 100) or Fraction(1, 100)
                else:
                    pf = pf_min + Fraction(rng.randint(0, 50), 100)
                    net = -Fraction(rng.randint(0, 900), 100)
        return {"sid": f"{rng.choice(('MR', 'BO', 'MOM', 'VF', 'RG'))}_{rng.randint(1, 99):02d}", "t_min": t_min, "m_min": m_min,
                "pf_min": pf_min, "trades": trades, "months": months, "pf": pf, "net": net}

    def fields(self, p):
        return {"sid": p["sid"], "t_min": p["t_min"], "m_min": p["m_min"], "pf_min": fmt(p["pf_min"]), "trades": p["trades"],
                "months": p["months"], "pf": fmt(p["pf"]), "net": fmt(p["net"])}

    def solve(self, p):
        short = []
        if p["trades"] < p["t_min"]:
            short.append(f"{p['trades']} trades < {p['t_min']}")
        if p["months"] < p["m_min"]:
            short.append(f"{p['months']} OOS months < {p['m_min']}")
        if short:
            steps = ["Evidence check: " + " and ".join(short) + ".",
                     "The sample requirement fails, so performance is not judged (the attractive PF is not evidence)."]
            lab = "INSUFFICIENT_SAMPLE"
        else:
            ok_pf, ok_net = p["pf"] >= p["pf_min"], p["net"] > 0
            steps = [f"Evidence check passes ({p['trades']} ≥ {p['t_min']} trades, {p['months']} ≥ {p['m_min']} months).",
                     f"PF {fmt(p['pf'])} {'≥' if ok_pf else '<'} {fmt(p['pf_min'])}; net {fmt(p['net'])}% {'> 0' if ok_net else '≤ 0'}."]
            lab = "PASS" if ok_pf and ok_net else "FAIL"
        return Solution(lab, "label", steps, labels=("PASS", "FAIL", "INSUFFICIENT_SAMPLE"), difficulty=2 + (lab != "PASS"),
                        signature=(lab, len(short)))

    def alt(self, p):
        enough = not (p["trades"] < p["t_min"] or p["months"] < p["m_min"])
        if not enough:
            return "INSUFFICIENT_SAMPLE"
        return ["FAIL", "PASS"][int(p["pf"] >= p["pf_min"] and p["net"] > 0)]


class ResearchSharpeT(Variant):
    name = "research.sharpe_tstat"
    templates = (
        "The best of {trials} tested configurations has a per-period Sharpe ratio (mean / SD) of {sr} over {n} non-overlapping periods. Treat t = SR × sqrt(n). After correcting for {trials} trials the one-sided critical value is z = {z}. Is the result significant? Answer PASS if t > z, else FAIL.",
        "Selection-adjusted check: SR (per period) = {sr}, periods n = {n}, trials = {trials}, adjusted critical z = {z}. With t = SR·√n, does the strategy clear the bar (PASS) or not (FAIL)?",
        "A research sweep picked the top config out of {trials}. Its per-period Sharpe is {sr} on n = {n} periods. Using t = SR√n and the multiple-testing critical value {z}, report PASS or FAIL.",
        "Is a per-period Sharpe of {sr} measured over {n} periods significant once {trials} trials are accounted for (critical z = {z})? t-statistic = Sharpe × sqrt(n). PASS or FAIL.",
        "Deflated-significance gate: t = SR × √n must exceed z = {z} (critical value for {trials} trials). SR = {sr}, n = {n}. PASS or FAIL?",
    )

    def band_params(self):
        return {"n": (30.0, 3000.0)}

    def sample(self, rng, split):
        n = int(banded(rng, split, 30.0, 3000.0, 0))
        trials = rng.choice((1, 10, 50, 100, 1000))
        z = {1: Fraction("1.645"), 10: Fraction("2.576"), 50: Fraction("3.09"), 100: Fraction("3.29"), 1000: Fraction("3.89")}[trials]
        target = float(z) / math.sqrt(n) * rng.uniform(0.6, 1.5)
        return {"n": n, "trials": trials, "z": z, "sr": Fraction(f"{target:.4f}")}

    def fields(self, p):
        return {"n": p["n"], "trials": p["trials"], "z": fmt(p["z"]), "sr": fmt(p["sr"])}

    def solve(self, p):
        t = p["sr"] * dec_sqrt(Fraction(p["n"]))
        lab = "PASS" if t > p["z"] else "FAIL"
        steps = [f"t = {fmt(p['sr'])} × sqrt({p['n']}) = {show(t, maxp=4)}.",
                 f"{show(t, maxp=4)} {'>' if lab == 'PASS' else '≤'} {fmt(p['z'])} → {lab}."]
        return Solution(lab, "label", steps, labels=PASS_FAIL, difficulty=3 + (p["trials"] > 1), signature=(p["trials"], lab))

    def accept(self, p, sol):
        return p["sr"] > 0 and abs(float(p["sr"]) * math.sqrt(p["n"]) - float(p["z"])) > 0.01

    def alt(self, p):
        return "PASS" if p["sr"] ** 2 * p["n"] > p["z"] ** 2 else "FAIL"


class ResearchHolm(Variant):
    """HELD OUT (test only): Holm step-down procedure."""
    name = "research.holm"
    holdout = True
    templates = (
        "{m} strategy hypotheses produced p-values {ps}. Apply the Holm–Bonferroni step-down procedure at family-wise α = {alpha}: sort ascending, compare the i-th smallest with α/(m − i + 1), and stop at the first failure. How many hypotheses are rejected?",
        "Holm correction at α = {alpha} for the p-values {ps} (m = {m}). Number of rejections?",
    )

    def sample(self, rng, split):
        m = rng.randint(4, 12)
        alpha = rng.choice([Fraction("0.05"), Fraction("0.1"), Fraction("0.01")])
        ps = []
        for _ in range(m):
            v = float(alpha) / m * rng.choice((0.2, 0.5, 0.9, 1.5, 3, 8, 30)) * rng.uniform(0.85, 1.15)
            ps.append(Fraction(f"{min(v, 0.99):.3g}"))
        return {"m": m, "alpha": alpha, "ps": ps}

    def fields(self, p):
        return {"m": p["m"], "alpha": fmt(p["alpha"]), "ps": ", ".join(_pfmt(x) for x in p["ps"])}

    def solve(self, p):
        s, m, k, steps = sorted(p["ps"]), p["m"], 0, []
        for i, x in enumerate(s, 1):
            thr = p["alpha"] / (m - i + 1)
            if x <= thr:
                k += 1
                steps.append(f"i={i}: {_pfmt(x)} ≤ {fmt(p['alpha'])}/{m - i + 1} = {show(thr, maxp=8)} → reject.")
            else:
                steps.append(f"i={i}: {_pfmt(x)} > {show(thr, maxp=8)} → stop.")
                break
        steps.append(f"Rejections = {k}.")
        return Solution(str(k), "int", steps, difficulty=4, signature=(k,))

    def accept(self, p, sol):
        return len(set(p["ps"])) == len(p["ps"])

    def alt(self, p):
        s, m = sorted(p["ps"]), p["m"]
        adj, run = [], Fraction(0)
        for i, x in enumerate(s, 1):
            run = max(run, min(Fraction(1), (m - i + 1) * x))
            adj.append(run)
        return sum(1 for a in adj if a <= p["alpha"])


class Research(Family):
    name = "research"
    description = "Backtest-table gates, cost flips at 20 bps/side, multiple testing, abstention on thin samples."
    variants = (ResearchThresholds(), ResearchCostFlip(), ResearchMultipleTesting(), ResearchInsufficient(), ResearchSharpeT(),
                ResearchHolm())
