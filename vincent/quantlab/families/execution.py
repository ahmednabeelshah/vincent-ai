"""Execution cost: square-root market impact, implementation shortfall with opportunity cost and fees,
participation-rate completion time, and child-fill VWAP performance vs. the market VWAP (held out).

Independent solvers: float evaluation (square root impact), per-share decomposition summed differently
(shortfall), equation solved for the other unknown (participation), and an aggregate notional re-derivation.
"""
from __future__ import annotations

import math
from fractions import Fraction

from ..base import QLFamily, QLVariant, band_split, banded, banded_int, fmt, fsqrt, numsol, pick_symbol, show, split_int
from ...quant.tasks.common import price, price_places, qty_for


class SqrtImpact(QLVariant):
    name = "exec.sqrt_impact"
    nonneg = True
    cf_keys = ("Q", "sig")
    templates = (
        "Square-root impact model: cost (bps) = Y × σ_daily × sqrt(Q / ADV), with σ_daily in bps. For {sym}: Y = {Y}, daily volatility {sig}%, order size {Q} {base}, average daily volume {adv} {base}. {ask}",
        "Estimate the market impact of buying {Q} {base} of {sym} with the square-root law I = Y σ sqrt(Q/V): Y = {Y}, σ = {sig}% per day, V = {adv} {base} per day. {ask}",
        "Pre-trade estimate: order {Q} {base}, ADV {adv} {base}, daily vol {sig}%, impact coefficient {Y}; impact = Y·σ·√(Q/ADV). {ask}",
        "Use the square-root impact formula (coefficient {Y}, daily σ {sig}%, participation Q/ADV with Q = {Q} and ADV = {adv}). {ask}",
    )
    ASK = {"bps": "What is the expected impact in bps? 2 decimals.",
           "usdt": "Price is {px} USDT. What is the expected impact cost in USDT (impact bps × order notional)? 2 decimals."}

    def band_params(self):
        return {"adv": (1000.0, 50000000.0)}

    def sample(self, rng, split):
        adv = banded_int(rng, split, 1000.0, 50000000.0)
        part = rng.uniform(0.001, 0.25)
        Q = Fraction(max(1, round(float(adv) * part)))
        return {"adv": adv, "Q": Q, "Y": Fraction(rng.choice([5, 6, 7, 8, 9, 10, 12]), 10), "sig": Fraction(rng.randint(80, 900), 100),
                "ask": rng.choice(["bps", "usdt"]), "px": price(rng, split), "sym": pick_symbol(rng, split)}

    def valid(self, p):
        return 0 < p["Q"] <= p["adv"] and p["sig"] > 0 and band_split(p["adv"], 1000.0, 50000000.0) is not None

    def fields(self, p):
        return {"sym": p["sym"], "base": p["sym"][:-4], "Y": fmt(p["Y"]), "sig": fmt(p["sig"]), "Q": fmt(p["Q"]),
                "adv": fmt(p["adv"]), "ask": self.ASK[p["ask"]].format(px=fmt(p["px"]))}

    def impact(self, p):
        return p["Y"] * p["sig"] * 100 * fsqrt(p["Q"] / p["adv"])

    def solve(self, p):
        bps = self.impact(p)
        steps = [f"σ_daily = {fmt(p['sig'])}% = {fmt(p['sig'] * 100)} bps; Q/ADV = {show(p['Q'] / p['adv'])}.",
                 f"Impact = {fmt(p['Y'])} × {fmt(p['sig'] * 100)} × sqrt({show(p['Q'] / p['adv'])}) = {show(bps)} bps."]
        if p["ask"] == "bps":
            return numsol(bps, 2, steps, irrational=True, unit="bps", difficulty=2, signature=("bps",))
        notional = p["Q"] * p["px"]
        cost = bps / 10000 * notional
        steps.append(f"Notional = {fmt(p['Q'])} × {fmt(p['px'])} = {fmt(notional)}; cost = {show(bps)} / 10000 × notional = {show(cost)} USDT.")
        return numsol(cost, 2, steps, irrational=True, unit="USDT", difficulty=3, signature=("usdt",))

    def alt(self, p):
        bps = float(p["Y"]) * float(p["sig"]) * 100 * math.sqrt(float(p["Q"]) / float(p["adv"]))
        return bps if p["ask"] == "bps" else bps / 1e4 * float(p["Q"]) * float(p["px"])

    def neg(self, p, sol):
        lin = p["Y"] * p["sig"] * 100 * p["Q"] / p["adv"]
        bps = self.impact(p)
        if p["ask"] == "bps":
            return {"WRONG_FORMULA": (lin, "Linear impact Y σ (Q/ADV) used."), "UNIT_SCALE": (bps / 100, "σ kept in % (impact reported in %).")}
        return {"UNIT_SCALE": (bps / 100 * p["Q"] * p["px"], "Impact bps applied as percent (÷ 100 instead of ÷ 10000).")}


class Shortfall(QLVariant):
    name = "exec.shortfall"
    alt_kind = "exact-decomposition"
    templates = (
        "Implementation shortfall. Decision: {side} {Q} {base} of {sym} when the price was {Pd}. Fills: {fills}. The unfilled remainder was cancelled when the price was {Pc}. Fees: {fee} bps of filled notional. Shortfall = execution cost + opportunity cost + fees, relative to the decision price, positive = cost. Express it in bps of the decision notional (Q × decision price). 2 decimals.",
        "A PM decided to {side} {Q} {base} at a reference price of {Pd}. Executed: {fills}; the rest was abandoned at {Pc}. Fees {fee} bps on executed notional. Compute total implementation shortfall in bps of the full decision notional (cost positive), 2 dp.",
        "Perold shortfall for a {side} order of {Q} {base} (decision price {Pd}): fills {fills}; remainder unfilled, final price {Pc}; commission {fee} bps of traded value. Shortfall in basis points of Q × {Pd}, 2 decimals?",
        "Order: {side} {Q} {base}, benchmark (decision) price {Pd}. Child fills {fills}. Unexecuted part marked at {Pc} for the opportunity cost. Fees {fee} bps. Total shortfall, bps of decision notional (2 dp)?",
    )

    def band_params(self):
        return {"Pd": (0.05, 120000.0)}

    def sample(self, rng, split):
        Pd = price(rng, split)
        Q = qty_for(rng, Pd, 5000, 500000)
        side = rng.choice(["buy", "sell"])
        nf = split_int(rng, split, {"train": (1, 3), "validation": (4, 4), "test": (5, 6)})
        fill_frac = rng.uniform(0.5, 1.0)
        tick = Fraction(1, 10 ** price_places(float(Pd)))
        fills, left = [], Q * Fraction(round(fill_frac * 100), 100)
        step = Q / 1000 if Q >= 1000 else Fraction(1, 10 ** 3)
        for i in range(nf):
            qq = left if i == nf - 1 else Fraction(round(float(left) * rng.uniform(0.2, 0.6) / float(step))) * step
            if qq <= 0:
                continue
            px = Pd + Fraction(round(float(Pd) * rng.uniform(-0.003, 0.008) * (1 if side == "buy" else -1) / float(tick))) * tick
            fills.append((qq, px))
            left -= qq
        Pc = Pd + Fraction(round(float(Pd) * rng.uniform(-0.01, 0.02) * (1 if side == "buy" else -1) / float(tick))) * tick
        return {"Pd": Pd, "Q": Q, "side": side, "fills": fills, "Pc": Pc, "fee": Fraction(rng.choice([0, 2, 4, 5, 7, 10])),
                "sym": pick_symbol(rng, split)}

    def valid(self, p):
        filled = sum(q for q, _ in p["fills"])
        return p["fills"] and 0 < filled <= p["Q"] and all(px > 0 for _, px in p["fills"]) and p["Pc"] > 0

    def fields(self, p):
        return {"side": p["side"], "Q": fmt(p["Q"]), "base": p["sym"][:-4], "sym": p["sym"], "Pd": fmt(p["Pd"]),
                "fills": ", ".join(f"{fmt(q)} @ {fmt(px)}" for q, px in p["fills"]), "Pc": fmt(p["Pc"]), "fee": fmt(p["fee"])}

    def parts(self, p, opp=True, sign=None):
        s = (1 if p["side"] == "buy" else -1) if sign is None else sign
        filled = sum(q for q, _ in p["fills"])
        ex = sum(s * q * (px - p["Pd"]) for q, px in p["fills"])
        oc = s * (p["Q"] - filled) * (p["Pc"] - p["Pd"]) if opp else 0
        fees = p["fee"] / 10000 * sum(q * px for q, px in p["fills"])
        return ex, oc, fees, filled

    def solve(self, p):
        ex, oc, fees, filled = self.parts(p)
        tot = ex + oc + fees
        dn = p["Q"] * p["Pd"]
        bps = tot / dn * 10000
        sgn = "+" if p["side"] == "buy" else "-"
        steps = [f"Execution cost = Σ {sgn}q (fill - {fmt(p['Pd'])}) = {show(ex)} USDT.",
                 f"Unfilled {fmt(p['Q'] - filled)}: opportunity cost = {sgn}{fmt(p['Q'] - filled)} × ({fmt(p['Pc'])} - {fmt(p['Pd'])}) = {show(oc)} USDT.",
                 f"Fees = {fmt(p['fee'])} bps × filled notional = {show(fees)} USDT.",
                 f"Total = {show(tot)} USDT; decision notional = {show(dn)}; shortfall = {show(bps)} bps."]
        return numsol(bps, 2, steps, unit="bps", difficulty=3 + (len(p["fills"]) > 2) + (filled < p["Q"]) // 1,
                      signature=(p["side"], len(p["fills"])))

    def alt(self, p):
        # paper portfolio vs. real portfolio: paper gain - real gain at the final price
        s = 1 if p["side"] == "buy" else -1
        paper = s * p["Q"] * (p["Pc"] - p["Pd"])
        real = sum(s * q * (p["Pc"] - px) for q, px in p["fills"]) - p["fee"] / 10000 * sum(q * px for q, px in p["fills"])
        return (paper - real) / (p["Q"] * p["Pd"]) * 10000

    def neg(self, p, sol):
        dn = p["Q"] * p["Pd"]
        ex, oc, fees, filled = self.parts(p)
        out = {"SIGN_ERROR": (-(ex + oc) / dn * 10000 + fees / dn * 10000, "Price differences taken with the opposite side's sign.")}
        if filled < p["Q"] and oc != 0:
            out["MISSING_TERM"] = ((ex + fees) / dn * 10000, "Opportunity cost of the unfilled part ignored.")
        return out


class Participation(QLVariant):
    name = "exec.participation"
    nonneg = True
    alt_kind = "exact-other-unknown"
    cf_keys = ("rho", "V")
    templates = (
        "You must {side} {Q} {base} while trading at a participation rate of {rhop}% of {conv}. Other participants trade {V} {base} per hour, evenly. How many minutes will the order take? 2 decimals.",
        "POV execution: target participation {rhop}% ({conv}), external market volume {V} {base}/hour, parent order {Q} {base}. Completion time in minutes (2 dp)?",
        "An algo works {Q} {base} at {rhop}% participation, where the rate is measured against {conv}. If the rest of the market trades {V} {base} each hour, how long (minutes, 2 decimals) until done?",
        "Participation-of-volume schedule: order {Q}, others' volume {V} per hour, rate {rhop}% of {conv}. Minutes to complete, 2 dp?",
    )
    CONV = {"total": "total traded volume including your own fills", "other": "the volume traded by others"}

    def band_params(self):
        return {"V": (100.0, 10000000.0)}

    def sample(self, rng, split):
        V = banded_int(rng, split, 100.0, 10000000.0)
        return {"V": V, "rho": Fraction(rng.choice([2, 3, 5, 8, 10, 12, 15, 20, 25, 30]), 100),
                "Q": Fraction(max(1, round(float(V) * rng.uniform(0.01, 0.5)))), "conv": rng.choice(["total", "other"]),
                "side": rng.choice(["buy", "sell"]), "sym": pick_symbol(rng, split)}

    def valid(self, p):
        return 0 < p["rho"] < 1 and p["V"] > 0 and p["Q"] > 0 and band_split(p["V"], 100.0, 10000000.0) is not None

    def fields(self, p):
        return {"side": p["side"], "Q": fmt(p["Q"]), "base": p["sym"][:-4], "rhop": fmt(p["rho"] * 100),
                "conv": self.CONV[p["conv"]], "V": fmt(p["V"])}

    def rate(self, p, conv=None):
        conv = conv or p["conv"]
        return p["rho"] * p["V"] / (1 - p["rho"]) if conv == "total" else p["rho"] * p["V"]

    def solve(self, p):
        r = self.rate(p)
        mins = p["Q"] / r * 60
        if p["conv"] == "total":
            steps = [f"Own rate q satisfies q / (q + V) = ρ → q = ρV/(1 - ρ) = {fmt(p['rho'])} × {fmt(p['V'])} / {fmt(1 - p['rho'])} = {show(r)} per hour."]
        else:
            steps = [f"Own rate = ρ × V = {fmt(p['rho'])} × {fmt(p['V'])} = {show(r)} per hour."]
        steps.append(f"Time = {fmt(p['Q'])} / {show(r)} h = {show(p['Q'] / r)} h = {show(mins)} minutes.")
        return numsol(mins, 2, steps, difficulty=2 + (p["conv"] == "total"), signature=(p["conv"],))

    def alt(self, p):
        # total-volume convention: own fills Q are ρ of (Q + V T) → T = Q(1 - ρ)/(ρ V)
        if p["conv"] == "total":
            return p["Q"] * (1 - p["rho"]) / (p["rho"] * p["V"]) * 60
        return p["Q"] / p["V"] / p["rho"] * 60

    def neg(self, p, sol):
        other = "other" if p["conv"] == "total" else "total"
        return {"WRONG_FORMULA": (p["Q"] / self.rate(p, other) * 60, "Participation convention swapped."),
                "UNIT_SCALE": (p["Q"] / self.rate(p), "Reported hours instead of minutes.")}


class VWAPPerf(QLVariant):
    name = "exec.vwap_perf"
    holdout = True
    alt_kind = "exact-aggregate"
    templates = (
        "Your {side} child fills: {fills}. The market's interval VWAP was {mv}. Performance vs. VWAP in bps (positive = you beat the benchmark)? 2 decimals.",
        "Execution report for a {side} order: fills {fills}; benchmark market VWAP {mv}. Compute slippage versus VWAP in bps, positive meaning better than VWAP. 2 dp.",
        "Child orders ({side}): {fills}. Market VWAP over the same window: {mv}. How many bps better (+) or worse (-) than VWAP did you trade? Round to 2 decimals.",
    )

    def sample(self, rng, split):
        mv = price(rng, split)
        tick = Fraction(1, 10 ** price_places(float(mv)))
        fills = [(Fraction(rng.randint(1, 50)), mv + Fraction(round(float(mv) * rng.uniform(-0.004, 0.004) / float(tick))) * tick)
                 for _ in range(rng.randint(2, 5))]
        return {"mv": mv, "fills": fills, "side": rng.choice(["buy", "sell"])}

    def valid(self, p):
        return all(px > 0 for _, px in p["fills"])

    def fields(self, p):
        return {"side": p["side"], "mv": fmt(p["mv"]), "fills": ", ".join(f"{fmt(q)} @ {fmt(px)}" for q, px in p["fills"])}

    def solve(self, p):
        Q = sum(q for q, _ in p["fills"])
        own = sum(q * px for q, px in p["fills"]) / Q
        s = 1 if p["side"] == "buy" else -1
        v = s * (p["mv"] - own) / p["mv"] * 10000
        steps = [f"Own VWAP = Σ q·p / Σ q = {show(own)}.",
                 f"{'Buy: (VWAP_mkt - own)' if s > 0 else 'Sell: (own - VWAP_mkt)'} / VWAP_mkt × 10000 = {show(v)} bps."]
        return numsol(v, 2, steps, unit="bps", difficulty=3)

    def alt(self, p):
        s = 1 if p["side"] == "buy" else -1
        Q = sum(q for q, _ in p["fills"])
        saved = sum(q * (p["mv"] - px) for q, px in p["fills"])
        return s * saved / (Q * p["mv"]) * 10000


class Execution(QLFamily):
    name = "ql_exec"
    description = "execution cost"
    variants = (SqrtImpact(), Shortfall(), Participation(), VWAPPerf())
