"""Derivatives and perpetuals: annualized funding vs. basis carry, Black-Scholes price and delta (tight
tolerance), put-call parity check, cash-and-carry net return (held out).

Black-Scholes uses a 70-digit erf series for N(x) and is cross-checked against an independent float implementation
via ``math.erf``; carry quantities are exact rationals re-derived with a different grouping of the factors.
"""
from __future__ import annotations

import math
from fractions import Fraction

from ..base import (QLFamily, QLVariant, band_split, banded, fexp, fln, fmt, fphi, fsqrt, labelsol, numsol,
                    pick_symbol, show, split_int)


def _bs(S, K, T, sig, r):
    sq = sig * fsqrt(T)
    d1 = (fln(S / K) + (r + sig * sig / 2) * T) / sq
    d2 = d1 - sq
    disc = fexp(-r * T)
    call = S * fphi(d1) - K * disc * fphi(d2)
    put = K * disc * fphi(-d2) - S * fphi(-d1)
    return {"d1": d1, "d2": d2, "disc": disc, "call": call, "put": put, "Nd1": fphi(d1), "Nd2": fphi(d2)}


def _bs_float(S, K, T, sig, r):
    S, K, T, sig, r = map(float, (S, K, T, sig, r))
    N = lambda x: 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))
    d1 = (math.log(S / K) + (r + 0.5 * sig * sig) * T) / (sig * math.sqrt(T))
    d2 = d1 - sig * math.sqrt(T)
    call = S * N(d1) - K * math.exp(-r * T) * N(d2)
    put = K * math.exp(-r * T) * N(-d2) - S * N(-d1)
    return {"call": call, "put": put, "Nd1": N(d1), "d1": d1}


def _opt_params(rng, split):
    S = banded(rng, split, 10.0, 80000.0, 2)
    pl = 4 if S < 100 else 2
    K = Fraction(round(float(S) * rng.uniform(0.8, 1.2) * 10 ** (pl - 2))) / 10 ** (pl - 2) if pl > 2 else Fraction(round(float(S) * rng.uniform(0.8, 1.2)))
    return {"S": S, "K": K, "days": split_int(rng, split, {"train": (7, 120), "validation": (121, 150), "test": (151, 365)}),
            "sig": Fraction(rng.randint(20, 120), 100), "r": Fraction(rng.randint(0, 60), 1000), "cp": rng.choice(["call", "put"])}


class BSPrice(QLVariant):
    name = "deriv.bs_price"
    nonneg = True
    cf_keys = ("sig", "K")
    templates = (
        "Price a European {cp} with Black-Scholes: spot {S}, strike {K}, {days} days to expiry (T = days/365), volatility {sigp}% per year, continuously compounded risk-free rate {rp}%, no dividends. Give the price to {pl} decimals.",
        "Black-Scholes value of a {days}-day European {cp} on {sym}: S = {S}, K = {K}, σ = {sigp}%, r = {rp}% (continuous), T = {days}/365. {pl} dp.",
        "Using the Black-Scholes formula (no carry/dividend), compute the fair price of a {cp} option with S={S}, K={K}, annual vol {sigp}%, rate {rp}%, maturity {days} days on a 365-day basis. Round to {pl} decimals.",
        "European {cp}, Black-Scholes inputs: underlying {S}, strike {K}, implied vol {sigp}%, risk-free {rp}% cont., {days} calendar days (÷365). Fair value to {pl} dp?",
    )

    def band_params(self):
        return {"S": (10.0, 80000.0)}

    def sample(self, rng, split):
        return dict(_opt_params(rng, split), sym=pick_symbol(rng, split))

    def valid(self, p):
        return p["S"] > 0 and p["K"] > 0 and p["sig"] > 0 and p["days"] > 0 and band_split(p["S"], 10.0, 80000.0) is not None

    def fields(self, p):
        return {"cp": p["cp"], "S": fmt(p["S"]), "K": fmt(p["K"]), "days": p["days"], "sigp": fmt(p["sig"] * 100),
                "rp": fmt(p["r"] * 100), "pl": 4 if p["S"] < 100 else 2, "sym": p["sym"]}

    def solve(self, p):
        T = Fraction(p["days"], 365)
        b = _bs(p["S"], p["K"], T, p["sig"], p["r"])
        pl = 4 if p["S"] < 100 else 2
        steps = [f"T = {p['days']}/365 = {show(T)}; σ√T = {show(p['sig'] * fsqrt(T))}.",
                 f"d1 = [ln(S/K) + (r + σ²/2)T] / (σ√T) = {show(b['d1'])}; d2 = d1 - σ√T = {show(b['d2'])}.",
                 f"N(d1) = {show(b['Nd1'])}, N(d2) = {show(b['Nd2'])}, e^(-rT) = {show(b['disc'])}."]
        if p["cp"] == "call":
            steps.append(f"Call = S N(d1) - K e^(-rT) N(d2) = {show(b['call'])}.")
        else:
            steps.append(f"Put = K e^(-rT) N(-d2) - S N(-d1) = {show(b['put'])}.")
        return numsol(b[p["cp"]], pl, steps, irrational=True, difficulty=4 + (p["r"] > 0), signature=(p["cp"],))

    def accept(self, p, sol):
        return Fraction(sol.exact) > Fraction(1, 100) * (Fraction(1, 100) if p["S"] < 100 else 1)

    def alt(self, p):
        return _bs_float(p["S"], p["K"], Fraction(p["days"], 365), p["sig"], p["r"])[p["cp"]]

    def neg(self, p, sol):
        T = Fraction(p["days"], 365)
        b = _bs(p["S"], p["K"], T, p["sig"], p["r"])
        other = "put" if p["cp"] == "call" else "call"
        out = {"WRONG_FORMULA": (b[other], f"Evaluated the {other} formula.")}
        if p["r"] > 0:
            v = p["S"] * b["Nd1"] - p["K"] * b["Nd2"] if p["cp"] == "call" else p["K"] * (1 - b["Nd2"]) - p["S"] * (1 - b["Nd1"])
            out["MISSING_TERM"] = (v, "Strike not discounted (e^(-rT) omitted).")
        return out


class BSDelta(BSPrice):
    name = "deriv.bs_delta"
    templates = (
        "Black-Scholes delta of a European {cp}: S = {S}, K = {K}, σ = {sigp}%, r = {rp}% continuous, T = {days}/365 years. 4 decimals.",
        "Compute the option delta (∂V/∂S, Black-Scholes, no dividends) for a {cp} with spot {S}, strike {K}, vol {sigp}%, rate {rp}%, {days} days to expiry (365-day year). Round to 4 dp.",
        "What hedge ratio (BS delta) does a {days}-day {cp} on {sym} have? S {S}, K {K}, implied vol {sigp}%, risk-free {rp}%. 4 decimals.",
        "Delta of a European {cp} under Black-Scholes with S={S}, K={K}, σ={sigp}%, r={rp}%, T={days}/365? 4 dp.",
    )

    def solve(self, p):
        T = Fraction(p["days"], 365)
        b = _bs(p["S"], p["K"], T, p["sig"], p["r"])
        d = b["Nd1"] if p["cp"] == "call" else b["Nd1"] - 1
        steps = [f"T = {show(T)}; d1 = [ln(S/K) + (r + σ²/2)T] / (σ√T) = {show(b['d1'])}.",
                 f"N(d1) = {show(b['Nd1'])}.",
                 "Call delta = N(d1)." if p["cp"] == "call" else f"Put delta = N(d1) - 1 = {show(d)}."]
        return numsol(d, 4, steps, irrational=True, difficulty=3, signature=(p["cp"],))

    def accept(self, p, sol):
        return Fraction(1, 1000) < abs(Fraction(sol.exact)) < Fraction(999, 1000)

    def alt(self, p):
        nd1 = _bs_float(p["S"], p["K"], Fraction(p["days"], 365), p["sig"], p["r"])["Nd1"]
        return nd1 if p["cp"] == "call" else nd1 - 1

    def neg(self, p, sol):
        T = Fraction(p["days"], 365)
        b = _bs(p["S"], p["K"], T, p["sig"], p["r"])
        out = {"WRONG_FORMULA": (b["Nd2"] if p["cp"] == "call" else b["Nd2"] - 1, "Delta computed from d2 instead of d1.")}
        if p["cp"] == "put":
            out["SIGN_ERROR"] = (1 - b["Nd1"], "Put delta = 1 - N(d1).")
        return out


class Parity(QLVariant):
    name = "deriv.parity"
    LABELS = ("CONSISTENT", "CALL_RICH", "PUT_RICH")
    templates = (
        "European options on {sym}, same strike {K} and expiry in {days} days (T = days/365): call quoted {C}, put quoted {P}, spot {S}, continuous rate {rp}%. Put-call parity says C - P = S - K e^(-rT). If |deviation| ≤ {th} the quotes are CONSISTENT; otherwise say which leg is CALL_RICH or PUT_RICH.",
        "Check put-call parity: S = {S}, K = {K}, r = {rp}% (continuous), T = {days}/365, C = {C}, P = {P}. Deviation D = (C - P) - (S - K e^(-rT)). D > {th} → CALL_RICH, D < -{th} → PUT_RICH, else CONSISTENT.",
        "A dealer quotes a {days}-day call at {C} and put at {P} (strike {K}) while spot is {S} and r = {rp}%. Is the pair CONSISTENT with parity within a tolerance of {th}, or is it CALL_RICH / PUT_RICH?",
        "Parity screen (tolerance {th}): C {C}, P {P}, S {S}, K {K}, r {rp}% cont., T {days}/365. Label: CONSISTENT, CALL_RICH or PUT_RICH.",
    )

    def band_params(self):
        return {"S": (10.0, 80000.0)}

    def sample(self, rng, split):
        p = _opt_params(rng, split)
        T = Fraction(p["days"], 365)
        b = _bs(p["S"], p["K"], T, p["sig"], p["r"])
        unit = Fraction(1, 100)
        th = Fraction(round(float(p["S"]) * 0.002 * 100) or 1, 100)
        shift = rng.choice([0, 0, 1, -1]) * float(th) * rng.uniform(1.5, 4)
        C = Fraction(round(float(b["call"]) * 100 + shift * 50), 100)
        P = Fraction(round(float(b["put"]) * 100 - shift * 50), 100)
        return {"S": p["S"], "K": p["K"], "days": p["days"], "r": p["r"], "C": C, "P": P, "th": th,
                "sym": pick_symbol(rng, split)}

    def valid(self, p):
        return p["C"] > 0 and p["P"] > 0

    def fields(self, p):
        return {"S": fmt(p["S"]), "K": fmt(p["K"]), "days": p["days"], "rp": fmt(p["r"] * 100), "C": fmt(p["C"]),
                "P": fmt(p["P"]), "th": fmt(p["th"]), "sym": p["sym"]}

    def dev(self, p):
        T = Fraction(p["days"], 365)
        return (p["C"] - p["P"]) - (p["S"] - p["K"] * fexp(-p["r"] * T))

    def solve(self, p):
        T = Fraction(p["days"], 365)
        pv = p["K"] * fexp(-p["r"] * T)
        d = self.dev(p)
        lab = "CALL_RICH" if d > p["th"] else "PUT_RICH" if d < -p["th"] else "CONSISTENT"
        steps = [f"PV(K) = {fmt(p['K'])} × e^(-{fmt(p['r'])} × {show(T)}) = {show(pv)}.",
                 f"Parity value S - PV(K) = {show(p['S'] - pv)}; market C - P = {fmt(p['C'] - p['P'])}.",
                 f"Deviation D = {show(d)}; tolerance ±{fmt(p['th'])} → {lab}."]
        return labelsol(lab, self.LABELS, steps, opposites={"CALL_RICH": "PUT_RICH", "PUT_RICH": "CALL_RICH"},
                        difficulty=3 + (p["r"] > 0), signature=(lab,))

    def accept(self, p, sol):
        d = abs(self.dev(p))
        return abs(d - p["th"]) > p["th"] / 5

    def alt(self, p):
        T = p["days"] / 365
        d = (float(p["C"]) - float(p["P"])) - (float(p["S"]) - float(p["K"]) * math.exp(-float(p["r"]) * T))
        th = float(p["th"])
        return "CALL_RICH" if d > th else "PUT_RICH" if d < -th else "CONSISTENT"


class Carry(QLVariant):
    name = "deriv.carry"
    alt_kind = "exact-regrouped"
    cf_keys = ("fund", "fut")
    templates = (
        "{sym}: spot {S}, quarterly future {F} expiring in {days} days; the perpetual's funding rate is {fund}% per 8-hour interval (3 per day, longs pay when positive). Annualize both on a 365-day simple basis: basis carry = (F/S - 1) × 365/days and funding carry = rate × 3 × 365. What is basis carry minus funding carry, in percentage points? 2 decimals.",
        "Compare cash-and-carry via the dated future (S = {S}, F = {F}, {days} days to expiry) with collecting perp funding of {fund}% every 8 hours. Simple annualization (365 days, 3 fundings/day). Report annualized basis − annualized funding in % (2 dp).",
        "Annualized carry spread for {sym}: future/spot = {F}/{S} with {days} days left versus a funding rate of {fund}% per 8h. Both simple annual rates in %, 365-day year; give basis minus funding, 2 decimals.",
        "Spot {S}; dated futures price {F} ({days} days); perp funding {fund}%/8h. Simple annualized basis yield minus simple annualized funding yield (365 days), in percent, 2 dp?",
    )

    def band_params(self):
        return {"S": (10.0, 80000.0)}

    def sample(self, rng, split):
        S = banded(rng, split, 10.0, 80000.0, 2)
        days = split_int(rng, split, {"train": (10, 120), "validation": (121, 150), "test": (151, 300)})
        ann = rng.uniform(-0.05, 0.25)
        F = Fraction(round(float(S) * (1 + ann * days / 365) * 100), 100)
        fund = Fraction(round(rng.uniform(-0.02, 0.06) * 10000), 10000)
        return {"S": S, "F": F, "days": days, "fund": fund, "sym": pick_symbol(rng, split)}

    def valid(self, p):
        return p["S"] > 0 and p["F"] > 0

    def fields(self, p):
        return {"S": fmt(p["S"]), "F": fmt(p["F"]), "days": p["days"], "fund": fmt(p["fund"]), "sym": p["sym"]}

    def solve(self, p):
        basis = (p["F"] / p["S"] - 1) * Fraction(365, p["days"]) * 100
        fund = p["fund"] * 3 * 365
        steps = [f"Basis = F/S - 1 = {show(p['F'] / p['S'] - 1)}; annualized × 365/{p['days']} = {show(basis)}%.",
                 f"Funding annualized = {fmt(p['fund'])}% × 3 × 365 = {show(fund)}%.",
                 f"Spread = {show(basis)} - {show(fund)} = {show(basis - fund)} percentage points."]
        return numsol(basis - fund, 2, steps, unit="%", difficulty=3, signature=(int(basis > fund),))

    def alt(self, p):
        per_day_basis = (p["F"] - p["S"]) / (p["S"] * p["days"])
        per_day_fund = p["fund"] / 100 * 3
        return (per_day_basis - per_day_fund) * 365 * 100

    def neg(self, p, sol):
        basis = (p["F"] / p["S"] - 1) * Fraction(365, p["days"]) * 100
        out = {"ANNUALIZATION_ERROR": (basis - p["fund"] * 365, "Funding annualized as rate × 365 (one payment per day assumed).")}
        out["MISSING_TERM"] = ((p["F"] / p["S"] - 1) * 100 - p["fund"] * 3 * 365, "Basis not annualized (raw F/S - 1 used).")
        return out


class CashCarry(QLVariant):
    name = "deriv.cash_carry"
    holdout = True
    alt_kind = "exact-regrouped"
    templates = (
        "Cash-and-carry on {sym}: buy spot at {S} and sell the future at {F}, which converges to spot at expiry in {days} days. Fees are {fee} bps of notional on each of the two entry legs (none at expiry). Net simple annualized return on the spot outlay (365-day year), in %, 2 decimals?",
        "Basis trade: long spot {S}, short dated future {F}, {days} days to convergence, entry fees {fee} bps per leg on each leg's notional. Compute the annualized (simple, ×365/days) net return relative to the spot price. 2 dp, percent.",
        "Lock in the basis: spot {S}, future {F}, {days} days to expiry, {fee} bps fee charged on both the spot and futures entry notionals. Simple annualized net yield in % (2 decimals)?",
    )

    def sample(self, rng, split):
        S = Fraction(round(rng.uniform(20, 70000) * 100), 100)
        days = rng.randint(14, 200)
        F = Fraction(round(float(S) * (1 + rng.uniform(0.0, 0.2) * days / 365) * 100), 100)
        return {"S": S, "F": F, "days": days, "fee": Fraction(rng.randint(1, 10)), "sym": pick_symbol(rng, split)}

    def fields(self, p):
        return {"S": fmt(p["S"]), "F": fmt(p["F"]), "days": p["days"], "fee": fmt(p["fee"]), "sym": p["sym"]}

    def solve(self, p):
        fees = p["fee"] / 10000 * (p["S"] + p["F"])
        net = p["F"] - p["S"] - fees
        ann = net / p["S"] * Fraction(365, p["days"]) * 100
        steps = [f"Gross basis = {fmt(p['F'])} - {fmt(p['S'])} = {fmt(p['F'] - p['S'])}.",
                 f"Fees = {fmt(p['fee'])} bps × ({fmt(p['S'])} + {fmt(p['F'])}) = {show(fees)}.",
                 f"Net = {show(net)}; return on spot = {show(net / p['S'] * 100)}%; annualized × 365/{p['days']} = {show(ann)}%."]
        return numsol(ann, 2, steps, unit="%", difficulty=4)

    def alt(self, p):
        r = p["F"] / p["S"] - 1 - p["fee"] / 10000 * (1 + p["F"] / p["S"])
        return r * 365 / p["days"] * 100

    def neg(self, p, sol):
        ann_gross = (p["F"] / p["S"] - 1) * Fraction(365, p["days"]) * 100
        return {"MISSING_TERM": (ann_gross, "Fees ignored.")}


class Deriv(QLFamily):
    name = "ql_deriv"
    description = "derivatives and perpetuals"
    variants = (BSPrice(), BSDelta(), Parity(), Carry(), CashCarry())
