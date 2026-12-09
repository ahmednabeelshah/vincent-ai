"""Perpetual funding payments.

Convention stated in every prompt: one settlement transfers ``notional x rate`` with notional = |qty| x mark price
at that settlement; a positive rate means longs pay shorts, a negative rate means shorts pay longs. The holder's
signed cash flow is ``-side x qty x mark x rate`` (side +1 long, -1 short); positive = received.

The independent solver is a payer/receiver ledger in ``decimal.Decimal`` (who pays is decided by the rate's sign
first, then the amount is booked against the holder) -- it shares no formula with the closed form.
V5 failures (funding sign + factor ten) are targeted by ``funding.notional_bps``: the exact pilot phrasing, short
holders receiving positive funding, multi-settlement totals and bps-vs-percent wording.
"""
from __future__ import annotations

from decimal import Decimal, localcontext
from fractions import Fraction

from .common import base, pick_symbol, price, qty_for, side_name
from .core import Family, Solution, Variant, banded, exact_str, fmt, show

CENT = {"abs": "0.005"}


def _cash(side: int, notional: Fraction, rate_frac: Fraction) -> Fraction:
    return -side * notional * rate_frac


def _ledger(position: str, legs) -> Fraction:
    """legs: (qty, mark, rate_percent) as strings. Decimal ledger, decided by payer first."""
    with localcontext() as ctx:
        ctx.prec = 60
        total = Decimal(0)
        for q, m, r in legs:
            r = Decimal(str(r))
            if r == 0:
                continue
            payer = "long" if r > 0 else "short"
            amount = Decimal(str(q)) * Decimal(str(m)) * abs(r) / Decimal(100)
            total += -amount if position == payer else amount
        return Fraction(total)


def _rate(rng, positive_share: float = 0.75) -> Fraction:
    k = rng.randint(1, 750)
    s = 1 if rng.random() < positive_share else -1
    return s * Fraction(k, 10000)


def _direction_text(rate: Fraction, side: int) -> str:
    if rate > 0:
        return f"The rate is positive, so longs pay shorts; this {side_name(side)} position {'pays' if side == 1 else 'receives'}."
    return f"The rate is negative, so shorts pay longs; this {side_name(side)} position {'receives' if side == 1 else 'pays'}."


class FundingSingle(Variant):
    name = "funding.single"
    templates = (
        "A trader holds a {side} perpetual position of {qty} {base} on {sym}. At the funding settlement the mark price is {mark} USDT and the funding rate is {rate}% (positive: longs pay shorts; negative: shorts pay longs). What is the trader's signed funding cash flow (positive = received), in USDT rounded to the cent?",
        "{sym} perpetual, {side} {qty} {base}. Funding settles at mark {mark} USDT with rate {rate}%. Notional is quantity times mark; positive rates are paid by longs to shorts. Compute the position's signed funding cash flow in USDT to the cent (received > 0, paid < 0).",
        "Position: {side} {qty} {base} ({sym} USDT-margined perpetual). Settlement mark price: {mark}. Funding rate for the interval: {rate}%. Under the usual convention (positive rate means longs pay shorts), how much funding does the position receive (positive) or pay (negative)? Answer in USDT, rounded to 2 decimals.",
        "At a funding timestamp, {sym} has mark price {mark} USDT and funding rate {rate}% (longs pay shorts when positive). A {side} holder of {qty} {base} books what signed funding amount in USDT (to the cent; positive if received)?",
        "Funding check for a {side} {sym} perpetual of size {qty} {base}: mark at settlement = {mark} USDT, rate = {rate}%, where a positive rate transfers from longs to shorts. Report the signed USDT cash flow for this position, rounded to cents (credit positive, debit negative).",
    )

    def band_params(self):
        return {"mark": (0.05, 120000.0)}

    def sample(self, rng, split):
        sym = pick_symbol(rng, split)
        mark = price(rng, split)
        return {"sym": sym, "side": rng.choice((1, -1)), "mark": mark, "qty": qty_for(rng, mark), "rate": _rate(rng)}

    def fields(self, p):
        return {"sym": p["sym"], "base": base(p["sym"]), "side": side_name(p["side"]), "qty": fmt(p["qty"]),
                "mark": fmt(p["mark"]), "rate": fmt(p["rate"])}

    def solve(self, p):
        notional = p["qty"] * p["mark"]
        r = p["rate"] / 100
        cash = _cash(p["side"], notional, r)
        steps = [f"Notional = qty × mark = {fmt(p['qty'])} × {fmt(p['mark'])} = {show(notional)} USDT.",
                 f"Rate {fmt(p['rate'])}% = {show(r, maxp=10)}; payment size = {show(notional)} × {show(abs(r), maxp=10)} = {show(abs(cash))} USDT.",
                 _direction_text(p["rate"], p["side"]),
                 f"Signed cash flow = {show(cash)} USDT, which is {fmt(cash, 2)} to the cent."]
        adverse = (p["rate"] > 0) == (p["side"] == -1)
        return Solution(fmt(cash, 2), "decimal", steps, exact=exact_str(cash), tolerance=CENT, unit="USDT",
                        difficulty=2 + (p["rate"] < 0) + adverse,
                        signature=(p["side"], int(p["rate"] > 0)))

    def accept(self, p, sol):
        return abs(Fraction(sol.exact)) >= Fraction(5, 100)

    def alt(self, p):
        return _ledger("long" if p["side"] == 1 else "short", [(fmt(p["qty"]), fmt(p["mark"]), fmt(p["rate"]))])


class FundingMulti(Variant):
    name = "funding.multi"
    templates = (
        "A {side} {sym} perpetual position of {qty} {base} is held through {n} funding settlements:\n{table}\nNotional at each settlement is quantity × that settlement's mark; positive rates mean longs pay shorts. What is the total signed funding cash flow for the position (positive = received), in USDT to the cent?",
        "Funding history for a {side} position of {qty} {base} on {sym}:\n{table}\nSum the funding cash flows (longs pay shorts when the rate is positive, shorts pay longs when negative). Give the net signed USDT amount, rounded to the cent.",
        "You are reconciling funding for {qty} {base} held {side} on {sym}. Settlements:\n{table}\nUsing notional = qty × mark at each settlement, what net funding did the account receive (+) or pay (-) over these {n} settlements? USDT, 2 decimals.",
        "{n} consecutive funding settlements for {sym} are listed below; the trader is {side} {qty} {base} throughout.\n{table}\nWith the standard sign convention (positive rate: long pays short), report the cumulative signed funding cash flow in USDT rounded to cents.",
        "Ledger task: position {side} {qty} {base} {sym} perpetual.\n{table}\nEach settlement pays |qty × mark × rate| from the paying side (longs when the rate is positive) to the other side. What is the total signed amount for this position, in USDT to the cent?",
    )

    def band_params(self):
        return {"mark0": (0.05, 120000.0)}

    def sample(self, rng, split):
        sym = pick_symbol(rng, split)
        m0 = price(rng, split)
        n = rng.randint(2, 6)
        from .common import tick
        t = tick(m0)
        marks = [Fraction(round(float(m0) * (1 + rng.uniform(-0.03, 0.03)) / float(t))) * t for _ in range(n)]
        rates = [_rate(rng, 0.65) for _ in range(n)]
        return {"sym": sym, "side": rng.choice((1, -1)), "mark0": m0, "qty": qty_for(rng, m0), "marks": marks, "rates": rates}

    def fields(self, p):
        rows = "\n".join(f"- settlement {i}: mark {fmt(m)} USDT, funding rate {fmt(r)}%"
                         for i, (m, r) in enumerate(zip(p["marks"], p["rates"]), 1))
        return {"sym": p["sym"], "base": base(p["sym"]), "side": side_name(p["side"]), "qty": fmt(p["qty"]),
                "n": len(p["marks"]), "table": rows}

    def solve(self, p):
        steps, total = [], Fraction(0)
        for i, (m, r) in enumerate(zip(p["marks"], p["rates"]), 1):
            c = _cash(p["side"], p["qty"] * m, r / 100)
            total += c
            who = "pays" if c < 0 else "receives"
            steps.append(f"Settlement {i}: {fmt(p['qty'])} × {fmt(m)} × {fmt(r)}% = {show(abs(c))} USDT; the {side_name(p['side'])} {who} → {show(c)}.")
        steps.append(f"Total = {show(total)} USDT ≈ {fmt(total, 2)} to the cent.")
        n = len(p["marks"])
        mixed = len({r > 0 for r in p["rates"]}) > 1
        return Solution(fmt(total, 2), "decimal", steps, exact=exact_str(total), tolerance=CENT, unit="USDT",
                        difficulty=2 + (n > 3) + mixed + (n > 5), signature=(p["side"], n, int(mixed)))

    def accept(self, p, sol):
        return abs(Fraction(sol.exact)) >= Fraction(5, 100)

    def alt(self, p):
        return _ledger("long" if p["side"] == 1 else "short",
                       [(fmt(p["qty"]), fmt(m), fmt(r)) for m, r in zip(p["marks"], p["rates"])])


NUM_WORD = {1: "One", 2: "Two", 3: "Three"}


class FundingNotionalBps(Variant):
    """The V5 pilot failure shape: fixed notional, rate in bps, sign stated in words."""
    name = "funding.notional_bps"
    weight = 1.5
    templates = (
        "A {side} perpetual position has fixed notional {notional} USDT. {count} {signword} funding settlement{s} {isare} {bps} bps{each}; {payer}. Signed cash flow in USDT?",
        "Fixed-notional funding: a {side} perp position of {notional} USDT notional goes through {count_l} funding settlement{s} at {rate_signed} bps{each} ({payer}). What is the position's signed cash flow in USDT (positive = received)?",
        "Notional {notional} USDT, {side} perpetual. Funding: {count_l} settlement{s}, rate {rate_signed} bps{each}, and {payer}. 1 bp = 0.01% of notional. Signed USDT cash flow for the position?",
        "A {side} position with a constant {notional} USDT notional pays or receives funding {count_l} time{s} at {rate_signed} basis points{each} ({payer}). Report the signed cash flow in USDT (negative if paid).",
        "Compute the signed funding cash flow (USDT; + received, - paid) for a {side} perpetual with fixed notional {notional} USDT over {count_l} settlement{s} at a {signword} rate of {bps} bps{each}; {payer}.",
    )

    def band_params(self):
        return {"notional": (5000.0, 5000000.0)}

    def sample(self, rng, split):
        notional = banded(rng, split, 5000.0, 5000000.0, 0, step=Fraction(100))
        b = Fraction(rng.randint(1, 80), 2) if rng.random() < 0.3 else Fraction(rng.randint(1, 40))
        return {"side": rng.choice((1, -1)), "notional": notional, "bps": b,
                "sign": 1 if rng.random() < 0.7 else -1, "n": rng.choice((1, 1, 1, 2, 3))}

    def fields(self, p):
        n = p["n"]
        return {"side": side_name(p["side"]), "notional": fmt(p["notional"]), "count": NUM_WORD[n],
                "count_l": NUM_WORD[n].lower(), "s": "s" if n > 1 else "", "isare": "are" if n > 1 else "is",
                "each": " each" if n > 1 else "", "bps": fmt(p["bps"]),
                "signword": "positive" if p["sign"] > 0 else "negative",
                "rate_signed": ("+" if p["sign"] > 0 else "-") + fmt(p["bps"]),
                "payer": "longs pay shorts" if p["sign"] > 0 else "shorts pay longs"}

    def solve(self, p):
        rate = p["sign"] * p["bps"] / 10000
        per = _cash(p["side"], p["notional"], rate)
        total = per * p["n"]
        steps = [f"Rate = {'+' if p['sign'] > 0 else '-'}{fmt(p['bps'])} bps = {'+' if p['sign'] > 0 else '-'}{fmt(p['bps'] / 100)}% = {show(rate, maxp=10)} of notional.",
                 f"Per settlement: {fmt(p['notional'])} × {fmt(p['bps'])} / 10000 = {show(abs(per))} USDT.",
                 _direction_text(rate, p["side"]) + (" Sign: +" if per > 0 else " Sign: -") + ".",
                 f"Over {p['n']} settlement{'s' if p['n'] > 1 else ''}: {show(per)} × {p['n']} = {fmt(total)} USDT."]
        adverse = (p["sign"] > 0) == (p["side"] == -1)
        return Solution(fmt(total), "decimal", steps, unit="USDT", difficulty=1 + adverse + (p["n"] > 1) + (p["sign"] < 0),
                        signature=(p["side"], p["sign"], p["n"]))

    def alt(self, p):
        r = p["sign"] * p["bps"] / 100      # percent
        q, m = "1", fmt(p["notional"])
        return _ledger("long" if p["side"] == 1 else "short", [(q, m, fmt(r))] * p["n"])


class FundingAnnualize(Variant):
    name = "funding.annualize"
    templates = (
        "{sym} funding settles every {h} hour{hs}. {ask} Use simple (non-compounded) annualization over 365 days.",
        "A perpetual's funding interval is {h}h. {ask} Assume 365 days per year and no compounding.",
        "Funding on {sym} is charged every {h} hour{hs}, 365 days a year. {ask} Simple annualization (rate × settlements per year).",
        "Interval: {h} hour{hs} per funding settlement on {sym}. {ask} Annualize linearly with 365 days.",
        "For annualization purposes count 365 days and settlements every {h} hour{hs} ({sym} perpetual). {ask} Do not compound.",
    )

    def band_params(self):
        return {"rate": (0.0005, 0.15), "apr": (0.5, 250.0)}

    def sample(self, rng, split):
        h = rng.choice((1, 2, 4, 8, 8))
        mode = "apr" if rng.random() < 0.65 else "inverse"
        p = {"sym": pick_symbol(rng, split), "h": h, "mode": mode}
        if mode == "apr":
            p["rate"] = banded(rng, split, 0.0005, 0.15, 5) * (1 if rng.random() < 0.8 else -1)
        else:
            p["apr"] = banded(rng, split, 0.5, 250.0, 2)
        return p

    def fields(self, p):
        if p["mode"] == "apr":
            ask = f"The current per-interval funding rate is {fmt(p['rate'])}%. What is the annualized funding rate in percent?"
        else:
            ask = f"A desk quotes an annualized funding rate of {fmt(p['apr'])}%. What per-interval rate in basis points does that correspond to (4 decimals)?"
        return {"sym": p["sym"], "h": p["h"], "hs": "s" if p["h"] > 1 else "", "ask": ask}

    def solve(self, p):
        per_year = Fraction(24, p["h"]) * 365
        if p["mode"] == "apr":
            apr = p["rate"] * per_year
            steps = [f"Settlements per day = 24 / {p['h']} = {show(Fraction(24, p['h']))}; per year = {show(per_year)}.",
                     f"Annualized = {fmt(p['rate'])}% × {show(per_year)} = {fmt(apr)}%."]
            conf = {"unit_error": [fmt(p["rate"] * 365)] + ([fmt(p["rate"] * 3 * 365)] if p["h"] != 8 else [])}
            return Solution(fmt(apr), "decimal", steps, unit="%", confusions=conf, difficulty=1 + (p["h"] != 8) + (p["rate"] < 0),
                            signature=(p["mode"], p["h"]))
        bps = p["apr"] * 100 / per_year
        steps = [f"Settlements per year = 365 × 24 / {p['h']} = {show(per_year)}.",
                 f"Per interval = {fmt(p['apr'])}% / {show(per_year)} = {show(p['apr'] / per_year, maxp=10)}%.",
                 f"In bps (× 100): {show(bps, maxp=10)} ≈ {fmt(bps, 4)} bps."]
        conf = {"unit_error": [fmt(p["apr"] * 100 / 365, 4)]}
        return Solution(fmt(bps, 4), "decimal", steps, exact=exact_str(bps), tolerance={"abs": "0.00005"}, unit="bps",
                        confusions=conf, difficulty=3 + (p["h"] != 8), signature=(p["mode"], p["h"]))

    def accept(self, p, sol):
        if p["mode"] == "inverse":
            from .core import near_tie
            return not near_tie(Fraction(sol.exact), 4, Fraction(1, 1000))
        return True

    def alt(self, p):
        per_day = 24 // p["h"]
        if p["mode"] == "apr":
            total = Fraction(0)
            for _day in range(365):
                for _k in range(per_day):
                    total += p["rate"]
            return total
        return Fraction(p["apr"]) / 365 / per_day * 100


class FundingHorizon(Variant):
    name = "funding.horizon"
    templates = (
        "A {side} perpetual position keeps a constant notional of {notional} USDT for {days} day{ds}. Funding settles every {h} hours at a constant {rate}% (positive: longs pay shorts). What is the total signed funding cash flow over the period, in USDT to the cent?",
        "Assume the funding rate stays at {rate}% per {h}-hour interval for {days} day{ds}. A {side} position of {notional} USDT notional (held constant) pays or receives funding at each settlement. Total signed cash flow in USDT, rounded to the cent?",
        "Projection: {side} {notional} USDT notional, funding {rate}% every {h}h, horizon {days} day{ds}, sign convention longs pay shorts on positive rates. Report the projected net funding (USDT, 2 decimals, + received).",
        "Over {days} day{ds} with settlements every {h} hours, the rate is fixed at {rate}%. For a {side} perp with notional {notional} USDT, what total funding is received (positive) or paid (negative)? Round to cents.",
        "Holding period {days} day{ds}; funding interval {h} hours; rate per interval {rate}% (positive rate: long → short transfer). Signed funding P&L of a {side} {notional} USDT notional position in USDT to the cent?",
    )

    def band_params(self):
        return {"notional": (1000.0, 2000000.0)}

    def sample(self, rng, split):
        return {"side": rng.choice((1, -1)), "notional": banded(rng, split, 1000.0, 2000000.0, 2),
                "rate": _rate(rng, 0.7), "h": rng.choice((1, 4, 8, 8)), "days": rng.randint(1, 30)}

    def fields(self, p):
        return {"side": side_name(p["side"]), "notional": fmt(p["notional"]), "rate": fmt(p["rate"]), "h": p["h"],
                "days": p["days"], "ds": "s" if p["days"] > 1 else ""}

    def solve(self, p):
        n = p["days"] * 24 // p["h"]
        per = _cash(p["side"], p["notional"], p["rate"] / 100)
        total = per * n
        steps = [f"Settlements = {p['days']} × 24 / {p['h']} = {n}.",
                 f"Per settlement: {fmt(p['notional'])} × {fmt(abs(p['rate']))}% = {show(abs(per))} USDT.",
                 _direction_text(p["rate"], p["side"]),
                 f"Total = {show(per)} × {n} = {show(total)} ≈ {fmt(total, 2)} USDT."]
        return Solution(fmt(total, 2), "decimal", steps, exact=exact_str(total), tolerance=CENT, unit="USDT",
                        confusions={"unit_error": [fmt(per * p["days"], 2)]} if p["h"] != 24 else {},
                        difficulty=2 + (p["h"] != 8) + (p["rate"] < 0), signature=(p["side"], p["h"], int(p["rate"] > 0)))

    def accept(self, p, sol):
        return abs(Fraction(sol.exact)) >= Fraction(5, 100)

    def alt(self, p):
        n = p["days"] * 24 // p["h"]
        return _ledger("long" if p["side"] == 1 else "short", [("1", fmt(p["notional"]), fmt(p["rate"]))] * n)


class FundingCarryNet(Variant):
    """HELD OUT (test only): delta-neutral basis carry, net of opening fees."""
    name = "funding.carry_net"
    holdout = True
    templates = (
        "Delta-neutral carry: buy {qty} {base} spot at {spot} USDT (spot taker fee {fs} bps on notional) and short {qty} {base} of the {sym} perpetual at {mark} USDT (perp fee {fp} bps on notional). The perp mark stays at {mark} for {n} funding settlements at {rate}% each (positive: longs pay shorts). Ignoring closing costs and price changes, what is the net USDT result of funding minus opening fees, to the cent?",
        "A basis trader holds long {qty} {base} spot (bought at {spot}, fee {fs} bps) against short {qty} {base} perpetual (entered at {mark}, fee {fp} bps). Funding is {rate}% per settlement for {n} settlements with the mark constant at {mark}. Net USDT after the two opening fees (no exit costs), rounded to cents?",
    )

    def band_params(self):
        return {"spot": (0.05, 120000.0)}

    def sample(self, rng, split):
        sym = pick_symbol(rng, split)
        spot = price(rng, split)
        from .common import tick
        t = tick(spot)
        mark = Fraction(round(float(spot) * (1 + rng.uniform(-0.003, 0.003)) / float(t))) * t
        return {"sym": sym, "spot": spot, "mark": mark, "qty": qty_for(rng, spot, 2000, 400000),
                "rate": _rate(rng, 0.8), "n": rng.randint(3, 21), "fs": rng.choice((Fraction(10), Fraction("7.5"), Fraction(5))),
                "fp": rng.choice((Fraction(2), Fraction(4), Fraction(5), Fraction("4.5")))}

    def fields(self, p):
        return {"sym": p["sym"], "base": base(p["sym"]), "qty": fmt(p["qty"]), "spot": fmt(p["spot"]), "mark": fmt(p["mark"]),
                "rate": fmt(p["rate"]), "n": p["n"], "fs": fmt(p["fs"]), "fp": fmt(p["fp"])}

    def solve(self, p):
        perp_notional = p["qty"] * p["mark"]
        funding = _cash(-1, perp_notional, p["rate"] / 100) * p["n"]
        fee_s = p["qty"] * p["spot"] * p["fs"] / 10000
        fee_p = perp_notional * p["fp"] / 10000
        net = funding - fee_s - fee_p
        steps = [f"Perp notional = {fmt(p['qty'])} × {fmt(p['mark'])} = {show(perp_notional)} USDT.",
                 f"Funding to the short: {n_times(p)} → {show(funding)} USDT.",
                 f"Spot fee = {fmt(p['qty'])} × {fmt(p['spot'])} × {fmt(p['fs'])}/10000 = {show(fee_s)}; perp fee = {show(perp_notional)} × {fmt(p['fp'])}/10000 = {show(fee_p)}.",
                 f"Net = {show(funding)} - {show(fee_s)} - {show(fee_p)} = {show(net)} ≈ {fmt(net, 2)} USDT."]
        return Solution(fmt(net, 2), "decimal", steps, exact=exact_str(net), tolerance=CENT, unit="USDT", difficulty=4,
                        signature=(int(p["rate"] > 0),))

    def accept(self, p, sol):
        return abs(Fraction(sol.exact)) >= Fraction(5, 100)

    def alt(self, p):
        fund = _ledger("short", [(fmt(p["qty"]), fmt(p["mark"]), fmt(p["rate"]))] * p["n"])
        with localcontext() as ctx:
            ctx.prec = 60
            fees = (Decimal(fmt(p["qty"])) * Decimal(fmt(p["spot"])) * Decimal(fmt(p["fs"])) / Decimal(10000)
                    + Decimal(fmt(p["qty"])) * Decimal(fmt(p["mark"])) * Decimal(fmt(p["fp"])) / Decimal(10000))
        return fund - Fraction(fees)


def n_times(p) -> str:
    return f"{p['n']} × {fmt(p['qty'])} × {fmt(p['mark'])} × {fmt(p['rate'])}% ({'received' if p['rate'] > 0 else 'paid'} by the short)"


class Funding(Family):
    name = "funding"
    description = "Perpetual funding payments: sign conventions, notional = qty × mark, multi-interval, annualization."
    variants = (FundingSingle(), FundingMulti(), FundingNotionalBps(), FundingAnnualize(), FundingHorizon(), FundingCarryNet())
