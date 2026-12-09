"""Trade PnL with fees and slippage (linear USDT-margined contracts).

Conventions stated in each prompt: fees are bps of each fill's notional (qty × fill price) unless the prompt says
"of initial notional"; slippage moves each fill adversely by the stated bps. The independent solver is a cash
ledger (buy = pay qty × price, sell = receive qty × price, fees always paid) in ``decimal.Decimal``.
"""
from __future__ import annotations

from decimal import Decimal, localcontext
from fractions import Fraction

from .common import base, move, pick_symbol, price, price_places, qty_for, side_name
from .core import Family, Solution, Variant, banded, exact_str, fmt, near_tie, show

CENT = {"abs": "0.005"}


def _ledger(side: int, q, fills, fee_bps) -> Fraction:
    """fills: [entry_price, exit_price]; fee_bps: [entry_fee, exit_fee]. Long buys then sells; short sells then buys."""
    with localcontext() as ctx:
        ctx.prec = 60
        cash = Decimal(0)
        qd = Decimal(fmt(q))
        for k, (px, fb) in enumerate(zip(fills, fee_bps)):
            pxd, fbd = Decimal(fmt(px)), Decimal(fmt(fb))
            buying = (side == 1) == (k == 0)
            cash += -qd * pxd if buying else qd * pxd
            cash -= qd * pxd * fbd / Decimal(10000)
        return Fraction(cash)


def _trade(rng, split, lo=0.1, hi=8.0):
    sym = pick_symbol(rng, split)
    entry = price(rng, split)
    side = rng.choice((1, -1))
    win = rng.random() < 0.55
    exit_ = move(rng, entry, lo, hi, side if win else -side)
    return {"sym": sym, "side": side, "entry": entry, "exit": exit_, "qty": qty_for(rng, entry)}


class PnlTakerFees(Variant):
    name = "pnl.taker_fees"
    templates = (
        "A {side} {sym} perpetual trade of {qty} {base} is opened at {entry} and closed at {exit} (USDT). Both fills pay a taker fee of {fee} bps of the fill notional. What is the net PnL in USDT, to the cent?",
        "Trade log: {side} {qty} {base} on {sym}; entry {entry}, exit {exit}; taker fee {fee} bps per side on each fill's notional. Net realized PnL after fees (USDT, 2 decimals)?",
        "Compute the net profit or loss (USDT, rounded to cents; negative for a loss) of going {side} {qty} {base} at {entry} and exiting at {exit}, with {fee} bps charged on the notional of each of the two fills.",
        "{sym}: {side} position, size {qty} {base}, entry price {entry}, exit price {exit}. Fee schedule: {fee} bps taker on entry and on exit notional. Net PnL in USDT to the cent?",
        "Net PnL check (USDT, 2 dp): {qty} {base} {side} from {entry} to {exit} on {sym}, paying {fee} bps of notional at entry and again at exit.",
    )

    def band_params(self):
        return {"entry": (0.05, 120000.0)}

    def sample(self, rng, split):
        p = _trade(rng, split)
        p["fee"] = rng.choice([Fraction(x) for x in ("2", "2.5", "3.5", "4", "4.5", "5", "5.5", "6", "7.5")])
        return p

    def fields(self, p):
        return {"sym": p["sym"], "base": base(p["sym"]), "side": side_name(p["side"]), "qty": fmt(p["qty"]),
                "entry": fmt(p["entry"]), "exit": fmt(p["exit"]), "fee": fmt(p["fee"])}

    def solve(self, p):
        return _fee_solution(p, p["fee"], p["fee"], p["entry"], p["exit"], [])

    def accept(self, p, sol):
        return abs(Fraction(sol.exact)) >= Fraction(5, 100)

    def alt(self, p):
        return _ledger(p["side"], p["qty"], [p["entry"], p["exit"]], [p["fee"], p["fee"]])


def _fee_solution(p, f_in, f_out, e, x, pre_steps):
    q, s = p["qty"], p["side"]
    gross = s * q * (x - e)
    fee_in, fee_out = q * e * f_in / 10000, q * x * f_out / 10000
    net = gross - fee_in - fee_out
    steps = list(pre_steps) + [
        f"Gross = {'+' if s == 1 else '-'}1 × {fmt(q)} × ({fmt(x)} - {fmt(e)}) = {show(gross)} USDT.",
        f"Entry fee = {fmt(q)} × {fmt(e)} × {fmt(f_in)}/10000 = {show(fee_in)}; exit fee = {fmt(q)} × {fmt(x)} × {fmt(f_out)}/10000 = {show(fee_out)}.",
        f"Net = {show(gross)} - ({show(fee_in)}) - ({show(fee_out)}) = {show(net)} ≈ {fmt(net, 2)} USDT."]
    flip = (gross > 0) != (net > 0)
    return Solution(fmt(net, 2), "decimal", steps, exact=exact_str(net), tolerance=CENT, unit="USDT",
                    difficulty=2 + (s == -1) + flip + (f_in < 0), signature=(s, int(gross > 0), int(flip)))


class PnlMakerTaker(Variant):
    name = "pnl.maker_taker"
    templates = (
        "On {sym} a {side} position of {qty} {base} is entered with a maker limit order at {entry} and exited with a taker market order at {exit}. Maker fee: {maker} bps; taker fee: {taker} bps (a negative fee is a rebate), both on fill notional. Net PnL in USDT to the cent?",
        "Fee tiers: maker {maker} bps, taker {taker} bps of notional (negative = rebate received). A trader goes {side} {qty} {base} {sym} (entry fills as maker at {entry}, exit fills as taker at {exit}). What is the net PnL in USDT (2 decimals)?",
        "{side} {qty} {base} on {sym}: passive entry at {entry} (maker {maker} bps), aggressive exit at {exit} (taker {taker} bps). Fees are on each fill's notional; negative fees are rebates. Net realized PnL, USDT, to the cent?",
        "Maker entry {entry}, taker exit {exit}, size {qty} {base}, direction {side} ({sym}). Maker fee {maker} bps, taker fee {taker} bps on notional, rebates negative. Net USDT PnL rounded to cents?",
        "Net PnL after fees: {side} {sym} {qty} {base}, opened as maker at {entry} ({maker} bps), closed as taker at {exit} ({taker} bps). USDT, 2 dp.",
    )

    def band_params(self):
        return {"entry": (0.05, 120000.0)}

    def sample(self, rng, split):
        p = _trade(rng, split)
        p["maker"] = rng.choice([Fraction(x) for x in ("-0.5", "-0.25", "0", "1", "1.5", "2")])
        p["taker"] = rng.choice([Fraction(x) for x in ("3.5", "4", "4.5", "5", "6")])
        return p

    def fields(self, p):
        return {"sym": p["sym"], "base": base(p["sym"]), "side": side_name(p["side"]), "qty": fmt(p["qty"]),
                "entry": fmt(p["entry"]), "exit": fmt(p["exit"]), "maker": fmt(p["maker"]), "taker": fmt(p["taker"])}

    def solve(self, p):
        pre = ["The maker fee is a rebate (negative), so it adds to PnL." if p["maker"] < 0 else
               "Both fees are costs."]
        return _fee_solution(p, p["maker"], p["taker"], p["entry"], p["exit"], pre)

    def accept(self, p, sol):
        return abs(Fraction(sol.exact)) >= Fraction(5, 100)

    def alt(self, p):
        return _ledger(p["side"], p["qty"], [p["entry"], p["exit"]], [p["maker"], p["taker"]])


class PnlSlippage(Variant):
    name = "pnl.slippage"
    templates = (
        "A {side} {sym} trade of {qty} {base} is signalled at entry {entry} and exit {exit}. Each fill suffers {slip} bps of adverse slippage relative to its signal price, and each fill pays {fee} bps taker fee on its filled notional. What is the net PnL in USDT, to the cent?",
        "Backtest cost model: adverse slippage {slip} bps per fill, taker fee {fee} bps of filled notional per fill. Signal: {side} {qty} {base} on {sym}, entry {entry}, exit {exit}. Net PnL after slippage and fees, USDT to 2 decimals?",
        "{side} {qty} {base} ({sym}). Reference prices: in {entry}, out {exit}. Fills are worse than reference by {slip} bps each way, then a {fee} bps fee is charged on each fill's notional. Net USDT PnL to the cent?",
        "Apply {slip} bps adverse slippage to both the entry ({entry}) and exit ({exit}) prices of a {side} {sym} position of {qty} {base}, then charge {fee} bps of fill notional per side. What net PnL (USDT, cents) results?",
        "Net PnL (USDT, 2 dp) for {side} {qty} {base} {sym}: signal entry {entry}, signal exit {exit}, slippage {slip} bps against the trader on each fill, fees {fee} bps per fill notional.",
    )

    def band_params(self):
        return {"entry": (0.05, 120000.0)}

    def sample(self, rng, split):
        p = _trade(rng, split)
        p["slip"] = Fraction(rng.choice((1, 2, 3, 5, 8, 10, 15)))
        p["fee"] = rng.choice([Fraction(x) for x in ("2", "4", "4.5", "5", "6")])
        return p

    def fields(self, p):
        return {"sym": p["sym"], "base": base(p["sym"]), "side": side_name(p["side"]), "qty": fmt(p["qty"]),
                "entry": fmt(p["entry"]), "exit": fmt(p["exit"]), "slip": fmt(p["slip"]), "fee": fmt(p["fee"])}

    def fills(self, p):
        s = p["side"]
        return p["entry"] * (1 + s * p["slip"] / 10000), p["exit"] * (1 - s * p["slip"] / 10000)

    def solve(self, p):
        e, x = self.fills(p)
        s = p["side"]
        pre = [f"Adverse slippage: entry fill = {fmt(p['entry'])} × (1 {'+' if s == 1 else '-'} {fmt(p['slip'])}/10000) = {show(e)}; "
               f"exit fill = {fmt(p['exit'])} × (1 {'-' if s == 1 else '+'} {fmt(p['slip'])}/10000) = {show(x)}."]
        return _fee_solution(p, p["fee"], p["fee"], e, x, pre)

    def accept(self, p, sol):
        return abs(Fraction(sol.exact)) >= Fraction(5, 100)

    def alt(self, p):
        with localcontext() as ctx:
            ctx.prec = 60
            s = Decimal(p["side"])
            sl = Decimal(fmt(p["slip"])) / Decimal(10000)
            e = Decimal(fmt(p["entry"])) * (1 + s * sl)
            x = Decimal(fmt(p["exit"])) * (1 - s * sl)
        return _ledger(p["side"], p["qty"], [Fraction(e), Fraction(x)], [p["fee"], p["fee"]])


# The optional funding clause is a long shared phrase; it is split-disjoint like the templates so
# short prompts do not share 8-grams across splits through it.
_FUND_PHRASES = {
    "train": (", and one funding settlement of {rate} bps of notional applies ({who})",
              "; a single funding payment at a rate of {rate} bps is also settled ({who})",
              ", plus one funding print of {rate} bps on notional ({who})"),
    "validation": (". Also include one {rate} bps funding exchange, where {who}",),
    "test": (" — funding settled once during the hold at {rate} bps; {who}",),
}


class PnlReturnBps(Variant):
    """Pilot-notebook shape (net return in bps of initial notional), extended with an optional funding leg."""
    name = "pnl.return_bps"
    templates = (
        "A {side} futures position sees the underlying {dir} {mv} bps. Entry and exit each cost {cost} bps of initial notional{fund}. Net return in basis points?",
        "Underlying move: {dir_past} {mv} bps over the holding period. Position: {side}. Costs: {cost} bps of initial notional on entry and again on exit{fund}. What is the net return in bps of initial notional?",
        "Net return (bps of initial notional) for a {side} position when price {dir_past} by {mv} bps, with {cost} bps round-trip cost per side charged on initial notional{fund}?",
        "Over one trade the market {dir_past} {mv} bps. A {side} trader pays {cost} bps of initial notional to enter and {cost} bps to exit{fund}. Express the net result in basis points.",
        "Signed net return in bps: {side} exposure, underlying {dir_past} {mv} bps, entry cost {cost} bps and exit cost {cost} bps (both of initial notional){fund}.",
    )

    def band_params(self):
        return {"mv": (5.0, 600.0)}

    def sample(self, rng, split):
        mv = banded(rng, split, 5.0, 600.0, 0)
        fund = None
        if rng.random() < 0.35:
            fund = rng.choice((1, -1)) * rng.randint(1, 12)
        return {"side": rng.choice((1, -1)), "mv": mv, "dir": rng.choice((1, -1)), "cost": rng.randint(1, 25), "fund": fund,
                "_fund_phrase": rng.choice(_FUND_PHRASES[split])}

    def fields(self, p):
        f = ""
        if p["fund"] is not None:
            f = p["_fund_phrase"].format(rate=f"{'+' if p['fund'] > 0 else '-'}{abs(p['fund'])}",
                                         who="longs pay shorts" if p["fund"] > 0 else "shorts pay longs")
        return {"side": side_name(p["side"]), "dir": "rise" if p["dir"] > 0 else "fall", "dir_past": "rose" if p["dir"] > 0 else "fell",
                "mv": fmt(p["mv"]), "cost": p["cost"], "fund": f}

    def solve(self, p):
        s = p["side"]
        price_leg = s * p["dir"] * p["mv"]
        net = price_leg - 2 * p["cost"]
        steps = [f"Price leg: {'long' if s == 1 else 'short'} × {'+' if p['dir'] > 0 else '-'}{fmt(p['mv'])} bps = {fmt(price_leg)} bps.",
                 f"Costs: 2 × {p['cost']} = {2 * p['cost']} bps."]
        if p["fund"] is not None:
            fl = -s * p["fund"]
            net += fl
            steps.append(f"Funding: rate {'+' if p['fund'] > 0 else '-'}{abs(p['fund'])} bps → the {side_name(s)} {'receives' if fl > 0 else 'pays'} {abs(p['fund'])} bps ({fl:+d}).")
        steps.append(f"Net = {fmt(net)} bps.")
        return Solution(fmt(net), "int", steps, unit="bps", difficulty=1 + (s == -1) + (p["fund"] is not None) + (p["dir"] < 0),
                        signature=(s, p["dir"], p["fund"] is not None))

    def alt(self, p):
        # simulate a unit notional: price path end value, then subtract costs as fractions of initial notional
        notional = Fraction(10000)
        end = notional * (1 + p["dir"] * p["mv"] / 10000)
        pnl = p["side"] * (end - notional) - 2 * notional * p["cost"] / 10000
        if p["fund"] is not None:
            payer = 1 if p["fund"] > 0 else -1
            amt = notional * abs(p["fund"]) / 10000
            pnl += -amt if p["side"] == payer else amt
        return pnl / notional * 10000


class PnlRMultiple(Variant):
    name = "pnl.r_multiple"
    templates = (
        "A {side} trade on {sym} enters at {entry} with the initial stop at {stop}; it is closed at {exit}. Ignoring fees, what is the realized R-multiple (PnL divided by initial entry-to-stop risk), to 2 decimals?",
        "Initial risk is the distance from entry {entry} to stop {stop}. The {side} {sym} position exits at {exit}. Realized R (2 dp, negative for a loss)?",
        "{sym} {side}: entry {entry}, original stop {stop}, exit {exit}. Express the outcome in R units (1R = entry-to-stop distance), rounded to 2 decimals.",
        "R-multiple for a {side} entry at {entry} (stop {stop}) that is closed at {exit} on {sym}? Fees ignored; 2 decimal places.",
        "Express the result of this {side} {sym} trade in multiples of initial risk: entry {entry}, protective stop {stop}, exit {exit}. Two decimals.",
    )

    def band_params(self):
        return {"entry": (0.05, 120000.0)}

    def sample(self, rng, split):
        p = _trade(rng, split, 0.1, 6.0)
        p["stop"] = move(rng, p["entry"], 0.3, 4.0, -p["side"])
        return p

    def fields(self, p):
        return {"sym": p["sym"], "side": side_name(p["side"]), "entry": fmt(p["entry"]), "stop": fmt(p["stop"]), "exit": fmt(p["exit"])}

    def solve(self, p):
        risk = abs(p["entry"] - p["stop"])
        r = p["side"] * (p["exit"] - p["entry"]) / risk
        steps = [f"1R = |{fmt(p['entry'])} - {fmt(p['stop'])}| = {show(risk)}.",
                 f"Move in the trade's favour = {'+' if p['side'] == 1 else '-'}({fmt(p['exit'])} - {fmt(p['entry'])}) = {show(p['side'] * (p['exit'] - p['entry']))}.",
                 f"R = {show(p['side'] * (p['exit'] - p['entry']))} / {show(risk)} = {show(r, maxp=6)} ≈ {fmt(r, 2)}."]
        return Solution(fmt(r, 2), "decimal", steps, exact=exact_str(r), tolerance={"abs": "0.005"}, unit="R",
                        difficulty=2 + (p["side"] == -1), signature=(p["side"], int(r > 0)))

    def accept(self, p, sol):
        return Fraction(1, 100) <= abs(Fraction(sol.exact)) <= 40 and not near_tie(Fraction(sol.exact), 2, Fraction(1, 1000))

    def alt(self, p):
        risk_cash = abs(p["entry"] - p["stop"]) * 7
        pnl_cash = _ledger(p["side"], Fraction(7), [p["entry"], p["exit"]], [Fraction(0), Fraction(0)])
        return pnl_cash / risk_cash


class PnlBreakevenExit(Variant):
    """HELD OUT (test only)."""
    name = "pnl.breakeven_exit"
    holdout = True
    templates = (
        "A {side} {sym} position is opened at {entry} paying {f_in} bps of entry notional; closing will cost {f_out} bps of exit notional. At what exit price does the trade exactly break even after both fees? Round to {places} decimal places.",
        "Break-even exit for a {side} entry at {entry} on {sym}, given an entry fee of {f_in} bps and an exit fee of {f_out} bps (each on its own fill notional)? Give the price to {places} decimals.",
    )

    def band_params(self):
        return {"entry": (0.05, 120000.0)}

    def sample(self, rng, split):
        e = price(rng, split)
        return {"sym": pick_symbol(rng, split), "side": rng.choice((1, -1)), "entry": e,
                "f_in": rng.choice([Fraction(x) for x in ("2", "4", "5", "7.5", "10")]),
                "f_out": rng.choice([Fraction(x) for x in ("2", "4", "5", "7.5", "10")]),
                "places": price_places(float(e)) + 1}

    def fields(self, p):
        return {"sym": p["sym"], "side": side_name(p["side"]), "entry": fmt(p["entry"]), "f_in": fmt(p["f_in"]),
                "f_out": fmt(p["f_out"]), "places": p["places"]}

    def solve(self, p):
        a, b = p["f_in"] / 10000, p["f_out"] / 10000
        s = p["side"]
        x = p["entry"] * (1 + s * a) / (1 - s * b)
        steps = [f"Break-even: {'+' if s == 1 else '-'}(X - E) = a·E + b·X with a = {show(a)}, b = {show(b)}.",
                 f"So X = E(1 {'+' if s == 1 else '-'} a)/(1 {'-' if s == 1 else '+'} b) = {fmt(p['entry'])} × {show(1 + s * a)} / {show(1 - s * b)}.",
                 f"X = {show(x, maxp=10)} ≈ {fmt(x, p['places'])}."]
        half = Fraction(1, 2 * 10 ** p["places"])
        return Solution(fmt(x, p["places"]), "decimal", steps, exact=exact_str(x), tolerance={"abs": fmt(half)},
                        unit="USDT", difficulty=4, signature=(s,), alt_tol="1e-12")

    def alt(self, p):
        # bisection on the net PnL of 1 unit
        lo, hi = p["entry"] * Fraction(9, 10), p["entry"] * Fraction(11, 10)
        f = lambda X: _ledger(p["side"], Fraction(1), [p["entry"], X], [p["f_in"], p["f_out"]])  # noqa: E731
        for _ in range(80):
            mid = (lo + hi) / 2
            mid = Fraction(round(mid * 10 ** 20), 10 ** 20)
            if (f(mid) > 0) == (p["side"] == 1):
                hi = mid
            else:
                lo = mid
        return (lo + hi) / 2


class Pnl(Family):
    name = "pnl"
    description = "Trade PnL with taker/maker fees, rebates, adverse slippage, bps returns and R-multiples."
    variants = (PnlTakerFees(), PnlMakerTaker(), PnlSlippage(), PnlReturnBps(), PnlRMultiple(), PnlBreakevenExit())
