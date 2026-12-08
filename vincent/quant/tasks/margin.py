"""Margin and leverage arithmetic for isolated linear USDT perpetuals.

Independent solvers recompute each quantity through a different route (per-position ledgers, brute-force lot
counting, or the fraction of a unit position).
"""
from __future__ import annotations

from fractions import Fraction

from .common import SYMBOLS, base, move, pick_symbol, price, qty_for, side_name
from .core import Family, Solution, Variant, banded, exact_str, fmt, near_tie, show
from .sizing import _count_lots, _step_for

CENT = {"abs": "0.005"}


class MarginInitial(Variant):
    name = "margin.initial"
    templates = (
        "Opening {qty} {base} of the {sym} perpetual at {px} USDT with {lev}x leverage (isolated). The opening taker fee is {fee} bps of notional. How much USDT must be available to open the position (initial margin plus opening fee), to the cent?",
        "Required balance to open: {qty} {base} {sym} at {px}, leverage {lev}x, fee {fee} bps on notional paid at entry. Initial margin = notional / leverage. Answer in USDT, 2 decimals.",
        "What is initial margin + entry fee for an isolated {lev}x {sym} position of {qty} {base} filled at {px} (fee {fee} bps of notional)? USDT to the cent.",
        "{sym}: size {qty} {base}, fill {px}, leverage {lev}x, taker fee {fee} bps. Cash needed at entry (initial margin plus fee) in USDT, rounded to cents?",
        "Compute the USDT needed to open {qty} {base} on {sym} at {px} with {lev}x isolated leverage, including a {fee} bps opening fee on notional (2 dp).",
    )

    def band_params(self):
        return {"px": (0.05, 120000.0)}

    def sample(self, rng, split):
        px = price(rng, split)
        return {"sym": pick_symbol(rng, split), "px": px, "qty": qty_for(rng, px), "lev": rng.choice((1, 2, 3, 5, 10, 20, 25, 50)),
                "fee": rng.choice([Fraction(x) for x in ("0", "2", "4", "5", "6")])}

    def fields(self, p):
        return {"sym": p["sym"], "base": base(p["sym"]), "px": fmt(p["px"]), "qty": fmt(p["qty"]), "lev": p["lev"], "fee": fmt(p["fee"])}

    def solve(self, p):
        n = p["qty"] * p["px"]
        im = n / p["lev"]
        fee = n * p["fee"] / 10000
        tot = im + fee
        steps = [f"Notional = {fmt(p['qty'])} × {fmt(p['px'])} = {show(n)} USDT.",
                 f"Initial margin = {show(n)} / {p['lev']} = {show(im)}; fee = {show(n)} × {fmt(p['fee'])}/10000 = {show(fee)}.",
                 f"Total = {show(tot)} ≈ {fmt(tot, 2)} USDT."]
        return Solution(fmt(tot, 2), "decimal", steps, exact=exact_str(tot), tolerance=CENT, unit="USDT",
                        confusions={"wrong_value": [fmt(n + fee, 2)]} if p["lev"] != 1 else {},
                        difficulty=1 + (p["fee"] > 0), signature=(p["lev"], int(p["fee"] > 0)))

    def alt(self, p):
        unit = p["px"] / p["lev"] + p["px"] * p["fee"] / 10000
        return unit * p["qty"]


class MarginEffectiveLeverage(Variant):
    name = "margin.effective_leverage"
    templates = (
        "An account with {equity} USDT equity holds these perpetual positions:\n{table}\nWhat is its gross effective leverage (sum of absolute notionals at the given marks divided by equity), to 2 decimals?",
        "Positions (marked to the prices shown):\n{table}\nAccount equity: {equity} USDT. Gross leverage = Σ|qty × mark| / equity. Report it to 2 dp.",
        "Equity {equity} USDT. Open book:\n{table}\nCompute total gross notional over equity (longs and shorts both count positively). Two decimals.",
        "Risk report: equity is {equity} USDT and the positions are\n{table}\nWhat is the account's gross effective leverage, rounded to 2 decimal places?",
        "Gross exposure check for an account worth {equity} USDT:\n{table}\nGross leverage (absolute notional sum / equity) to 2 dp?",
    )

    def band_params(self):
        return {"equity": (1000.0, 500000.0)}

    def sample(self, rng, split):
        eq = banded(rng, split, 1000.0, 500000.0, 2)
        k = rng.randint(2, 4)
        syms = rng.sample(list(SYMBOLS[split]), k)
        pos = []
        for s in syms:
            px = price(rng, split)
            pos.append((s, rng.choice((1, -1)), qty_for(rng, px, float(eq) * 0.05, float(eq) * 2), px))
        return {"equity": eq, "pos": pos}

    def fields(self, p):
        rows = "\n".join(f"- {sym}: {side_name(sd)} {fmt(q)} {base(sym)} at mark {fmt(px)}" for sym, sd, q, px in p["pos"])
        return {"equity": fmt(p["equity"]), "table": rows}

    def solve(self, p):
        steps, tot = [], Fraction(0)
        for sym, sd, q, px in p["pos"]:
            n = q * px
            tot += n
            steps.append(f"{sym}: |{fmt(q)} × {fmt(px)}| = {show(n)}.")
        lev = tot / p["equity"]
        steps.append(f"Gross notional = {show(tot)}; leverage = {show(tot)} / {fmt(p['equity'])} = {show(lev, maxp=6)} ≈ {fmt(lev, 2)}x.")
        net = sum(sd * q * px for _, sd, q, px in p["pos"]) / p["equity"]
        return Solution(fmt(lev, 2), "decimal", steps, exact=exact_str(lev), tolerance={"abs": "0.005"}, unit="x",
                        confusions={"wrong_value": [fmt(abs(net), 2)]} if len({sd for _, sd, _, _ in p["pos"]}) > 1 else {},
                        difficulty=2 + (len(p["pos"]) > 2), signature=(len(p["pos"]),))

    def accept(self, p, sol):
        v = Fraction(sol.exact)
        return Fraction(1, 20) <= v <= 60 and not near_tie(v, 2, Fraction(1, 1000))

    def alt(self, p):
        tot = Fraction(0)
        for _, sd, q, px in p["pos"]:
            tot += max(sd * q * px, -sd * q * px)
        return tot / p["equity"]


class MarginRatio(Variant):
    name = "margin.ratio"
    templates = (
        "Isolated {side} {sym}: {qty} {base} entered at {entry} with {lev}x leverage (initial margin = entry notional / {lev}). The mark is now {mark}. Maintenance margin is {mmr}% of mark notional. What is the margin ratio (maintenance margin / margin balance, where balance = initial margin + unrealized PnL) in percent, to 2 decimals?",
        "Margin ratio check for an isolated {lev}x {side} position of {qty} {base} {sym} (entry {entry}, mark {mark}, maintenance rate {mmr}% of mark notional, no fees). Ratio = maintenance / (initial margin + uPnL), as a percentage to 2 dp?",
        "{sym} {side} {qty} {base}, isolated {lev}x, entry {entry}. Current mark {mark}. Maintenance requirement {mmr}% × qty × mark. Report maintenance margin divided by margin balance (in %, 2 decimals).",
        "How close is this position to liquidation? {side} {qty} {base} on {sym}, entry {entry}, mark {mark}, isolated leverage {lev}x, maintenance {mmr}% of mark notional. Give the margin ratio in % (2 dp).",
        "Margin ratio (%) = maintenance margin / (isolated margin + unrealized PnL). Position: {side} {sym} {qty} {base} at {entry}, {lev}x, mark {mark}, maintenance {mmr}%. Two decimals.",
    )

    def band_params(self):
        return {"entry": (1.0, 120000.0)}

    def sample(self, rng, split):
        e = price(rng, split, 1.0, 120000.0)
        lev = rng.choice((2, 3, 5, 10, 20))
        side = rng.choice((1, -1))
        mark = move(rng, e, 0.05, 0.7 * 100 / lev, rng.choice((1, -1)))
        return {"sym": pick_symbol(rng, split), "side": side, "entry": e, "mark": mark, "lev": lev,
                "mmr": rng.choice([Fraction(x) for x in ("0.004", "0.005", "0.01", "0.02")]), "qty": qty_for(rng, e)}

    def fields(self, p):
        return {"sym": p["sym"], "base": base(p["sym"]), "side": side_name(p["side"]), "entry": fmt(p["entry"]),
                "mark": fmt(p["mark"]), "lev": p["lev"], "mmr": fmt(p["mmr"] * 100), "qty": fmt(p["qty"])}

    def solve(self, p):
        q, e, m, s = p["qty"], p["entry"], p["mark"], p["side"]
        im = q * e / p["lev"]
        upnl = s * q * (m - e)
        bal = im + upnl
        maint = p["mmr"] * q * m
        ratio = maint / bal * 100
        steps = [f"Initial margin = {fmt(q)} × {fmt(e)} / {p['lev']} = {show(im)}.",
                 f"uPnL = {'+' if s == 1 else '-'}{fmt(q)} × ({fmt(m)} - {fmt(e)}) = {show(upnl)}; balance = {show(bal)}.",
                 f"Maintenance = {fmt(p['mmr'] * 100)}% × {fmt(q)} × {fmt(m)} = {show(maint)}.",
                 f"Ratio = {show(maint)} / {show(bal)} × 100 = {show(ratio, maxp=6)} ≈ {fmt(ratio, 2)}%."]
        return Solution(fmt(ratio, 2), "decimal", steps, exact=exact_str(ratio), tolerance={"abs": "0.005"}, unit="%",
                        difficulty=3 + (upnl < 0), signature=(s, int(upnl > 0)))

    def accept(self, p, sol):
        v = Fraction(sol.exact)
        return 0 < v < 95 and not near_tie(v, 2, Fraction(1, 1000))

    def alt(self, p):
        # unit position, then scale-free ratio
        bal = p["entry"] / p["lev"] + (p["mark"] - p["entry"] if p["side"] == 1 else p["entry"] - p["mark"])
        return p["mmr"] * p["mark"] * 100 / bal


class MarginMaxQty(Variant):
    name = "margin.max_qty"
    templates = (
        "Available balance {bal} USDT. Opening a {sym} position at {px} with {lev}x leverage requires initial margin (notional/{lev}) plus a taker fee of {fee} bps of notional. What is the maximum quantity that can be opened, rounded down to the lot step {step}?",
        "Max order size: {bal} USDT free, {lev}x isolated, price {px} ({sym}), entry fee {fee} bps on notional, lot step {step}. Quantity in {base} (round down)?",
        "How many {base} can be bought on {sym} at {px} with {bal} USDT available if margin is notional/{lev} and the {fee} bps entry fee must also be covered? Floor to {step}.",
        "{bal} USDT must cover initial margin at {lev}x and a {fee} bps opening fee. Instrument {sym}, price {px}, lot {step}. Largest quantity?",
        "Largest affordable position (in {base}, multiple of {step}, round down) at {px} on {sym}: balance {bal} USDT, leverage {lev}x, fee {fee} bps of notional at entry.",
    )

    def band_params(self):
        return {"bal": (200.0, 300000.0)}

    def sample(self, rng, split):
        px = price(rng, split, 1.0, 120000.0)
        return {"sym": pick_symbol(rng, split), "px": px, "bal": banded(rng, split, 200.0, 300000.0, 2),
                "lev": rng.choice((1, 2, 3, 5, 10, 20)), "fee": rng.choice([Fraction(x) for x in ("2", "4", "5", "6")]),
                "step": _step_for(px)}

    def fields(self, p):
        return {"sym": p["sym"], "base": base(p["sym"]), "px": fmt(p["px"]), "bal": fmt(p["bal"]), "lev": p["lev"],
                "fee": fmt(p["fee"]), "step": fmt(p["step"])}

    def solve(self, p):
        per = p["px"] * (Fraction(1, p["lev"]) + p["fee"] / 10000)
        raw = p["bal"] / per
        q = (raw // p["step"]) * p["step"]
        steps = [f"Cost per unit = {fmt(p['px'])} × (1/{p['lev']} + {fmt(p['fee'])}/10000) = {show(per)} USDT.",
                 f"Raw quantity = {fmt(p['bal'])} / {show(per)} = {show(raw, maxp=6)}; round down to {fmt(p['step'])}: {fmt(q)}."]
        return Solution(fmt(q), "decimal", steps, unit="units", difficulty=2, signature=(p["lev"], fmt(p["step"])))

    def accept(self, p, sol):
        return Fraction(sol.answer) > 0

    def alt(self, p):
        per_lot = (p["px"] / p["lev"] + p["px"] * p["fee"] / 10000) * p["step"]
        return _count_lots(p["bal"], per_lot) * p["step"]


class MarginROE(Variant):
    name = "margin.roe"
    templates = (
        "An isolated {lev}x {side} {sym} position is entered at {entry} and the mark is now {mark}. Ignoring fees, what is the return on initial margin (ROE) in percent, to 2 decimals?",
        "ROE = unrealized PnL / initial margin. {side} {sym} at {entry}, mark {mark}, leverage {lev}x (initial margin = notional/{lev}). ROE in % (2 dp, negative if losing)?",
        "{sym}: {side} from {entry}, current mark {mark}, {lev}x isolated. What percentage of the posted margin has been gained or lost (2 decimals, no fees)?",
        "Unrealized return on margin for a {lev}x {side} entered at {entry} with mark at {mark} ({sym})? Percent, two decimals.",
        "Compute ROE (%) for {side} {sym}: entry {entry}, mark {mark}, leverage {lev}x, fees ignored. 2 dp.",
    )

    def band_params(self):
        return {"entry": (0.05, 120000.0)}

    def sample(self, rng, split):
        e = price(rng, split)
        lev = rng.choice((2, 3, 5, 10, 20, 25))
        return {"sym": pick_symbol(rng, split), "side": rng.choice((1, -1)), "entry": e, "lev": lev,
                "mark": move(rng, e, 0.05, 60 / lev, rng.choice((1, -1)))}

    def fields(self, p):
        return {"sym": p["sym"], "side": side_name(p["side"]), "entry": fmt(p["entry"]), "mark": fmt(p["mark"]), "lev": p["lev"]}

    def solve(self, p):
        r = p["side"] * (p["mark"] / p["entry"] - 1)
        roe = r * p["lev"] * 100
        steps = [f"Price return in the position's favour = {'+' if p['side'] == 1 else '-'}({fmt(p['mark'])}/{fmt(p['entry'])} - 1) = {show(r, maxp=8)}.",
                 f"ROE = {show(r, maxp=8)} × {p['lev']} × 100 = {show(roe, maxp=6)} ≈ {fmt(roe, 2)}%."]
        return Solution(fmt(roe, 2), "decimal", steps, exact=exact_str(roe), tolerance={"abs": "0.005"}, unit="%",
                        confusions={"wrong_value": [fmt(r * 100, 2)]}, difficulty=2 + (p["side"] == -1),
                        signature=(p["side"], int(r > 0)))

    def accept(self, p, sol):
        return not near_tie(Fraction(sol.exact), 2, Fraction(1, 1000)) and abs(Fraction(sol.exact)) >= Fraction(1, 100)

    def alt(self, p):
        q = Fraction(3)
        im = q * p["entry"] / p["lev"]
        pnl = (q * p["mark"] - q * p["entry"]) if p["side"] == 1 else (q * p["entry"] - q * p["mark"])
        return pnl / im * 100


class Margin(Family):
    name = "margin"
    description = "Initial margin with fees, gross leverage, margin ratio, max affordable size and ROE."
    variants = (MarginInitial(), MarginEffectiveLeverage(), MarginRatio(), MarginMaxQty(), MarginROE())
