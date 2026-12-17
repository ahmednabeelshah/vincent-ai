"""Position sizing, risk and liquidation (isolated linear USDT perpetuals).

* Fixed-fractional: qty = equity × risk% / per-unit risk, ROUNDED DOWN to the lot step (never exceed the budget).
* With fees: per-unit risk = |entry - stop| + fee × (entry + stop) (taker fee on the entry and the stop fill).
* Leverage cap: qty = min(risk qty, equity × max_leverage / entry), then rounded down.
* Liquidation (isolated, no fees, maintenance on MARK notional): long P = E(1 - 1/L)/(1 - m), short
  P = E(1 + 1/L)/(1 + m). Held out for test: maintenance on ENTRY notional, long P = E(1 - 1/L + m),
  short P = E(1 + 1/L - m).
Independent solvers: brute-force lot counting for floors, and bisection on the margin-balance condition for
liquidation prices.
"""
from __future__ import annotations

from fractions import Fraction

from .common import base, move, pick_symbol, price, side_name
from .core import Family, Solution, Variant, banded, exact_str, fmt, near_tie, show

RISK_PCTS = [Fraction(x) for x in ("0.25", "0.5", "0.75", "1", "1.25", "1.5", "2")]


def _step_for(px: Fraction) -> Fraction:
    # lot step so that a few-thousand-USDT position is tens..thousands of lots
    if px >= 5000:
        return Fraction(1, 1000)
    if px >= 100:
        return Fraction(1, 100)
    if px >= 5:
        return Fraction(1, 10)
    return Fraction(1)


def _count_lots(budget: Fraction, per_lot: Fraction) -> int:
    """Brute force: largest n with n × per_lot <= budget (exponential then linear search, no division)."""
    n, step = 0, 1
    while (n + step) * per_lot <= budget:
        n += step
        step *= 2
    while step > 1:
        step //= 2
        if (n + step) * per_lot <= budget:
            n += step
    return n


class _Sizing(Variant):
    def band_params(self):
        return {"equity": (1000.0, 500000.0)}

    def base_sample(self, rng, split):
        e = price(rng, split, 1.0, 120000.0)
        side = rng.choice((1, -1))
        return {"sym": pick_symbol(rng, split), "side": side, "equity": banded(rng, split, 1000.0, 500000.0, 2),
                "risk": rng.choice(RISK_PCTS), "entry": e, "stop": move(rng, e, 0.3, 8.0, -side), "step": _step_for(e)}

    def common_fields(self, p):
        return {"sym": p["sym"], "base": base(p["sym"]), "side": side_name(p["side"]), "equity": fmt(p["equity"]),
                "risk": fmt(p["risk"]), "entry": fmt(p["entry"]), "stop": fmt(p["stop"]), "step": fmt(p["step"])}


class SizingFixedFractional(_Sizing):
    name = "sizing.fixed_fractional"
    templates = (
        "Account equity is {equity} USDT and the trader risks {risk}% of equity per trade. A {side} {sym} entry at {entry} has its stop at {stop}. Ignoring fees, what position size in {base} should be used? Round down to the lot step of {step}.",
        "Fixed-fractional sizing: equity {equity} USDT, risk per trade {risk}%, {side} entry {entry}, stop {stop} ({sym}). Maximum quantity (lot step {step}, round down, no fees)?",
        "How many {base} can a {side} {sym} trade carry if losing at the stop ({stop}, entry {entry}) must cost at most {risk}% of {equity} USDT? Quantity must be a multiple of {step}; round down. Fees ignored.",
        "Risk budget = {risk}% of {equity} USDT. Entry {entry}, stop {stop}, direction {side}, instrument {sym}, lot size {step}. Position size in {base} (floor to the lot size, no fees)?",
        "Size the position: {side} {sym} at {entry} with stop {stop}; equity {equity} USDT; risk {risk}% per trade; quantity step {step} (round down). Ignore fees.",
    )

    def sample(self, rng, split):
        return self.base_sample(rng, split)

    def fields(self, p):
        return self.common_fields(p)

    def solve(self, p):
        budget = p["equity"] * p["risk"] / 100
        per = abs(p["entry"] - p["stop"])
        raw = budget / per
        q = (raw // p["step"]) * p["step"]
        steps = [f"Risk budget = {fmt(p['equity'])} × {fmt(p['risk'])}% = {show(budget)} USDT.",
                 f"Risk per unit = |{fmt(p['entry'])} - {fmt(p['stop'])}| = {show(per)} USDT.",
                 f"Raw size = {show(budget)} / {show(per)} = {show(raw, maxp=6)} {base(p['sym'])}.",
                 f"Round down to a multiple of {fmt(p['step'])}: {fmt(q)}."]
        return Solution(fmt(q), "decimal", steps, unit="units", confusions={"rounding": [fmt(q + p["step"])]},
                        difficulty=2 + (p["side"] == -1), signature=(p["side"], fmt(p["step"])))

    def accept(self, p, sol):
        return Fraction(sol.answer) > 0

    def alt(self, p):
        n = _count_lots(p["equity"] * p["risk"] / 100, abs(p["entry"] - p["stop"]) * p["step"])
        return n * p["step"]


class SizingWithFees(_Sizing):
    name = "sizing.with_fees"
    templates = (
        "Equity {equity} USDT, risk {risk}% per trade. A {side} {sym} trade enters at {entry} with stop {stop}. A taker fee of {fee} bps is paid on the entry notional and on the stop-fill notional, and the fees count toward the risk budget. Maximum size in {base}, rounded down to {step}?",
        "Fee-aware sizing ({sym}, {side}): entry {entry}, stop {stop}, fee {fee} bps of notional on entry and exit. Loss at the stop including both fees must not exceed {risk}% of {equity} USDT. Quantity (step {step}, round down)?",
        "Per-unit loss at the stop = price distance + {fee} bps of entry price + {fee} bps of stop price. With {equity} USDT equity and {risk}% risk, how many {base} for a {side} entry at {entry}, stop {stop}? Floor to multiples of {step}.",
        "What is the largest {sym} position ({side}, entry {entry}, stop {stop}) whose stop-out loss including {fee} bps taker fees on both fills stays within {risk}% of {equity} USDT? Lot step {step}.",
        "Size including fees: equity {equity} USDT, risk {risk}%, {side} at {entry}, stop {stop}, fee {fee} bps per fill notional, lot {step} (round down). Quantity in {base}?",
    )

    def sample(self, rng, split):
        p = self.base_sample(rng, split)
        p["fee"] = rng.choice([Fraction(x) for x in ("2", "4", "5", "6", "7.5")])
        return p

    def fields(self, p):
        return {**self.common_fields(p), "fee": fmt(p["fee"])}

    def solve(self, p):
        budget = p["equity"] * p["risk"] / 100
        dist = abs(p["entry"] - p["stop"])
        fees = p["fee"] / 10000 * (p["entry"] + p["stop"])
        per = dist + fees
        raw = budget / per
        q = (raw // p["step"]) * p["step"]
        steps = [f"Risk budget = {show(budget)} USDT.",
                 f"Per-unit loss = {show(dist)} + {fmt(p['fee'])}/10000 × ({fmt(p['entry'])} + {fmt(p['stop'])}) = {show(dist)} + {show(fees)} = {show(per)}.",
                 f"Raw size = {show(budget)} / {show(per)} = {show(raw, maxp=6)}; round down to {fmt(p['step'])}: {fmt(q)}."]
        no_fee = (budget / dist // p["step"]) * p["step"]
        return Solution(fmt(q), "decimal", steps, unit="units",
                        confusions={"wrong_value": [fmt(no_fee)]} if no_fee != q else {},
                        difficulty=3, signature=(p["side"], fmt(p["step"])))

    def accept(self, p, sol):
        return Fraction(sol.answer) > 0

    def alt(self, p):
        per_lot = (abs(p["entry"] - p["stop"]) + p["fee"] / 10000 * p["entry"] + p["fee"] / 10000 * p["stop"]) * p["step"]
        return _count_lots(p["equity"] * p["risk"] / 100, per_lot) * p["step"]


class SizingLeverageCap(_Sizing):
    name = "sizing.leverage_cap"
    templates = (
        "Equity {equity} USDT; risk {risk}% per trade; maximum leverage {lev}x (notional ≤ equity × {lev}). {side} {sym} entry {entry}, stop {stop}. Ignoring fees, what is the position size in {base} after applying both limits, rounded down to {step}?",
        "Two sizing limits apply: the stop-out loss must be at most {risk}% of {equity} USDT, and notional may not exceed {lev}× equity. For a {side} {sym} trade (entry {entry}, stop {stop}), what quantity is allowed? Lot step {step}, round down, no fees.",
        "Risk-based size vs leverage cap: equity {equity} USDT, {risk}% risk, entry {entry}, stop {stop} ({side}, {sym}), max leverage {lev}x. Take the smaller size and floor it to {step}. Quantity?",
        "Position size for {sym} ({side}) given entry {entry}, stop {stop}, equity {equity} USDT, risk per trade {risk}%, leverage limit {lev}x on notional. Round down to the {step} lot; ignore fees.",
        "Compute min(risk-budget size, leverage-cap size) for {side} {sym}: equity {equity}, risk {risk}%, entry {entry}, stop {stop}, cap {lev}x. Floor to {step} {base}.",
    )

    def sample(self, rng, split):
        p = self.base_sample(rng, split)
        p["lev"] = rng.choice((1, 2, 3, 5, 10))
        return p

    def fields(self, p):
        return {**self.common_fields(p), "lev": p["lev"]}

    def solve(self, p):
        budget = p["equity"] * p["risk"] / 100
        per = abs(p["entry"] - p["stop"])
        q_risk = budget / per
        q_lev = p["equity"] * p["lev"] / p["entry"]
        raw = min(q_risk, q_lev)
        q = (raw // p["step"]) * p["step"]
        binding = "leverage cap" if q_lev < q_risk else "risk budget"
        steps = [f"Risk size = {show(budget)} / {show(per)} = {show(q_risk, maxp=6)}.",
                 f"Leverage cap = {fmt(p['equity'])} × {p['lev']} / {fmt(p['entry'])} = {show(q_lev, maxp=6)}.",
                 f"The {binding} binds: {show(raw, maxp=6)} → round down to {fmt(p['step'])}: {fmt(q)}."]
        return Solution(fmt(q), "decimal", steps, unit="units", difficulty=3 + (binding == "leverage cap"),
                        signature=(binding, fmt(p["step"])))

    def accept(self, p, sol):
        return Fraction(sol.answer) > 0

    def alt(self, p):
        a = _count_lots(p["equity"] * p["risk"] / 100, abs(p["entry"] - p["stop"]) * p["step"])
        b = _count_lots(p["equity"] * p["lev"], p["entry"] * p["step"])
        return min(a, b) * p["step"]


class SizingStopFromRisk(_Sizing):
    name = "sizing.stop_from_risk"
    templates = (
        "A trader with {equity} USDT equity wants to lose at most {risk}% if stopped out. The {side} {sym} position is {qty} {base} entered at {entry}. Ignoring fees, where must the stop be placed? Price to {places} decimals.",
        "Given a fixed size of {qty} {base} ({side} {sym} at {entry}) and a risk limit of {risk}% of {equity} USDT, compute the stop price that uses the whole budget (no fees), rounded to {places} dp.",
        "Stop placement: equity {equity} USDT, max loss {risk}%, position {side} {qty} {base} from {entry} on {sym}. Stop price (fees ignored, {places} decimals)?",
        "Where is the stop for a {side} {qty} {base} {sym} trade entered at {entry} if hitting it should cost exactly {risk}% of {equity} USDT? Ignore fees; {places} decimal places.",
        "Budget-implied stop: {risk}% of {equity} USDT spread over {qty} {base}, {side} from {entry} ({sym}). Report the stop price to {places} dp.",
    )

    def sample(self, rng, split):
        p = self.base_sample(rng, split)
        budget = p["equity"] * p["risk"] / 100
        raw = budget / abs(p["entry"] - p["stop"])
        p["qty"] = max(p["step"], (raw * Fraction(rng.randint(60, 140), 100) // p["step"]) * p["step"])
        from .common import price_places
        p["places"] = price_places(float(p["entry"])) + 1
        return p

    def fields(self, p):
        return {**self.common_fields(p), "qty": fmt(p["qty"]), "places": p["places"]}

    def solve(self, p):
        budget = p["equity"] * p["risk"] / 100
        dist = budget / p["qty"]
        stop = p["entry"] - p["side"] * dist
        steps = [f"Risk budget = {show(budget)} USDT; per-unit distance = {show(budget)} / {fmt(p['qty'])} = {show(dist, maxp=10)}.",
                 f"Stop = {fmt(p['entry'])} {'-' if p['side'] == 1 else '+'} {show(dist, maxp=10)} = {show(stop, maxp=10)} ≈ {fmt(stop, p['places'])}."]
        half = Fraction(1, 2 * 10 ** p["places"])
        return Solution(fmt(stop, p["places"]), "decimal", steps, exact=exact_str(stop), tolerance={"abs": fmt(half)},
                        unit="USDT", difficulty=2 + (p["side"] == -1), signature=(p["side"],))

    def accept(self, p, sol):
        return Fraction(sol.exact) > 0

    def alt(self, p):
        # loss at candidate stop S is qty*|entry-S|; solve linear by two-point interpolation
        f = lambda s: p["qty"] * (p["entry"] - s) * p["side"] - p["equity"] * p["risk"] / 100  # noqa: E731
        a, b = p["entry"], p["entry"] - p["side"]
        fa, fb = f(a), f(b)
        return a - fa * (b - a) / (fb - fa)


def _liq_mark(e, lev, mmr, side):
    return e * (1 - side * Fraction(1, lev)) / (1 - side * mmr)


def _liq_entry(e, lev, mmr, side):
    return e * (1 - side * Fraction(1, lev) + side * mmr)


def _bisect_liq(e, lev, mmr, side, mm_on_mark=True):
    """Find P where margin balance (IM + uPnL) equals maintenance; per unit qty."""
    im = e / lev
    def excess(px):
        maint = mmr * (px if mm_on_mark else e)
        return im + side * (px - e) - maint
    lo, hi = (e * Fraction(1, 100), e) if side == 1 else (e, e * 3)
    for _ in range(120):
        mid = (lo + hi) / 2
        mid = Fraction(round(mid * 10 ** 24), 10 ** 24)
        if (excess(mid) > 0) == (side == 1):
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


LEVS = (2, 3, 4, 5, 8, 10, 12, 20, 25, 50)
MMRS = [Fraction(x) for x in ("0.004", "0.005", "0.0065", "0.01", "0.015", "0.025")]


class _Liq(_Sizing):
    mm_on_mark = True

    def band_params(self):
        return {"entry": (1.0, 120000.0)}

    def sample(self, rng, split):
        e = price(rng, split, 1.0, 120000.0)
        lev = rng.choice(LEVS)
        mmr = rng.choice([m for m in MMRS if m < Fraction(1, lev) / 2])
        from .common import price_places, qty_for
        return {"sym": pick_symbol(rng, split), "side": rng.choice((1, -1)), "entry": e, "lev": lev, "mmr": mmr,
                "qty": qty_for(rng, e), "places": price_places(float(e))}

    def fields(self, p):
        return {"sym": p["sym"], "base": base(p["sym"]), "side": side_name(p["side"]), "entry": fmt(p["entry"]),
                "lev": p["lev"], "mmr": fmt(p["mmr"] * 100), "qty": fmt(p["qty"]), "places": p["places"]}

    def accept(self, p, sol):
        return not near_tie(Fraction(sol.exact), p["places"], Fraction(1, 1000))

    def alt(self, p):
        return _bisect_liq(p["entry"], p["lev"], p["mmr"], p["side"], self.mm_on_mark)


class SizingLiquidation(_Liq):
    name = "sizing.liq_isolated"
    templates = (
        "Isolated-margin {side} {sym} USDT perpetual: entry {entry}, leverage {lev}x (initial margin = entry notional / {lev}), size {qty} {base}. Maintenance margin rate {mmr}% applied to the position's notional at the mark price. Ignoring fees and funding, at what mark price is the position liquidated (margin balance = maintenance margin)? Round to {places} decimals.",
        "Liquidation price for an isolated {side} position: {qty} {base} {sym} at {entry}, {lev}x leverage, maintenance margin {mmr}% of mark notional, no fees. Liquidation occurs when initial margin plus unrealized PnL falls to the maintenance requirement. Price to {places} dp?",
        "A {lev}x isolated {side} on {sym} ({qty} {base}, entry {entry}) has maintenance margin = {mmr}% × qty × mark. With no fees, solve for the liquidation mark price ({places} decimals).",
        "Compute the isolated-margin liquidation price (fees ignored) of a {side} {sym} position: entry price {entry}, leverage {lev}x, maintenance rate {mmr}% of mark-price notional, quantity {qty} {base}. {places} decimal places.",
        "{sym} {side}, isolated, {lev}x, entry {entry}, {qty} {base}. Margin balance = entry notional/{lev} + unrealized PnL; maintenance = {mmr}% of mark notional. Liquidation mark price to {places} dp?",
    )

    def solve(self, p):
        e, L, m, s = p["entry"], p["lev"], p["mmr"], p["side"]
        px = _liq_mark(e, L, m, s)
        if s == 1:
            eq = f"E/L + (P - E) = m·P → P = E(1 - 1/L)/(1 - m)"
        else:
            eq = f"E/L + (E - P) = m·P → P = E(1 + 1/L)/(1 + m)"
        steps = [f"Per unit: initial margin = E/L = {fmt(e)}/{L} = {show(e / L)}; quantity cancels.",
                 f"Liquidation when {eq}.",
                 f"P = {fmt(e)} × {show(1 - s * Fraction(1, L))} / {show(1 - s * m)} = {show(px, maxp=10)} ≈ {fmt(px, p['places'])}."]
        half = Fraction(1, 2 * 10 ** p["places"])
        return Solution(fmt(px, p["places"]), "decimal", steps, exact=exact_str(px), tolerance={"abs": fmt(half)},
                        unit="USDT", confusions={"wrong_value": [fmt(_liq_entry(e, L, m, s), p["places"])]},
                        difficulty=3 + (s == -1), signature=(s, L), alt_tol="1e-15")


class SizingLiqEntryMM(_Liq):
    """HELD OUT (test only): maintenance margin on entry notional."""
    name = "sizing.liq_entry_mm"
    holdout = True
    mm_on_mark = False
    templates = (
        "Isolated {side} {sym} perpetual, entry {entry}, leverage {lev}x, size {qty} {base}. This venue computes maintenance margin as {mmr}% of the ENTRY notional (not the mark notional). Ignoring fees, at what mark price does the margin balance (initial margin + unrealized PnL) reach maintenance? {places} decimals.",
        "Liquidation price with maintenance on entry notional: {side} {qty} {base} {sym} at {entry}, {lev}x isolated, maintenance rate {mmr}% × entry notional, no fees. Price to {places} dp?",
    )

    def solve(self, p):
        e, L, m, s = p["entry"], p["lev"], p["mmr"], p["side"]
        px = _liq_entry(e, L, m, s)
        steps = [f"Per unit: E/L {'+ (P - E)' if s == 1 else '+ (E - P)'} = m·E.",
                 f"P = E(1 {'-' if s == 1 else '+'} 1/L {'+' if s == 1 else '-'} m) = {fmt(e)} × {show(1 - s * Fraction(1, L) + s * m)} = {show(px, maxp=10)} ≈ {fmt(px, p['places'])}."]
        half = Fraction(1, 2 * 10 ** p["places"])
        return Solution(fmt(px, p["places"]), "decimal", steps, exact=exact_str(px), tolerance={"abs": fmt(half)},
                        unit="USDT", confusions={"wrong_value": [fmt(_liq_mark(e, L, m, s), p["places"])]},
                        difficulty=4, signature=(s, L), alt_tol="1e-15")


class Sizing(Family):
    name = "sizing"
    description = "Fixed-fractional sizing, fee-aware sizing, leverage caps, stop placement and isolated liquidation prices."
    variants = (SizingFixedFractional(), SizingWithFees(), SizingLeverageCap(), SizingStopFromRisk(), SizingLiquidation(),
                SizingLiqEntryMM())
