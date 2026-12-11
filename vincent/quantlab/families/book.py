"""Order books and microstructure: depth-walk VWAP fill, slippage vs. mid in bps, top-k depth imbalance,
microprice, and queue-position time to fill.

All answers are exact rationals. Independent solvers: cumulative-depth cost function evaluated by clipping (fill),
float-free re-derivation from cost totals (slippage), raw-sum forms (imbalance, microprice) and an exact event
simulation of the queue (queue).
"""
from __future__ import annotations

import math
from fractions import Fraction

from ..base import QLFamily, QLVariant, band_split, banded, fmt, numsol, pick_symbol, qf, show, split_int
from ...quant.tasks.common import price_places


def _book(rng, split, levels):
    """Two-sided book whose mid lies in a split-owned log band of [0.5, 90000)."""
    for _ in range(100):
        mid = banded(rng, split, 0.5, 90000.0, 6)
        places = price_places(float(mid))
        tick = Fraction(1, 10 ** places)
        mid = Fraction(round(mid / tick)) * tick
        spread_ticks = rng.randint(1, 4)
        best_bid = mid - tick * (spread_ticks // 2 + spread_ticks % 2)
        best_ask = best_bid + tick * spread_ticks
        if best_bid > 0 and band_split((best_bid + best_ask) / 2, 0.5, 90000.0) == split:
            break
    else:
        raise RuntimeError("book sampling failed")
    gap = max(tick, Fraction(round(float(mid) * rng.uniform(0.0002, 0.002) / float(tick))) * tick)
    unit = Fraction(10) ** (math.floor(math.log10(20000 / float(mid))) - 1)
    notional = rng.uniform(2000, 60000)

    def size():
        s = Fraction(round(notional * rng.uniform(0.3, 1.7) / float(mid) / float(unit))) * unit
        return s if s > 0 else unit
    asks = [(best_ask + gap * i, size()) for i in range(levels)]
    bids = [(best_bid - gap * i, size()) for i in range(levels)]
    if bids[-1][0] <= 0:
        return _book(rng, split, levels)
    return asks, bids, unit


def _lv(levels):
    return "; ".join(f"{fmt(p)} × {fmt(s)}" for p, s in levels)


def walk(levels, qty):
    rem, cost, used = qty, Fraction(0), []
    for p, s in levels:
        if rem <= 0:
            break
        take = min(rem, s)
        cost += take * p
        used.append((p, take))
        rem -= take
    if rem > 0:
        raise ValueError("insufficient depth")
    return cost, used


def clip_cost(levels, qty):
    cum, total = Fraction(0), Fraction(0)
    for p, s in levels:
        total += p * max(Fraction(0), min(s, qty - cum))
        cum += s
    return total


class VWAPFill(QLVariant):
    name = "book.vwap_fill"
    nonneg = True
    alt_kind = "exact-clip"
    cf_keys = ("qty",)
    templates = (
        "{sym} order book. Asks (price × size): {asks}. Bids: {bids}. A market {side} order for {qty} {base} walks the book. What is its average fill price? Round to {pl} decimals.",
        "Consider a marketable {side} of {qty} {base} on {sym}. Book: asks {asks}; bids {bids} (price × quantity). Compute the volume-weighted average execution price ({pl} dp).",
        "Depth snapshot for {sym} — asks: {asks}; bids: {bids}. If you {side} {qty} {base} at market, consuming levels in price priority, what VWAP do you get? {pl} decimals.",
        "Book (price × size) asks {asks} | bids {bids}. Fill a {side} market order of size {qty}: average price paid/received, rounded to {pl} decimal places?",
        "Walk the {sym} book for a {qty}-{base} market {side}: asks {asks}, bids {bids}. Report the average fill price to {pl} dp.",
    )

    def band_params(self):
        return {"mid": (0.5, 90000.0)}

    def sample(self, rng, split):
        levels = split_int(rng, split, {"train": (3, 5), "validation": (6, 6), "test": (7, 8)})
        asks, bids, unit = _book(rng, split, levels)
        side = rng.choice(["buy", "sell"])
        lv = asks if side == "buy" else bids
        depth = sum(s for _, s in lv)
        qty = Fraction(round(float(depth) * rng.uniform(0.25, 0.95) / float(unit))) * unit
        sym = pick_symbol(rng, split)
        return {"asks": asks, "bids": bids, "side": side, "qty": max(qty, unit), "sym": sym,
                "mid": (asks[0][0] + bids[0][0]) / 2}

    def valid(self, p):
        lv = p["asks"] if p["side"] == "buy" else p["bids"]
        return 0 < p["qty"] <= sum(s for _, s in lv)

    def fields(self, p):
        pl = price_places(float(p["mid"])) + 2
        return {"sym": p["sym"], "base": p["sym"][:-4], "asks": _lv(p["asks"]), "bids": _lv(p["bids"]),
                "side": p["side"], "qty": fmt(p["qty"]), "pl": pl}

    def solve(self, p):
        lv = p["asks"] if p["side"] == "buy" else p["bids"]
        cost, used = walk(lv, p["qty"])
        v = cost / p["qty"]
        steps = [f"A {p['side']} consumes the {'asks' if p['side'] == 'buy' else 'bids'} from the best price outward."]
        steps += [f"Take {fmt(t)} at {fmt(px)} = {fmt(t * px)}." for px, t in used]
        steps.append(f"Total = {fmt(cost)} for {fmt(p['qty'])}; VWAP = {show(v)}.")
        pl = price_places(float(p["mid"])) + 2
        return numsol(v, pl, steps, difficulty=1 + min(4, len(used)), signature=(len(used),))

    def alt(self, p):
        lv = p["asks"] if p["side"] == "buy" else p["bids"]
        return clip_cost(lv, p["qty"]) / p["qty"]

    def neg(self, p, sol):
        lv = p["asks"] if p["side"] == "buy" else p["bids"]
        cost, used = walk(lv, p["qty"])
        out = {}
        if len(used) > 1:
            out["WRONG_FORMULA"] = (sum(px for px, _ in used) / len(used), "Average of the touched level prices (unweighted).")
        other = p["bids"] if p["side"] == "buy" else p["asks"]
        if p["qty"] <= sum(s for _, s in other):
            out["SIGN_ERROR"] = (walk(other, p["qty"])[0] / p["qty"], "Walked the opposite side of the book.")
        return out


class Slippage(VWAPFill):
    name = "book.slippage_bps"
    templates = (
        "{sym} book — asks (price × size): {asks}; bids: {bids}. A market {side} of {qty} {base} executes against it. What is the slippage of the average fill versus the mid price, in bps (positive = cost)? 2 decimals.",
        "Execution cost check: {side} {qty} {base} at market on the book asks {asks} / bids {bids}. Express (VWAP vs. mid) as a cost in basis points of mid, 2 dp.",
        "Given asks {asks} and bids {bids} for {sym}, compute the slippage in bps relative to the mid for a {qty}-{base} market {side} (cost positive). Round to 2 dp.",
        "Book snapshot (price × qty): asks {asks}; bids {bids}. Market {side} size {qty}. Slippage vs. mid in basis points (adverse = positive), 2 decimals?",
    )

    def slip(self, p, ref=None):
        lv = p["asks"] if p["side"] == "buy" else p["bids"]
        cost, _ = walk(lv, p["qty"])
        v = cost / p["qty"]
        ref = p["mid"] if ref is None else ref
        sgn = 1 if p["side"] == "buy" else -1
        return sgn * (v - ref) / ref * 10000, v

    def solve(self, p):
        s, v = self.slip(p)
        steps = [f"Mid = ({fmt(p['asks'][0][0])} + {fmt(p['bids'][0][0])}) / 2 = {fmt(p['mid'])}.",
                 f"Walking the book gives VWAP = {show(v)}.",
                 f"Slippage = {'(VWAP - mid)' if p['side'] == 'buy' else '(mid - VWAP)'} / mid × 10000 = {show(s)} bps."]
        return numsol(s, 2, steps, unit="bps", difficulty=3, signature=(p["side"],))

    def alt(self, p):
        lv = p["asks"] if p["side"] == "buy" else p["bids"]
        cost = clip_cost(lv, p["qty"])
        mid_cost = p["mid"] * p["qty"]
        return (cost - mid_cost) / mid_cost * 10000 * (1 if p["side"] == "buy" else -1)

    def neg(self, p, sol):
        s, v = self.slip(p)
        best = p["asks"][0][0] if p["side"] == "buy" else p["bids"][0][0]
        return {"WRONG_FORMULA": (self.slip(p, best)[0], f"Slippage measured from the touch ({fmt(best)}) rather than the mid."),
                "UNIT_SCALE": (s / 100, "Reported the percentage figure as bps.")}


class Imbalance(QLVariant):
    name = "book.imbalance"
    alt_kind = "exact-raw"
    templates = (
        "{sym} depth (price × size). Bids: {bids}. Asks: {asks}. Compute the top-{k} order book imbalance (Σ bid size - Σ ask size) / (Σ bid size + Σ ask size) over the best {k} levels per side. 4 decimals.",
        "Order book imbalance over {k} levels: bids {bids}; asks {asks}. Use I = (B - A)/(B + A) with B, A the summed sizes of the top {k} bid / ask levels. Round to 4 dp.",
        "For the book bids {bids} | asks {asks}, what is the depth imbalance using the first {k} levels on each side (bid-heavy positive)? 4 decimals.",
        "Top-{k} imbalance (B − A)/(B + A), sizes only, for {sym}: bids {bids}; asks {asks}. 4 dp.",
    )

    def band_params(self):
        return {"mid": (0.5, 90000.0)}

    def sample(self, rng, split):
        levels = split_int(rng, split, {"train": (3, 5), "validation": (6, 6), "test": (7, 8)})
        asks, bids, unit = _book(rng, split, levels)
        return {"asks": asks, "bids": bids, "k": rng.randint(1, levels), "sym": pick_symbol(rng, split),
                "mid": (asks[0][0] + bids[0][0]) / 2}

    def fields(self, p):
        return {"sym": p["sym"], "asks": _lv(p["asks"]), "bids": _lv(p["bids"]), "k": p["k"]}

    def solve(self, p):
        k = p["k"]
        B, A = sum(s for _, s in p["bids"][:k]), sum(s for _, s in p["asks"][:k])
        v = (B - A) / (B + A)
        steps = [f"Top {k} bid sizes sum B = {fmt(B)}; top {k} ask sizes sum A = {fmt(A)}.",
                 f"I = ({fmt(B)} - {fmt(A)}) / ({fmt(B)} + {fmt(A)}) = {show(v)}."]
        return numsol(v, 4, steps, difficulty=1 + (k > 1) + (k > 3), signature=(int(v > 0),))

    def accept(self, p, sol):
        k = p["k"]
        return sum(s for _, s in p["bids"][:k]) != sum(s for _, s in p["asks"][:k])

    def alt(self, p):
        k = p["k"]
        B, A = sum(s for _, s in p["bids"][:k]), sum(s for _, s in p["asks"][:k])
        return 2 * B / (A + B) - 1

    def neg(self, p, sol):
        k = p["k"]
        B, A = sum(s for _, s in p["bids"][:k]), sum(s for _, s in p["asks"][:k])
        return {"WRONG_FORMULA": (B / A, "Imbalance taken as the ratio B / A."),
                "OFF_BY_ONE": ((sum(s for _, s in p["bids"][:k + 1]) - sum(s for _, s in p["asks"][:k + 1])) /
                               (sum(s for _, s in p["bids"][:k + 1]) + sum(s for _, s in p["asks"][:k + 1])),
                               f"Summed the top {k + 1} levels.") if k < len(p["bids"]) else None}


class Microprice(QLVariant):
    name = "book.microprice"
    nonneg = True
    alt_kind = "exact-raw"
    cf_keys = ("bq", "aq")
    templates = (
        "Best bid {bid} (size {bq}), best ask {ask} (size {aq}) on {sym}. Compute the size-weighted microprice (bid × ask size + ask × bid size) / (bid size + ask size). {pl} decimals.",
        "Top of book: bid {bid} × {bq}, ask {ask} × {aq}. What is the microprice, weighting each side's price by the opposite side's size? Round to {pl} dp.",
        "{sym} L1 quote: {bid} bid for {bq}, {ask} offered for {aq}. Microprice = (P_bid Q_ask + P_ask Q_bid)/(Q_bid + Q_ask). Give {pl} decimals.",
        "Imbalance-adjusted mid (microprice) for bid {bid}/{bq} and ask {ask}/{aq}? {pl} dp.",
    )

    def band_params(self):
        return {"mid": (0.5, 90000.0)}

    def sample(self, rng, split):
        asks, bids, unit = _book(rng, split, 1)
        return {"bid": bids[0][0], "ask": asks[0][0], "bq": bids[0][1], "aq": asks[0][1], "sym": pick_symbol(rng, split),
                "mid": (asks[0][0] + bids[0][0]) / 2}

    def valid(self, p):
        return p["bq"] > 0 and p["aq"] > 0 and p["ask"] > p["bid"]

    def fields(self, p):
        return {"bid": fmt(p["bid"]), "ask": fmt(p["ask"]), "bq": fmt(p["bq"]), "aq": fmt(p["aq"]), "sym": p["sym"],
                "pl": price_places(float(p["mid"])) + 2}

    def solve(self, p):
        b, a, bq, aq = p["bid"], p["ask"], p["bq"], p["aq"]
        v = (b * aq + a * bq) / (bq + aq)
        steps = [f"Numerator = {fmt(b)} × {fmt(aq)} + {fmt(a)} × {fmt(bq)} = {fmt(b * aq + a * bq)}.",
                 f"Denominator = {fmt(bq)} + {fmt(aq)} = {fmt(bq + aq)}.", f"Microprice = {show(v)}."]
        return numsol(v, price_places(float(p["mid"])) + 2, steps, difficulty=2, signature=(int(bq > aq),))

    def alt(self, p):
        b, a, bq, aq = p["bid"], p["ask"], p["bq"], p["aq"]
        return b + (a - b) * bq / (bq + aq)

    def neg(self, p, sol):
        b, a, bq, aq = p["bid"], p["ask"], p["bq"], p["aq"]
        return {"INVERTED_RATIO": ((b * bq + a * aq) / (bq + aq), "Each price weighted by its own side's size.")}


class Queue(QLVariant):
    name = "book.queue"
    nonneg = True
    alt_kind = "exact-event-sim"
    cf_keys = ("ahead", "rate", "cancel")
    templates = (
        "You join the bid queue at the best price on {sym} with an order of {own} {base}; {ahead} {base} are already ahead of you. Market sells hit this level at a constant {rate} {base} per minute, and orders ahead of you cancel at {cancel} {base} per minute (cancellations stop once nobody is ahead). How many minutes until your order is completely filled? 2 decimals.",
        "Queue position model (deterministic flows): {ahead} units ahead of your {own}-unit resting order, aggressive flow consumes {rate} units/min at your price, cancellations ahead remove {cancel} units/min while there is queue ahead. Time to full fill in minutes (2 dp)?",
        "A passive {own}-{base} order sits behind {ahead} {base}. Trades eat the level at {rate}/min and the queue in front shrinks additionally by cancellations of {cancel}/min. Assuming constant rates and no price move, when is your order fully filled? Minutes, 2 decimals.",
        "Resting order size {own}; queue ahead {ahead}; traded volume at the level {rate} per minute; cancels ahead {cancel} per minute (only while orders remain ahead). Minutes to complete fill? 2 dp.",
    )

    def band_params(self):
        return {"ahead": (5.0, 5000.0)}

    def sample(self, rng, split):
        ahead = banded(rng, split, 5.0, 5000.0, 1)
        rate = qf(max(0.1, float(ahead) * rng.uniform(0.05, 0.6)), 1)
        return {"ahead": ahead, "own": qf(max(0.1, float(ahead) * rng.uniform(0.05, 0.8)), 1), "rate": rate,
                "cancel": qf(float(rate) * rng.uniform(0, 0.8), 1), "sym": pick_symbol(rng, split)}

    def valid(self, p):
        return p["own"] > 0 and p["rate"] > 0 and p["cancel"] >= 0 and p["ahead"] > 0

    def fields(self, p):
        return {k: fmt(p[k]) for k in ("ahead", "own", "rate", "cancel")} | {"sym": p["sym"], "base": p["sym"][:-4]}

    def solve(self, p):
        t1 = p["ahead"] / (p["rate"] + p["cancel"])
        t2 = p["own"] / p["rate"]
        steps = [f"Queue ahead shrinks at {fmt(p['rate'])} + {fmt(p['cancel'])} = {fmt(p['rate'] + p['cancel'])} per minute.",
                 f"Time to reach the front = {fmt(p['ahead'])} / {fmt(p['rate'] + p['cancel'])} = {show(t1)} min.",
                 f"Then your {fmt(p['own'])} fills at {fmt(p['rate'])}/min: {show(t2)} min.",
                 f"Total = {show(t1 + t2)} minutes."]
        return numsol(t1 + t2, 2, steps, difficulty=2 + (p["cancel"] > 0), signature=(int(p["cancel"] > 0),))

    def alt(self, p):
        # event simulation: state (ahead, own) with piecewise-constant rates; advance to the next event exactly
        t, ahead, own = Fraction(0), p["ahead"], p["own"]
        while own > 0:
            if ahead > 0:
                dt = ahead / (p["rate"] + p["cancel"])
                t, ahead = t + dt, Fraction(0)
            else:
                t, own = t + own / p["rate"], Fraction(0)
        return t

    def neg(self, p, sol):
        return {"MISSING_TERM": ((p["ahead"] + p["own"]) / p["rate"], "Cancellations ignored: (ahead + own) / rate."),
                "WRONG_FORMULA": (p["ahead"] / (p["rate"] + p["cancel"]), "Reported only the time to reach the front of the queue.")}


class Book(QLFamily):
    name = "ql_book"
    description = "order books and microstructure"
    variants = (VWAPFill(), Slippage(), Imbalance(), Microprice(), Queue())
