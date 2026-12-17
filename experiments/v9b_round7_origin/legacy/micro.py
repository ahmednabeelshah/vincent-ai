"""Market microstructure: spreads, VWAP, walking the book, imbalance, taker-buy ratio, volume z-score, microprice.

Each quantity has an algebraically different second solver (running-average VWAP, prefix-sum + bisect book walk,
float ``statistics.pstdev`` z-score, mid + half-spread × imbalance microprice).
"""
from __future__ import annotations

import bisect
import statistics
from fractions import Fraction

from .common import base, pick_symbol, price, price_places, qty_for, tick
from .core import Family, Solution, Variant, banded, dec_sqrt, exact_str, fmt, near_tie, show


def _half(places: int) -> str:
    return fmt(Fraction(1, 2 * 10 ** places))


class MicroSpread(Variant):
    name = "micro.spread_bps"
    templates = (
        "{sym} order book: best bid {bid}, best ask {ask}. What is the {what} in basis points of the mid price, to 2 decimals?",
        "Top of book on {sym}: bid {bid} / ask {ask}. Express the {what} in bps relative to the mid ((bid+ask)/2). Two decimal places.",
        "Quoted market {bid} – {ask} ({sym}). Compute the {what} as bps of mid, rounded to 2 dp.",
        "Best bid = {bid}, best ask = {ask} on {sym}. {What} in basis points of the mid-price (2 decimals)?",
        "For the {sym} quote {bid} bid / {ask} offered, report the {what} in bps of mid to 2 dp.",
    )

    def band_params(self):
        return {"bid": (0.05, 120000.0)}

    def sample(self, rng, split):
        bid = price(rng, split)
        return {"sym": pick_symbol(rng, split), "bid": bid, "ask": bid + rng.randint(1, 60) * tick(bid),
                "half": rng.random() < 0.3}

    def fields(self, p):
        w = "half-spread" if p["half"] else "bid-ask spread"
        return {"sym": p["sym"], "bid": fmt(p["bid"]), "ask": fmt(p["ask"]), "what": w, "What": w[0].upper() + w[1:]}

    def solve(self, p):
        mid = (p["bid"] + p["ask"]) / 2
        sp = (p["ask"] - p["bid"]) / mid * 10000
        v = sp / 2 if p["half"] else sp
        steps = [f"Mid = ({fmt(p['bid'])} + {fmt(p['ask'])}) / 2 = {show(mid)}.",
                 f"Spread = {fmt(p['ask'])} - {fmt(p['bid'])} = {show(p['ask'] - p['bid'])}; in bps of mid = {show(sp, maxp=6)}."]
        if p["half"]:
            steps.append(f"Half-spread = {show(sp, maxp=6)} / 2 = {show(v, maxp=6)} bps.")
        steps.append(f"Rounded: {fmt(v, 2)} bps.")
        return Solution(fmt(v, 2), "decimal", steps, exact=exact_str(v), tolerance={"abs": "0.005"}, unit="bps",
                        confusions={"wrong_value": [fmt(sp, 2) if p["half"] else fmt(sp / 2, 2)]},
                        difficulty=1 + p["half"], signature=(p["half"],))

    def accept(self, p, sol):
        return not near_tie(Fraction(sol.exact), 2, Fraction(1, 1000))

    def alt(self, p):
        v = 2 * (p["ask"] - p["bid"]) / (p["ask"] + p["bid"]) * 10000
        return v / 2 if p["half"] else v


class MicroVWAP(Variant):
    name = "micro.vwap"
    templates = (
        "Trades printed on {sym} in one minute:\n{table}\nWhat is the volume-weighted average price? Round to {places} decimals.",
        "Compute the VWAP of these {sym} fills:\n{table}\nAnswer to {places} decimal places.",
        "{sym} execution report:\n{table}\nVWAP = Σ(price × qty) / Σqty. Give it to {places} dp.",
        "Using the trade tape below for {sym}, what is the VWAP ({places} decimals)?\n{table}",
        "Average fill price weighted by size for the following {sym} child orders ({places} dp):\n{table}",
    )

    def band_params(self):
        return {"p0": (0.05, 120000.0)}

    def sample(self, rng, split):
        p0 = price(rng, split)
        t = tick(p0)
        n = rng.randint(3, 8)
        trades = []
        for _ in range(n):
            px = Fraction(round(float(p0) * (1 + rng.uniform(-0.005, 0.005)) / float(t))) * t
            trades.append((px, qty_for(rng, p0, 50, 50000)))
        return {"sym": pick_symbol(rng, split), "p0": p0, "trades": trades, "places": price_places(float(p0)) + 2}

    def fields(self, p):
        rows = "\n".join(f"- {fmt(q)} {base(p['sym'])} @ {fmt(px)}" for px, q in p["trades"])
        return {"sym": p["sym"], "table": rows, "places": p["places"]}

    def solve(self, p):
        pv = sum(px * q for px, q in p["trades"])
        qv = sum(q for _, q in p["trades"])
        v = pv / qv
        steps = [f"Σ price × qty = {' + '.join(show(px * q) for px, q in p['trades'])} = {show(pv)}.",
                 f"Σ qty = {show(qv)}.",
                 f"VWAP = {show(pv)} / {show(qv)} = {show(v, maxp=10)} ≈ {fmt(v, p['places'])}."]
        simple = sum(px for px, _ in p["trades"]) / len(p["trades"])
        return Solution(fmt(v, p["places"]), "decimal", steps, exact=exact_str(v), tolerance={"abs": _half(p["places"])},
                        unit="USDT", confusions={"wrong_value": [fmt(simple, p["places"])]},
                        difficulty=1 + (len(p["trades"]) > 5), signature=(len(p["trades"]),))

    def accept(self, p, sol):
        return not near_tie(Fraction(sol.exact), p["places"], Fraction(1, 1000))

    def alt(self, p):
        v, Q = Fraction(0), Fraction(0)
        for px, q in p["trades"]:
            Q += q
            v += (px - v) * q / Q
        return v


class MicroWalkBook(Variant):
    name = "micro.walk_book"
    templates = (
        "{sym} {book_side} (best first):\n{table}\nA market {action} order for {qty} {base} sweeps the book. {ask}",
        "Order book depth, {book_side} side of {sym}:\n{table}\nIf a taker {action}s {qty} {base} immediately, walking the levels in order, {ask_l}",
        "Liquidity on the {book_side} of {sym}:\n{table}\nSimulate a {action} market order of {qty} {base} consuming levels from the best price outward. {ask}",
        "The visible {book_side} for {sym} is:\n{table}\nA {qty} {base} market {action} fills level by level. {ask}",
        "Walk the {sym} {book_side} for a market {action} of {qty} {base}:\n{table}\n{ask}",
    )

    def band_params(self):
        return {"best": (0.05, 120000.0)}

    def sample(self, rng, split):
        best = price(rng, split)
        t = tick(best)
        side = rng.choice(("buy", "sell"))
        d = 1 if side == "buy" else -1
        levels, px = [], best
        for _ in range(rng.randint(4, 6)):
            levels.append((px, qty_for(rng, best, 200, 60000)))
            px = px + d * rng.randint(1, 6) * t
        depth = sum(q for _, q in levels)
        k = rng.randint(2, len(levels))
        before = sum(q for _, q in levels[:k - 1])
        frac = Fraction(rng.randint(10, 100), 100)
        qty = before + levels[k - 1][1] * frac
        step = min(q for _, q in levels) / 100
        qty = Fraction(round(qty / step)) * step if qty / step > 1 else qty
        qty = min(qty, depth)
        mode = rng.choice(("avg", "avg", "slip_best", "slip_mid"))
        other = best - d * rng.randint(1, 5) * t
        return {"sym": pick_symbol(rng, split), "best": best, "side": side, "levels": levels, "qty": qty, "mode": mode,
                "other": other, "places": price_places(float(best)) + 2}

    def fields(self, p):
        rows = "\n".join(f"- {fmt(px)} × {fmt(q)}" for px, q in p["levels"])
        if p["mode"] == "avg":
            ask = f"What is the average fill price, to {p['places']} decimals?"
        elif p["mode"] == "slip_best":
            ask = "What is the slippage of the average fill versus the best level, as a positive cost in bps of the best price (2 decimals)?"
        else:
            opp = "best bid" if p["side"] == "buy" else "best ask"
            ask = (f"The {opp} is {fmt(p['other'])}. What is the cost of the average fill versus the mid price, "
                   f"in bps of mid as a positive number (2 decimals)?")
        return {"sym": p["sym"], "base": base(p["sym"]), "book_side": "asks" if p["side"] == "buy" else "bids",
                "action": p["side"], "qty": fmt(p["qty"]), "table": rows, "ask": ask, "ask_l": ask[0].lower() + ask[1:]}

    def solve(self, p):
        rem, cost, steps = p["qty"], Fraction(0), []
        for px, q in p["levels"]:
            if rem <= 0:
                break
            take = min(rem, q)
            cost += take * px
            rem -= take
            steps.append(f"Take {fmt(take)} @ {fmt(px)} = {show(take * px)}.")
        avg = cost / p["qty"]
        steps.append(f"Average = {show(cost)} / {fmt(p['qty'])} = {show(avg, maxp=10)}.")
        d = 1 if p["side"] == "buy" else -1
        if p["mode"] == "avg":
            steps.append(f"Rounded to {p['places']} dp: {fmt(avg, p['places'])}.")
            return Solution(fmt(avg, p["places"]), "decimal", steps, exact=exact_str(avg), tolerance={"abs": _half(p["places"])},
                            unit="USDT", difficulty=2 + (len(steps) > 4), signature=(p["side"], p["mode"], len(steps)))
        ref = p["best"] if p["mode"] == "slip_best" else (p["best"] + p["other"]) / 2
        v = d * (avg - ref) / ref * 10000
        steps.append(f"Reference = {show(ref)}; cost = {'(avg - ref)' if d == 1 else '(ref - avg)'} / ref × 10000 = {show(v, maxp=6)} ≈ {fmt(v, 2)} bps.")
        return Solution(fmt(v, 2), "decimal", steps, exact=exact_str(v), tolerance={"abs": "0.005"}, unit="bps",
                        difficulty=3 + (p["mode"] == "slip_mid"), signature=(p["side"], p["mode"], len(steps)))

    def accept(self, p, sol):
        places = p["places"] if p["mode"] == "avg" else 2
        return p["qty"] > 0 and not near_tie(Fraction(sol.exact), places, Fraction(1, 1000))

    def alt(self, p):
        cum, notional = [Fraction(0)], [Fraction(0)]
        for px, q in p["levels"]:
            cum.append(cum[-1] + q)
            notional.append(notional[-1] + px * q)
        k = bisect.bisect_left(cum, p["qty"])          # levels fully or partially used: 1..k
        cost = notional[k - 1] + (p["qty"] - cum[k - 1]) * p["levels"][k - 1][0]
        avg = cost / p["qty"]
        if p["mode"] == "avg":
            return avg
        ref = p["best"] if p["mode"] == "slip_best" else (p["best"] + p["other"]) / 2
        return abs(avg - ref) / ref * 10000


class MicroImbalance(Variant):
    name = "micro.imbalance"
    templates = (
        "{sym} top {n} levels — bid sizes: {bids}; ask sizes: {asks}. Compute the order book imbalance (B - A)/(B + A) using the summed sizes, to 4 decimals.",
        "Depth snapshot for {sym} (top {n}): bids {bids}, asks {asks}. Imbalance = (total bid size - total ask size)/(total bid size + total ask size). Four decimal places.",
        "Order book imbalance over the first {n} levels of {sym}: bid quantities {bids} vs ask quantities {asks}. Report (B−A)/(B+A) to 4 dp.",
        "Given bid sizes {bids} and ask sizes {asks} (top {n} levels, {sym}), what is the signed book imbalance (positive = bid heavy), 4 decimals?",
        "Signed top-{n} imbalance for {sym}: bids {bids}; asks {asks}. Use (ΣB − ΣA)/(ΣB + ΣA), 4 dp.",
    )

    def band_params(self):
        return {"scale": (1.0, 100000.0)}

    def sample(self, rng, split):
        scale = banded(rng, split, 1.0, 100000.0, 3)
        n = rng.randint(1, 5)
        tilt = rng.uniform(0.3, 3.0)
        mk = lambda f: Fraction(f"{float(scale) * f * rng.uniform(0.2, 2.0):.3f}") + Fraction(1, 1000)  # noqa: E731
        return {"sym": pick_symbol(rng, split), "scale": scale, "bids": [mk(tilt) for _ in range(n)], "asks": [mk(1) for _ in range(n)]}

    def fields(self, p):
        return {"sym": p["sym"], "n": len(p["bids"]), "bids": ", ".join(fmt(x) for x in p["bids"]), "asks": ", ".join(fmt(x) for x in p["asks"])}

    def solve(self, p):
        B, A = sum(p["bids"]), sum(p["asks"])
        v = (B - A) / (B + A)
        steps = [f"B = {show(B)}, A = {show(A)}.", f"Imbalance = ({show(B)} - {show(A)}) / ({show(B)} + {show(A)}) = {show(v, maxp=8)} ≈ {fmt(v, 4)}."]
        return Solution(fmt(v, 4), "decimal", steps, exact=exact_str(v), tolerance={"abs": "0.00005"}, unit=None,
                        difficulty=1 + (len(p["bids"]) > 2), signature=(len(p["bids"]), int(v > 0)))

    def accept(self, p, sol):
        v = Fraction(sol.exact)
        return abs(v) >= Fraction(1, 1000) and not near_tie(v, 4, Fraction(1, 1000))

    def alt(self, p):
        B, A = Fraction(0), Fraction(0)
        for b in p["bids"]:
            B += b
        for a in p["asks"]:
            A += a
        return 2 * B / (A + B) - 1


class MicroTakerRatio(Variant):
    name = "micro.taker_buy_ratio"
    templates = (
        "A closed 5-minute {sym} bar has {given}. What is the taker-buy ratio (taker buy volume / total traded volume), to 4 decimals?",
        "Bar statistics for {sym}: {given}. Compute the fraction of volume that was taker buying, 4 dp.",
        "{sym} kline: {given}. Taker-buy ratio to 4 decimal places?",
        "From {given} on {sym}, what share of the bar's volume came from aggressive buyers? Four decimals.",
        "Taker-buy ratio check ({sym}): {given}. Report taker buy / total volume to 4 dp.",
    )

    def band_params(self):
        return {"vol": (10.0, 5000000.0)}

    def sample(self, rng, split):
        vol = banded(rng, split, 10.0, 5000000.0, 3)
        tb = Fraction(f"{float(vol) * rng.uniform(0.2, 0.8):.3f}")
        return {"sym": pick_symbol(rng, split), "vol": vol, "tb": tb, "mode": rng.choice(("total", "split"))}

    def fields(self, p):
        b = base(p["sym"])
        if p["mode"] == "total":
            g = f"total volume {fmt(p['vol'])} {b} and taker buy base volume {fmt(p['tb'])} {b}"
        else:
            g = f"taker buy volume {fmt(p['tb'])} {b} and taker sell volume {fmt(p['vol'] - p['tb'])} {b}"
        return {"sym": p["sym"], "given": g}

    def solve(self, p):
        v = p["tb"] / p["vol"]
        steps = ([f"Total volume = {fmt(p['tb'])} + {fmt(p['vol'] - p['tb'])} = {fmt(p['vol'])}."] if p["mode"] == "split" else [])
        steps.append(f"Ratio = {fmt(p['tb'])} / {fmt(p['vol'])} = {show(v, maxp=8)} ≈ {fmt(v, 4)}.")
        return Solution(fmt(v, 4), "decimal", steps, exact=exact_str(v), tolerance={"abs": "0.00005"},
                        confusions={"wrong_value": [fmt(p["tb"] / (p["vol"] - p["tb"]), 4)]} if p["mode"] == "split" else {},
                        difficulty=1 + (p["mode"] == "split"), signature=(p["mode"],))

    def accept(self, p, sol):
        return not near_tie(Fraction(sol.exact), 4, Fraction(1, 1000))

    def alt(self, p):
        return 1 - (p["vol"] - p["tb"]) / p["vol"]


def zscore(prev, last):
    n = len(prev)
    mean = sum(prev) / n
    var = sum((v - mean) ** 2 for v in prev) / n
    sd = dec_sqrt(var) if var else Fraction(1)
    return mean, var, sd, (last - mean) / sd


class MicroVolumeZ(Variant):
    name = "micro.volume_z"
    templates = (
        "The previous {n} closed {sym} bars had volumes {prev}. The latest closed bar's volume is {last}. Using the mean and the population standard deviation (divide by n) of the previous {n} volumes, what is the latest bar's volume z-score, to 3 decimals?",
        "Volume z-score: baseline = previous {n} bars ({prev}); latest volume {last} ({sym}). Use population SD (ddof = 0). Three decimals.",
        "{sym} volumes, oldest to newest, for the {n} bars before the signal bar: {prev}. Signal bar volume: {last}. z = (last − mean)/σ with σ the population standard deviation of the {n} prior volumes. Report z to 3 dp.",
        "Compute how many population standard deviations the latest volume {last} lies from the mean of the prior {n} volumes {prev} ({sym}). 3 decimals.",
        "Prior-window volumes ({n} bars, {sym}): {prev}. Current bar volume {last}. Volume z (population σ, 3 dp)?",
    )

    def band_params(self):
        return {"scale": (10.0, 1000000.0)}

    def sample(self, rng, split):
        scale = banded(rng, split, 10.0, 1000000.0, 1)
        n = rng.randint(6, 23)
        prev = [Fraction(f"{float(scale) * rng.uniform(0.5, 1.5):.1f}") for _ in range(n)]
        last = Fraction(f"{float(scale) * rng.uniform(0.4, 3.5):.1f}")
        return {"sym": pick_symbol(rng, split), "scale": scale, "prev": prev, "last": last}

    def fields(self, p):
        return {"sym": p["sym"], "n": len(p["prev"]), "prev": ", ".join(fmt(x) for x in p["prev"]), "last": fmt(p["last"])}

    def solve(self, p):
        mean, var, sd, z = zscore(p["prev"], p["last"])
        steps = [f"Mean of the {len(p['prev'])} prior volumes = {show(mean, maxp=6)}.",
                 f"Population variance = {show(var, maxp=6)}; σ = {show(sd, maxp=6)}.",
                 f"z = ({fmt(p['last'])} - {show(mean, maxp=6)}) / {show(sd, maxp=6)} = {show(z, maxp=6)} ≈ {fmt(z, 3)}."]
        return Solution(fmt(z, 3), "decimal", steps, exact=fmt(z, 30), tolerance={"abs": "0.0005"}, unit=None,
                        difficulty=3 + (len(p["prev"]) > 15), signature=(len(p["prev"]) // 6, int(z > 0)), alt_tol="1e-9")

    def accept(self, p, sol):
        return len(set(p["prev"])) > 1 and not near_tie(Fraction(sol.exact), 3, Fraction(1, 100))

    def alt(self, p):
        prev = [float(x) for x in p["prev"]]
        return (float(p["last"]) - statistics.fmean(prev)) / statistics.pstdev(prev)


class MicroMicroprice(Variant):
    """HELD OUT (test only)."""
    name = "micro.microprice"
    holdout = True
    templates = (
        "{sym} top of book: bid {bid} (size {qb}), ask {ask} (size {qa}). Compute the size-weighted microprice (bid × ask size + ask × bid size) / (bid size + ask size), to {places} decimals.",
        "Microprice for {sym}: best bid {bid} × {qb}, best ask {ask} × {qa}. Weight each price by the opposite side's size. {places} dp.",
    )

    def band_params(self):
        return {"bid": (0.05, 120000.0)}

    def sample(self, rng, split):
        bid = price(rng, split)
        return {"sym": pick_symbol(rng, split), "bid": bid, "ask": bid + rng.randint(1, 20) * tick(bid),
                "qb": qty_for(rng, bid, 100, 100000), "qa": qty_for(rng, bid, 100, 100000), "places": price_places(float(bid)) + 2}

    def fields(self, p):
        return {"sym": p["sym"], "bid": fmt(p["bid"]), "ask": fmt(p["ask"]), "qb": fmt(p["qb"]), "qa": fmt(p["qa"]), "places": p["places"]}

    def solve(self, p):
        v = (p["bid"] * p["qa"] + p["ask"] * p["qb"]) / (p["qa"] + p["qb"])
        steps = [f"Numerator = {fmt(p['bid'])} × {fmt(p['qa'])} + {fmt(p['ask'])} × {fmt(p['qb'])} = {show(p['bid'] * p['qa'] + p['ask'] * p['qb'])}.",
                 f"Denominator = {show(p['qa'] + p['qb'])}; microprice = {show(v, maxp=10)} ≈ {fmt(v, p['places'])}."]
        mid = (p["bid"] + p["ask"]) / 2
        return Solution(fmt(v, p["places"]), "decimal", steps, exact=exact_str(v), tolerance={"abs": _half(p["places"])},
                        unit="USDT", confusions={"wrong_value": [fmt(mid, p["places"])]}, difficulty=3,
                        signature=(int(p["qb"] > p["qa"]),))

    def accept(self, p, sol):
        return not near_tie(Fraction(sol.exact), p["places"], Fraction(1, 1000))

    def alt(self, p):
        mid = (p["bid"] + p["ask"]) / 2
        imb = (p["qb"] - p["qa"]) / (p["qb"] + p["qa"])
        return mid + (p["ask"] - p["bid"]) / 2 * imb


class Micro(Family):
    name = "micro"
    description = "Spread bps, VWAP, order-book walks, imbalance, taker-buy ratio, volume z-score, microprice."
    variants = (MicroSpread(), MicroVWAP(), MicroWalkBook(), MicroImbalance(), MicroTakerRatio(), MicroVolumeZ(), MicroMicroprice())
