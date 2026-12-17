"""Rupaiyya rule application: scanner_5m qualification, levels, closed-window validity, paper-simulator returns
and exit events, on SYNTHETIC candles (no market data, no backtests).

Two implementations per rule:
* ``*_exact``: Fractions / 50-digit square roots (what a careful reasoner computes);
* ``*_float``: a line-by-line mirror of the pinned source's float arithmetic (``rupaiyya_ref.PINNED``).
An instance is kept only if both agree (no float-boundary ambiguity). The corpus builder additionally runs every
scanner item through the *actual* pinned Rupaiyya functions in a sandboxed subprocess (``rupaiyya_ref.cross_check``).
Constants come from ``rupaiyya_ref.CONSTANTS`` (each pinned by regex against its blob).
"""
from __future__ import annotations

import math
from fractions import Fraction
from typing import Any, Dict, List, Optional

from .common import pick_symbol, price, price_places, tick
from .core import Family, Solution, Variant, banded, dec_sqrt, exact_str, fmt, near_tie, show
from .rupaiyya_ref import COMMIT, PINNED, REPOSITORY

STEP = 300_000
DEFAULT = {"tbr_long_min": Fraction("0.56"), "tbr_short_max": Fraction("0.44"), "vol_z_min": Fraction("1.5"),
           "sl_pct": Fraction("0.006"), "tp1_pct": Fraction("0.006"), "tp2_pct": Fraction("0.012"), "ttl_seconds": 900}
PROMOTED = [
    {"tbr_long_min": Fraction("0.6"), "tbr_short_max": Fraction("0.4"), "vol_z_min": Fraction("2")},
    {"tbr_long_min": Fraction("0.58"), "tbr_short_max": Fraction("0.42"), "vol_z_min": Fraction("1")},
    {"tbr_long_min": Fraction("0.56"), "tbr_short_max": Fraction("0.44"), "vol_z_min": Fraction("2.5"), "sl_pct": Fraction("0.008"),
     "tp1_pct": Fraction("0.008"), "tp2_pct": Fraction("0.016")},
    {"tbr_long_min": Fraction("0.55"), "tbr_short_max": Fraction("0.45"), "vol_z_min": Fraction("1.5"), "tp2_pct": Fraction("0.018")},
]
ENTRY_COST, EXIT_COST = Fraction("0.00045"), Fraction("0.00165")
DECISIONS = ("LONG", "SHORT", "REJECT_VOLUME", "REJECT_TAKER_RATIO", "INVALID_LEVELS")
SRC_5M = {"repository": REPOSITORY, "commit": COMMIT, "path": "scanner_5m.py", "blob_sha": PINNED["scanner_5m.py"]}
SRC_PAPER = {"repository": REPOSITORY, "commit": COMMIT, "path": "paper_trade_simulator.py", "blob_sha": PINNED["paper_trade_simulator.py"]}
# Chronologically disjoint synthetic clocks per split (epoch ms): train 2025, validation Jan-Feb 2026, test Mar-May 2026.
CLOCK = {"train": (1735689600000, 1767225600000), "validation": (1767225600000, 1772323200000),
         "test": (1772323200000, 1780272000000)}


def params_json(p: Dict[str, Any]) -> Dict[str, Any]:
    return {k: (float(v) if isinstance(v, Fraction) else v) for k, v in p.items()}


def p_text(p: Dict[str, Any]) -> str:
    return (f"vol_z_min {fmt(p['vol_z_min'])}, tbr_long_min {fmt(p['tbr_long_min'])}, tbr_short_max {fmt(p['tbr_short_max'])}, "
            f"sl_pct {fmt(p['sl_pct'])}, tp1_pct {fmt(p['tp1_pct'])}, tp2_pct {fmt(p['tp2_pct'])}")


# ------------------------------------------------------------------ rule implementations
def levels_exact(close: Fraction, side: str, p: Dict[str, Any]) -> Dict[str, Fraction]:
    d = 1 if side == "LONG" else -1
    return {"sl": _round_half_even(close * (1 - d * p["sl_pct"]), 6), "tp1": _round_half_even(close * (1 + d * p["tp1_pct"]), 6),
            "tp2": _round_half_even(close * (1 + d * p["tp2_pct"]), 6)}


def levels_float(close: Fraction, side: str, p: Dict[str, Any]) -> Dict[str, Fraction]:
    c, d = float(fmt(close)), 1 if side == "LONG" else -1
    return {k: Fraction(repr(round(c * (1 + s * d * float(p[key])), 6))) for k, s, key in
            (("sl", -1, "sl_pct"), ("tp1", 1, "tp1_pct"), ("tp2", 1, "tp2_pct"))}


def _round_half_even(x: Fraction, places: int) -> Fraction:
    y = x * 10 ** places
    f = math.floor(y)
    r = y - f
    if r > Fraction(1, 2) or (r == Fraction(1, 2) and f % 2 == 1):
        f += 1
    return Fraction(f, 10 ** places)


def levels_ok(close, lv, side) -> bool:
    if side == "LONG":
        return 0 < lv["sl"] < close < lv["tp1"] <= lv["tp2"]
    return 0 < lv["tp2"] <= lv["tp1"] < close < lv["sl"]


def decide_exact(bars, p):
    """bars: list of (close, volume, taker_buy) Fractions, oldest first, 24 closed bars. Returns (decision, info)."""
    vols = [b[1] for b in bars[:-1]]
    mean = sum(vols) / len(vols)
    var = sum((v - mean) ** 2 for v in vols) / len(vols)
    sd = dec_sqrt(var) if var else Fraction(1)
    close, lv, tb = bars[-1]
    tbr = tb / lv if lv > 0 else Fraction(1, 2)
    z = (lv - mean) / sd
    info = {"mean": mean, "sd": sd, "z": z, "tbr": tbr, "close": close, "lv": lv, "tb": tb}
    if z < p["vol_z_min"]:
        return "REJECT_VOLUME", info
    if tbr >= p["tbr_long_min"]:
        side = "LONG"
    elif tbr <= p["tbr_short_max"]:
        side = "SHORT"
    else:
        return "REJECT_TAKER_RATIO", info
    lvl = levels_exact(close, side, p)
    info["side"], info["levels"] = side, lvl
    return (side if levels_ok(close, lvl, side) else "INVALID_LEVELS"), info


def decide_float(bars, p):
    """Line-by-line mirror of scanner_5m.scan_5m_signals' float arithmetic."""
    vols = [float(fmt(b[1])) for b in bars[:-1]]
    mean_v = sum(vols) / len(vols)
    std_v = math.sqrt(sum((v - mean_v) ** 2 for v in vols) / len(vols)) or 1.0
    last_close, last_vol, taker = (float(fmt(x)) for x in bars[-1])
    tbr = taker / last_vol if last_vol > 0 else 0.5
    vol_z = (last_vol - mean_v) / std_v
    if vol_z < float(p["vol_z_min"]):
        return "REJECT_VOLUME"
    if tbr >= float(p["tbr_long_min"]):
        side = "LONG"
    elif tbr <= float(p["tbr_short_max"]):
        side = "SHORT"
    else:
        return "REJECT_TAKER_RATIO"
    d = 1 if side == "LONG" else -1
    sl = round(last_close * (1 - d * float(p["sl_pct"])), 6)
    tp1 = round(last_close * (1 + d * float(p["tp1_pct"])), 6)
    tp2 = round(last_close * (1 + d * float(p["tp2_pct"])), 6)
    ok = (0 < sl < last_close < tp1 <= tp2) if side == "LONG" else (0 < tp2 <= tp1 < last_close < sl)
    return side if ok else "INVALID_LEVELS"


def klines(bars, end_open_ms):
    """Binance kline rows (strings, as the API returns) for 24 bars whose last bar opens at end_open_ms."""
    n = len(bars)
    rows = []
    for i, (c, v, tb) in enumerate(bars):
        o = end_open_ms - (n - 1 - i) * STEP
        cs = fmt(c)
        rows.append([o, cs, cs, cs, cs, fmt(v), o + STEP - 1, "0", 1, fmt(tb), "0", "0"])
    return rows


def _clock(rng, split):
    lo, hi = CLOCK[split]
    bucket = rng.randrange(lo // STEP + 30, hi // STEP)
    now_ms = bucket * STEP + rng.randint(60_000, 200_000)
    return now_ms, (now_ms // STEP - 1) * STEP


def _vol_bars(rng, close0: Fraction, vscale: float, n: int = 24):
    t = tick(close0)
    closes, c = [], float(close0)
    for _ in range(n):
        c *= 1 + rng.gauss(0, 0.002)
        closes.append(max(t, Fraction(round(c / float(t))) * t))
    vols = [Fraction(f"{vscale * rng.uniform(0.6, 1.4):.3f}") for _ in range(n - 1)]
    return closes, vols


# ------------------------------------------------------------------ variants
class _Rupaiyya(Variant):
    provenance = SRC_5M


class ScannerDecision(_Rupaiyya):
    name = "scanner.decision"
    weight = 2.0
    templates = (
        "Rupaiyya 5m scanner, {sym} USDT perpetual. The 24 most recent CLOSED five-minute bars (oldest first; the window is complete and contiguous):\n{table}\n{params} What decision does scanner_5m record for the last bar? Allowed labels: LONG, SHORT, REJECT_VOLUME, REJECT_TAKER_RATIO, INVALID_LEVELS.",
        "Apply Rupaiyya's scanner_5m qualification to this closed window for {sym} (24 contiguous 5m bars, oldest first):\n{table}\n{params} Report the decision label (LONG, SHORT, REJECT_VOLUME, REJECT_TAKER_RATIO or INVALID_LEVELS).",
        "{sym}, 5-minute bars, oldest → newest (all closed, no gaps):\n{table}\nScanner configuration: {params_l} Which SCANNER_5M_EVIDENCE decision does the newest bar get? One of LONG / SHORT / REJECT_VOLUME / REJECT_TAKER_RATIO / INVALID_LEVELS.",
        "Evidence replay for scanner_5m on {sym}. Closed window:\n{table}\n{params} Determine the per-market decision (LONG, SHORT, REJECT_VOLUME, REJECT_TAKER_RATIO, INVALID_LEVELS).",
        "Here is a complete 24-bar closed 5m window for {sym}:\n{table}\n{params} Using the scanner_5m rules (volume z-score of the last bar against the previous 23 bars with population SD, then taker-buy ratio, then level validity), what is the decision? Labels: LONG, SHORT, REJECT_VOLUME, REJECT_TAKER_RATIO, INVALID_LEVELS.",
    )

    def band_params(self):
        return {"close0": (0.001, 120000.0)}

    def sample(self, rng, split):
        target = rng.choices(DECISIONS, weights=(3, 3, 3, 3, 2))[0]
        cfg = dict(DEFAULT)
        mode = "default" if rng.random() < 0.6 else "promoted"
        if mode == "promoted":
            cfg.update(rng.choice(PROMOTED))
        state_defaults = mode == "promoted" or rng.random() < 0.5
        if target == "INVALID_LEVELS":
            bands = {"close0": (0.00002, 0.0001)}
            close0 = banded(rng, split, 0.00002, 0.0001, 7)
        else:
            bands = {"close0": (0.001, 120000.0)}
            close0 = price(rng, split, 0.001, 120000.0)
        vscale = 10 ** rng.uniform(1, 6)
        closes, vols = _vol_bars(rng, close0, vscale)
        if target == "INVALID_LEVELS":
            closes = [Fraction(f"{float(close0) * rng.uniform(0.98, 1.02):.7f}") for _ in closes]
        mean = sum(vols) / len(vols)
        sd = dec_sqrt(sum((v - mean) ** 2 for v in vols) / len(vols))
        zmin = float(cfg["vol_z_min"])
        z = rng.uniform(-1.5, zmin - 0.03) if target == "REJECT_VOLUME" else rng.uniform(zmin + 0.03, zmin + 5)
        lv = Fraction(f"{max(0.001, float(mean) + z * float(sd)):.3f}")
        lo, hi = float(cfg["tbr_short_max"]), float(cfg["tbr_long_min"])
        if target in ("LONG", "INVALID_LEVELS") or (target == "REJECT_VOLUME" and rng.random() < 0.5):
            r = hi if rng.random() < 0.12 else rng.uniform(hi + 0.002, 0.95)
        elif target == "SHORT":
            r = lo if rng.random() < 0.12 else rng.uniform(0.05, lo - 0.002)
        else:
            r = rng.uniform(lo + 0.002, hi - 0.002)
        tb = Fraction(f"{float(lv) * r:.3f}") if r not in (lo, hi) else lv * Fraction(str(r))
        tb = min(tb, lv)
        bars = [(c, v, Fraction(f"{float(v) * rng.uniform(0.3, 0.7):.3f}")) for c, v in zip(closes[:-1], vols)]
        bars.append((closes[-1], lv, tb))
        now_ms, end_open = _clock(rng, split)
        return {"sym": pick_symbol(rng, split), "close0": close0, "cfg": cfg, "mode": mode, "state": state_defaults,
                "bars": bars, "now_ms": now_ms, "end_open": end_open, "boundary": r in (lo, hi), "_bands": bands}

    def fields(self, p):
        rows = ["| # | open_time_ms | close | volume | taker_buy_volume |", "|---|---|---|---|---|"]
        for i, (c, v, tb) in enumerate(p["bars"], 1):
            rows.append(f"| {i} | {p['end_open'] - (24 - i) * STEP} | {fmt(c)} | {fmt(v)} | {fmt(tb)} |")
        if p["mode"] == "default" and not p["state"]:
            params = "Use the default scanner_5m parameters."
        elif p["mode"] == "default":
            params = f"Default parameters: {p_text(p['cfg'])}."
        else:
            params = f"A promoted configuration is active: {p_text(p['cfg'])}."
        return {"sym": p["sym"], "table": "\n".join(rows), "params": params, "params_l": params[0].lower() + params[1:]}

    def solve(self, p):
        dec, info = decide_exact(p["bars"], p["cfg"])
        cfg = p["cfg"]
        src = f"scanner_5m.py@{PINNED['scanner_5m.py'][:7]}"
        steps = []
        if p["mode"] == "default" and not p["state"]:
            steps.append(f"Default parameters ({src} DEFAULT_PARAMS): {p_text(cfg)}.")
        steps += [f"Prior 23 volumes: mean = {show(info['mean'], maxp=6)}, population SD = {show(info['sd'], maxp=6)}.",
                  f"Last bar volume {fmt(info['lv'])}: z = ({fmt(info['lv'])} - {show(info['mean'], maxp=6)}) / {show(info['sd'], maxp=6)} = {show(info['z'], maxp=4)}."]
        if dec == "REJECT_VOLUME":
            steps.append(f"z {show(info['z'], maxp=4)} < vol_z_min {fmt(cfg['vol_z_min'])} → REJECT_VOLUME (taker ratio not evaluated).")
        else:
            steps.append(f"z {show(info['z'], maxp=4)} ≥ vol_z_min {fmt(cfg['vol_z_min'])}, volume passes.")
            steps.append(f"Taker-buy ratio = {fmt(info['tb'])} / {fmt(info['lv'])} = {show(info['tbr'], maxp=6)}.")
            if dec == "REJECT_TAKER_RATIO":
                steps.append(f"{fmt(cfg['tbr_short_max'])} < ratio < {fmt(cfg['tbr_long_min'])} → REJECT_TAKER_RATIO.")
            else:
                side = info["side"]
                cmp_ = f"≥ tbr_long_min {fmt(cfg['tbr_long_min'])} → LONG side" if side == "LONG" else f"≤ tbr_short_max {fmt(cfg['tbr_short_max'])} → SHORT side"
                steps.append(f"Ratio {cmp_}.")
                lv = info["levels"]
                steps.append(f"Levels from close {fmt(info['close'])} (rounded to 6 dp): SL {fmt(lv['sl'])}, TP1 {fmt(lv['tp1'])}, TP2 {fmt(lv['tp2'])}.")
                order = "0 < SL < close < TP1 ≤ TP2" if side == "LONG" else "0 < TP2 ≤ TP1 < close < SL"
                steps.append(f"Required order {order}: {'holds' if dec == side else 'fails'} → {dec}.")
        return Solution(dec, "label", steps, labels=DECISIONS, opposites={"LONG": "SHORT", "SHORT": "LONG"},
                        difficulty=3 + (dec in ("INVALID_LEVELS", "REJECT_TAKER_RATIO")) + (p["mode"] == "default" and not p["state"]),
                        signature=(dec, p["mode"], int(p["state"]), int(p["boundary"])))

    def accept(self, p, sol):
        dec, info = decide_exact(p["bars"], p["cfg"])
        if dec != decide_float(p["bars"], p["cfg"]):
            return False
        if abs(info["z"] - p["cfg"]["vol_z_min"]) < Fraction(1, 10 ** 6):
            return False
        if not p["boundary"] and dec != "REJECT_VOLUME":
            if min(abs(info["tbr"] - p["cfg"]["tbr_long_min"]), abs(info["tbr"] - p["cfg"]["tbr_short_max"])) < Fraction(1, 10 ** 6):
                return False
        return all(0 <= tb <= v for _, v, tb in p["bars"])

    def alt(self, p):
        return decide_float(p["bars"], p["cfg"])

    def xcheck_case(self, p) -> Dict[str, Any]:
        cfg = params_json(p["cfg"])
        cfg["symbols"] = ["XCHKUSDT"]
        return {"kind": "scan", "params": cfg, "now_ms": p["now_ms"], "klines": {"XCHKUSDT": klines(p["bars"], p["end_open"])}}


class ScannerLevels(_Rupaiyya):
    name = "scanner.levels"
    templates = (
        "scanner_5m has qualified a {side} on {sym} with last close {close}. With sl_pct {sl}, tp1_pct {tp1} and tp2_pct {tp2}, what are the stop-loss and take-profit levels it computes (each rounded to 6 decimals as in the source)? Answer as JSON {{\"sl\": ..., \"tp1\": ..., \"tp2\": ...}}.",
        "Compute Rupaiyya scanner_5m levels for a {side} signal at close {close} ({sym}): sl = close × (1 ∓ sl_pct), tp = close × (1 ± tp_pct), rounded to 6 dp; sl_pct = {sl}, tp1_pct = {tp1}, tp2_pct = {tp2}. JSON object with keys sl, tp1, tp2.",
        "{sym} {side} signal, close {close}. Parameters sl_pct {sl}, tp1_pct {tp1}, tp2_pct {tp2}. Give the scanner's rounded (6 dp) levels as JSON with keys \"sl\", \"tp1\", \"tp2\".",
        "Level calculation (scanner_5m, 6-decimal rounding) for a {side} on {sym}: close = {close}, sl_pct = {sl}, tp1_pct = {tp1}, tp2_pct = {tp2}. Return {{\"sl\": x, \"tp1\": y, \"tp2\": z}}.",
        "What SL/TP1/TP2 does Rupaiyya's 5m scanner attach to a {side} at {close} on {sym}, using sl_pct {sl}, tp1_pct {tp1}, tp2_pct {tp2} and rounding each level to 6 decimals? JSON keys sl, tp1, tp2.",
    )

    def band_params(self):
        return {"close": (0.001, 120000.0)}

    def sample(self, rng, split):
        cfg = dict(DEFAULT)
        if rng.random() < 0.4:
            cfg.update(rng.choice(PROMOTED))
        return {"sym": pick_symbol(rng, split), "side": rng.choice(("LONG", "SHORT")), "close": price(rng, split, 0.001, 120000.0),
                "cfg": cfg, "json_places": 6}

    def fields(self, p):
        c = p["cfg"]
        return {"sym": p["sym"], "side": p["side"], "close": fmt(p["close"]), "sl": fmt(c["sl_pct"]), "tp1": fmt(c["tp1_pct"]),
                "tp2": fmt(c["tp2_pct"])}

    def solve(self, p):
        lv = levels_exact(p["close"], p["side"], p["cfg"])
        d = "1 - " if p["side"] == "LONG" else "1 + "
        u = "1 + " if p["side"] == "LONG" else "1 - "
        c = p["cfg"]
        steps = [f"SL = {fmt(p['close'])} × ({d}{fmt(c['sl_pct'])}) = {show(p['close'] * (1 - (1 if p['side'] == 'LONG' else -1) * c['sl_pct']))} → {fmt(lv['sl'])}.",
                 f"TP1 = {fmt(p['close'])} × ({u}{fmt(c['tp1_pct'])}) → {fmt(lv['tp1'])}; TP2 = {fmt(p['close'])} × ({u}{fmt(c['tp2_pct'])}) → {fmt(lv['tp2'])}."]
        ans = '{"sl": %s, "tp1": %s, "tp2": %s}' % (fmt(lv["sl"]), fmt(lv["tp1"]), fmt(lv["tp2"]))
        return Solution(ans, "json", steps, difficulty=2 + (p["side"] == "SHORT"), signature=(p["side"],))

    def accept(self, p, sol):
        ex, fl = levels_exact(p["close"], p["side"], p["cfg"]), levels_float(p["close"], p["side"], p["cfg"])
        if ex != fl or not levels_ok(p["close"], ex, p["side"]):
            return False
        d = 1 if p["side"] == "LONG" else -1
        raw = [p["close"] * (1 - d * p["cfg"]["sl_pct"]), p["close"] * (1 + d * p["cfg"]["tp1_pct"]), p["close"] * (1 + d * p["cfg"]["tp2_pct"])]
        return not any(near_tie(x, 6, Fraction(1, 10 ** 6)) for x in raw)

    def alt(self, p):
        return levels_float(p["close"], p["side"], p["cfg"])

    def xcheck_case(self, p):
        return {"kind": "levels", "params": params_json(p["cfg"]), "close": fmt(p["close"]), "side": p["side"]}


def returns_exact(side, plan_entry, plan_sl, entry, exit_, tp1=None):
    s = 1 if side == "LONG" else -1
    rem = Fraction(1, 2) if tp1 is not None else Fraction(1)
    gross = s * ((1 - rem) * (tp1 / entry - 1)) if tp1 is not None else Fraction(0)
    gross += s * (rem * (exit_ / entry - 1))
    cost = ENTRY_COST + EXIT_COST * (((1 - rem) * tp1 / entry if tp1 is not None else 0) + rem * exit_ / entry)
    net = gross - cost
    risk = abs(plan_entry - plan_sl) / plan_entry
    return net / risk, net * 100, gross, cost, risk


class ScannerPaperReturn(_Rupaiyya):
    name = "scanner.paper_return"
    provenance = SRC_PAPER
    templates = (
        "Rupaiyya paper simulator: a {side} plan on {sym} has planned entry {pe} and stop {psl}. The paper entry filled at {entry}{tp1_text}, and the remaining position closed at {exit}. Costs: {ec} of entry notional plus {xc} of each exit fill's notional (as fractions of the entry price base). {ask}",
        "Paper position ({sym}, {side}): plan entry {pe}, plan SL {psl}; filled at {entry}{tp1_text}; final exit {exit}. Using the simulator cost model ENTRY_COST = {ec}, EXIT_COST = {xc} applied to exit notional relative to entry, {ask_l}",
        "Compute the paper-trade outcome for {sym} {side}: entry fill {entry}{tp1_text}, last exit {exit}, plan entry {pe}, plan stop {psl}, entry cost {ec}, exit cost {xc} × (exit price / entry price) per closed fraction. {ask}",
        "{sym} {side} paper trade. Plan: entry {pe}, SL {psl}. Fills: entry {entry}{tp1_text}, exit {exit}. Cost model: {ec} at entry, {xc} on each exit weighted by exit/entry. {ask}",
        "Using Rupaiyya's paper_trade_simulator return rules ({ec} entry cost, {xc} exit cost on exit notional, TP1 closes half), evaluate a {side} {sym} trade: plan entry {pe}, plan stop {psl}, entry fill {entry}{tp1_text}, exit {exit}. {ask}",
    )

    def band_params(self):
        return {"pe": (0.01, 120000.0)}

    def sample(self, rng, split):
        pe = price(rng, split, 0.01, 120000.0)
        t = tick(pe)
        side = rng.choice(("LONG", "SHORT"))
        s = 1 if side == "LONG" else -1
        q = lambda x: Fraction(round(x / float(t))) * t  # noqa: E731
        sl = q(float(pe) * (1 - s * 0.006))
        entry = q(float(pe) * (1 + rng.uniform(-0.001, 0.001)))
        tp1 = q(float(pe) * (1 + s * 0.006)) if rng.random() < 0.45 else None
        exit_ = q(float(entry) * (1 + rng.choice((-1, 1)) * rng.uniform(0.0005, 0.013)))
        return {"sym": pick_symbol(rng, split), "side": side, "pe": pe, "psl": sl, "entry": entry, "tp1": tp1, "exit": exit_,
                "ask": rng.choice(("pct", "r"))}

    def fields(self, p):
        tp1 = f"; TP1 was hit and half the position closed at {fmt(p['tp1'])}" if p["tp1"] is not None else ""
        ask = ("What is the net return in percent (net × 100), to 4 decimals?" if p["ask"] == "pct"
               else "What is the realized R (net return divided by the planned risk |plan entry − plan stop| / plan entry), to 4 decimals?")
        return {"sym": p["sym"], "side": p["side"], "pe": fmt(p["pe"]), "psl": fmt(p["psl"]), "entry": fmt(p["entry"]),
                "exit": fmt(p["exit"]), "tp1_text": tp1, "ec": "0.00045", "xc": "0.00165", "ask": ask, "ask_l": ask[0].lower() + ask[1:]}

    def solve(self, p):
        r, pct, gross, cost, risk = returns_exact(p["side"], p["pe"], p["psl"], p["entry"], p["exit"], p["tp1"])
        s = "+" if p["side"] == "LONG" else "-"
        if p["tp1"] is not None:
            g = f"Gross = {s}[0.5 × ({fmt(p['tp1'])}/{fmt(p['entry'])} - 1) + 0.5 × ({fmt(p['exit'])}/{fmt(p['entry'])} - 1)] = {show(gross, maxp=10)}."
            c = f"Cost = 0.00045 + 0.00165 × (0.5 × {fmt(p['tp1'])}/{fmt(p['entry'])} + 0.5 × {fmt(p['exit'])}/{fmt(p['entry'])}) = {show(cost, maxp=10)}."
        else:
            g = f"Gross = {s}({fmt(p['exit'])}/{fmt(p['entry'])} - 1) = {show(gross, maxp=10)}."
            c = f"Cost = 0.00045 + 0.00165 × {fmt(p['exit'])}/{fmt(p['entry'])} = {show(cost, maxp=10)}."
        steps = [g, c, f"Net = {show(gross - cost, maxp=10)}."]
        if p["ask"] == "pct":
            v = pct
            steps.append(f"Net % = {show(v, maxp=8)} ≈ {fmt(v, 4)}.")
        else:
            v = r
            steps.append(f"Planned risk = |{fmt(p['pe'])} - {fmt(p['psl'])}| / {fmt(p['pe'])} = {show(risk, maxp=10)}; R = net / risk = {show(v, maxp=8)} ≈ {fmt(v, 4)}.")
        return Solution(fmt(v, 4), "decimal", steps, exact=exact_str(v), tolerance={"abs": "0.00005"},
                        unit="%" if p["ask"] == "pct" else "R", difficulty=3 + (p["tp1"] is not None),
                        signature=(p["side"], p["ask"], p["tp1"] is not None), alt_tol="1e-9")

    def accept(self, p, sol):
        return not near_tie(Fraction(sol.exact), 4, Fraction(1, 1000)) and p["exit"] > 0

    def alt(self, p):
        # float mirror of paper_trade_simulator.returns (unrounded), compared within float precision
        side = 1 if p["side"] == "LONG" else -1
        e, x = float(fmt(p["entry"])), float(fmt(p["exit"]))
        t = None if p["tp1"] is None else float(fmt(p["tp1"]))
        rem = 0.5 if t is not None else 1.0
        gross = side * ((1 - rem) * (t / e - 1) if t is not None else 0) + side * (rem * (x / e - 1))
        cost = 0.00045 + 0.00165 * (((1 - rem) * t / e if t is not None else 0) + rem * x / e)
        net = gross - cost
        risk = abs(float(fmt(p["pe"])) - float(fmt(p["psl"]))) / float(fmt(p["pe"]))
        return net / risk if p["ask"] == "r" else net * 100

    def xcheck_case(self, p):
        return {"kind": "returns", "plan": {"side": p["side"], "entry": float(fmt(p["pe"])), "sl": float(fmt(p["psl"]))},
                "entry": fmt(p["entry"]), "exit": fmt(p["exit"]), "tp1": None if p["tp1"] is None else fmt(p["tp1"])}


EXIT_LABELS = ("SL", "TP1", "TP2", "NONE")


def exit_exact(side, sl, tp1, tp2, px, has_tp1):
    s = 1 if side == "LONG" else -1
    if s * (px - sl) <= 0:
        return "SL"
    if s * (px - tp2) >= 0:
        return "TP2"
    if not has_tp1 and s * (px - tp1) >= 0:
        return "TP1"
    return "NONE"


def exit_float(side, sl, tp1, tp2, px, has_tp1):
    s = 1 if side == "LONG" else -1
    price_, f = float(fmt(px)), lambda x: float(fmt(x))  # noqa: E731
    if s * (price_ / f(sl) - 1) <= 0:
        return "SL"
    if s * (price_ / f(tp2) - 1) >= 0:
        return "TP2"
    if not has_tp1 and s * (price_ / f(tp1) - 1) >= 0:
        return "TP1"
    return "NONE"


class ScannerExitEvent(_Rupaiyya):
    name = "scanner.exit_event"
    provenance = SRC_PAPER
    templates = (
        "Rupaiyya paper simulator exit check for a {side} plan: SL {sl}, TP1 {tp1}, TP2 {tp2}. TP1 has {hit} been recorded. A fresh quote arrives at {px}. Which exit event fires: SL, TP1, TP2 or NONE?",
        "paper_trade_simulator.exit_event: {side}, plan sl {sl}, tp1 {tp1}, tp2 {tp2}; quote {px}; TP1 previously hit: {hit_yn}. Event (SL / TP1 / TP2 / NONE)?",
        "A {side} paper position (stop {sl}, targets {tp1} and {tp2}) receives a new price {px}. TP1 {hit_past}. Following the simulator's order of checks (stop first, then TP2, then TP1 if not yet hit), what event results? SL, TP1, TP2 or NONE.",
        "Exit classification: {side}, stop {sl}, TP1 {tp1}, TP2 {tp2}, tp1 already recorded = {hit_yn}, latest quote {px}. Answer SL, TP1, TP2 or NONE.",
        "Given a {side} plan with SL {sl}, TP1 {tp1}, TP2 {tp2} and a quote at {px} (TP1 {hit_past}), which paper exit event does Rupaiyya record? SL / TP1 / TP2 / NONE.",
    )

    def band_params(self):
        return {"entry": (0.01, 120000.0)}

    def sample(self, rng, split):
        e = price(rng, split, 0.01, 120000.0)
        t = tick(e)
        side = rng.choice(("LONG", "SHORT"))
        s = 1 if side == "LONG" else -1
        q = lambda x: Fraction(round(x / float(t))) * t  # noqa: E731
        sl, tp1, tp2 = q(float(e) * (1 - s * 0.006)), q(float(e) * (1 + s * 0.006)), q(float(e) * (1 + s * 0.012))
        target = rng.choice(("SL", "TP1", "TP2", "NONE", "NONE_TP1"))
        has = rng.random() < 0.4 if target not in ("TP1", "NONE_TP1") else target == "NONE_TP1"
        anchor = {"SL": sl, "TP2": tp2, "TP1": tp1, "NONE": e, "NONE_TP1": (tp1 + tp2) / 2}[target]
        if rng.random() < 0.15 and target in ("SL", "TP1", "TP2"):
            px = anchor
        else:
            px = q(float(anchor) * (1 + rng.uniform(-0.0015, 0.0015)))
        return {"side": side, "entry": e, "sl": sl, "tp1": tp1, "tp2": tp2, "px": max(px, t), "has": has}

    def fields(self, p):
        return {"side": p["side"], "sl": fmt(p["sl"]), "tp1": fmt(p["tp1"]), "tp2": fmt(p["tp2"]), "px": fmt(p["px"]),
                "hit": "already" if p["has"] else "not", "hit_yn": "yes" if p["has"] else "no",
                "hit_past": "was already hit" if p["has"] else "has not been hit"}

    def solve(self, p):
        ev = exit_exact(p["side"], p["sl"], p["tp1"], p["tp2"], p["px"], p["has"])
        long_ = p["side"] == "LONG"
        steps = [f"Stop check: price {fmt(p['px'])} {'≤' if long_ else '≥'} SL {fmt(p['sl'])}? {'yes' if ev == 'SL' else 'no'}."]
        if ev != "SL":
            steps.append(f"TP2 check: price {'≥' if long_ else '≤'} {fmt(p['tp2'])}? {'yes' if ev == 'TP2' else 'no'}.")
        if ev not in ("SL", "TP2"):
            if p["has"]:
                steps.append("TP1 already recorded, so it is not checked again.")
            else:
                steps.append(f"TP1 check: price {'≥' if long_ else '≤'} {fmt(p['tp1'])}? {'yes' if ev == 'TP1' else 'no'}.")
        steps.append(f"Event: {ev}.")
        return Solution(ev, "label", steps, labels=EXIT_LABELS, difficulty=2 + (ev == "NONE" and p["has"]) + (p["side"] == "SHORT"),
                        signature=(p["side"], ev, int(p["has"])))

    def accept(self, p, sol):
        return exit_exact(p["side"], p["sl"], p["tp1"], p["tp2"], p["px"], p["has"]) == exit_float(
            p["side"], p["sl"], p["tp1"], p["tp2"], p["px"], p["has"])

    def alt(self, p):
        return exit_float(p["side"], p["sl"], p["tp1"], p["tp2"], p["px"], p["has"])

    def xcheck_case(self, p):
        return {"kind": "exit_event", "plan": {"side": p["side"], "sl": float(fmt(p["sl"])), "tp1": float(fmt(p["tp1"])),
                "tp2": float(fmt(p["tp2"]))}, "price": fmt(p["px"]), "has_tp1": p["has"]}


def window_exact(rows, now_ms) -> bool:
    """Exact re-implementation of scanner_5m.closed_window validity (rows: [open, close, volume, taker, close_ms])."""
    if len(rows) < 24:
        return False
    expected = (now_ms // STEP - 1) * STEP
    closed = [r for r in rows if r[0] + STEP <= now_ms][-24:]
    if len(closed) != 24 or [r[0] for r in closed] != [expected - (23 - i) * STEP for i in range(24)]:
        return False
    for o, c, v, tb, cms in closed:
        if c <= 0 or not 0 <= tb <= v or cms != o + STEP - 1:
            return False
    return True


class ScannerWindowValidity(_Rupaiyya):
    """HELD OUT (test only): closed-window validity."""
    name = "scanner.window_validity"
    holdout = True
    templates = (
        "scanner_5m fetched {n} {sym} kline rows at now_ms = {now} (oldest first):\n{table}\nDoes closed_window accept this data (24 contiguous finalized bars ending at the last closed 5-minute bucket, positive closes, 0 ≤ taker buy ≤ volume, close_time = open_time + 299999)? Answer VALID or INVALID.",
        "Closed-window validation for {sym} at now_ms {now}:\n{table}\nApply Rupaiyya's closed_window rules (drop still-open bars, require exactly the 24 most recent closed buckets, check closes, taker volume and close timestamps). VALID or INVALID?",
    )

    def band_params(self):
        return {"close0": (0.01, 120000.0)}

    def sample(self, rng, split):
        close0 = price(rng, split, 0.01, 120000.0)
        closes, vols = _vol_bars(rng, close0, 10 ** rng.uniform(1, 5), 25)
        vols.append(Fraction(f"{float(vols[-1]) * rng.uniform(0.5, 1.5):.3f}"))
        now_ms, end_open = _clock(rng, split)
        defect = rng.choice(("none", "none", "open_bar", "gap", "stale", "taker", "close_ts", "short", "zero_close"))
        rows = []
        for i in range(25):
            o = end_open - (24 - i) * STEP
            tb = Fraction(f"{float(vols[i]) * rng.uniform(0.3, 0.7):.3f}")
            rows.append([o, closes[i], vols[i], tb, o + STEP - 1])
        rows = rows[1:]                                   # exactly the 24 closed bars
        if defect == "open_bar":                          # append the in-progress bar: dropped, still valid
            o = end_open + STEP
            rows.append([o, closes[-1], vols[-1], vols[-1] / 2, o + STEP - 1])
        elif defect == "gap":
            del rows[rng.randrange(1, 23)]
            o = end_open - 24 * STEP
            rows.insert(0, [o, closes[0], vols[0], Fraction(f"{float(vols[0]) / 3:.3f}"), o + STEP - 1])
        elif defect == "stale":
            rows = [[r[0] - STEP, r[1], r[2], r[3], r[4] - STEP] for r in rows]
        elif defect == "taker":
            k = rng.randrange(24)
            rows[k][3] = rows[k][2] + Fraction(1, 1000) * rng.randint(1, 900)
        elif defect == "close_ts":
            rows[rng.randrange(24)][4] += rng.choice((1, -1000, STEP))
        elif defect == "short":
            rows = rows[rng.randint(1, 4):]
        elif defect == "zero_close":
            rows[rng.randrange(24)][1] = Fraction(0)
        return {"sym": pick_symbol(rng, split), "close0": close0, "rows": rows, "now_ms": now_ms, "defect": defect}

    def fields(self, p):
        t = ["| open_time | close_time | close | volume | taker_buy_volume |", "|---|---|---|---|---|"]
        t += [f"| {o} | {cms} | {fmt(c)} | {fmt(v)} | {fmt(tb)} |" for o, c, v, tb, cms in p["rows"]]
        return {"sym": p["sym"], "now": p["now_ms"], "n": len(p["rows"]), "table": "\n".join(t)}

    def solve(self, p):
        ok = window_exact(p["rows"], p["now_ms"])
        exp = (p["now_ms"] // STEP - 1) * STEP
        steps = [f"Last closed bucket opens at ({p['now_ms']} // 300000 - 1) × 300000 = {exp}.",
                 f"Rows with open_time + 300000 ≤ now: {sum(1 for r in p['rows'] if r[0] + STEP <= p['now_ms'])}; keep the last 24."]
        why = {"none": "they are the 24 expected buckets and every row passes the value checks",
               "open_bar": "the in-progress bar is dropped and the remaining 24 are the expected buckets",
               "gap": "a bucket is missing, so the open times are not the 24 expected buckets",
               "stale": "the newest closed row is one bucket older than expected (stale data)",
               "taker": "a row has taker buy volume above total volume",
               "close_ts": "a row's close_time is not open_time + 299999",
               "short": "fewer than 24 closed rows are available",
               "zero_close": "a row has a non-positive close"}[p["defect"]]
        steps.append(f"Check: {why} → {'VALID' if ok else 'INVALID'}.")
        return Solution("VALID" if ok else "INVALID", "label", steps, labels=("VALID", "INVALID"), difficulty=4,
                        signature=(p["defect"],))

    def accept(self, p, sol):
        return (sol.answer == "VALID") == (p["defect"] in ("none", "open_bar"))

    def alt(self, p):
        # independent formulation: compare the set of closed bucket indices with the expected range
        b_now = p["now_ms"] // STEP
        closed = [r for r in p["rows"] if r[0] // STEP < b_now]
        last = closed[-24:]
        if len(p["rows"]) < 24 or len(last) < 24:
            return "INVALID"
        if [r[0] // STEP for r in last] != list(range(b_now - 24, b_now)) or any(r[0] % STEP for r in last):
            return "INVALID"
        bad = any(r[1] <= 0 or r[3] < 0 or r[3] > r[2] or r[4] - r[0] != STEP - 1 for r in last)
        return "INVALID" if bad else "VALID"

    def xcheck_case(self, p):
        raw = [[o, fmt(c), fmt(c), fmt(c), fmt(c), fmt(v), cms, "0", 1, fmt(tb), "0", "0"] for o, c, v, tb, cms in p["rows"]]
        return {"kind": "closed_window", "raw": raw, "now_ms": p["now_ms"]}


class Scanner(Family):
    name = "scanner"
    description = "Rupaiyya scanner_5m decisions, levels and closed-window rules; paper-simulator returns and exit events."
    variants = (ScannerDecision(), ScannerLevels(), ScannerPaperReturn(), ScannerExitEvent(), ScannerWindowValidity())


def xcheck_expected(item_meta: Dict[str, Any], answer: str, result: Dict[str, Any]) -> bool:
    """Does the actual-Rupaiyya result agree with the item's gold answer?"""
    v = item_meta["variant"]
    if v == "scanner.decision":
        return result["decisions"].get("XCHKUSDT") == answer and result["signal_writes"] == 0
    if v == "scanner.window_validity":
        return result["valid"] == (answer == "VALID")
    if v == "scanner.exit_event":
        return (result["event"] or "none").upper() == answer
    if v == "scanner.levels":
        import json
        gold = json.loads(answer)
        return all(Fraction(repr(result[k])) == Fraction(str(gold[k])) for k in ("sl", "tp1", "tp2"))
    if v == "scanner.paper_return":
        got = result["net_pct"] if item_meta["params"]["ask"] == "pct" else result["r"]
        return abs(Fraction(repr(got)) - Fraction(item_meta["exact"])) <= Fraction(1, 10 ** 7)
    raise KeyError(v)
