"""Shared sampling helpers for the trading task families (symbols, sides, money formatting)."""
from __future__ import annotations

from fractions import Fraction
from typing import Any

from .core import F, fmt, show

# Disjoint ticker pools per split (names only; no market data).
SYMBOLS = {
    "train": ("BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT", "DOGEUSDT", "ADAUSDT", "AVAXUSDT", "LINKUSDT",
              "DOTUSDT", "LTCUSDT", "TRXUSDT", "ATOMUSDT", "NEARUSDT", "APTUSDT", "ARBUSDT", "OPUSDT", "INJUSDT"),
    "validation": ("SUIUSDT", "SEIUSDT", "TIAUSDT", "FILUSDT", "ETCUSDT"),
    "test": ("AAVEUSDT", "UNIUSDT", "XLMUSDT", "ALGOUSDT", "RUNEUSDT"),
}

SIDE_WORD = {1: "long", -1: "short"}


def base(sym: str) -> str:
    return sym[:-4]


def usdt(x: Fraction) -> str:
    return fmt(x, 2)


def side_name(s: int) -> str:
    return SIDE_WORD[s]


def sgn_word(x: Fraction, pos: str = "receives", neg: str = "pays") -> str:
    return pos if x > 0 else neg if x < 0 else "neither pays nor receives"


def pct(x: Any) -> str:
    return show(F(x))


def pick_symbol(rng, split: str) -> str:
    return rng.choice(SYMBOLS[split])


PRICE_RANGE = (0.05, 120000.0)


def price_places(x: float) -> int:
    return 2 if x >= 1000 else 3 if x >= 10 else 4 if x >= 1 else 5


def price(rng, split: str, lo: float = PRICE_RANGE[0], hi: float = PRICE_RANGE[1]) -> Fraction:
    """A split-banded price quantized to a magnitude-dependent tick (2..5 decimals)."""
    from .core import band_index, banded
    for _ in range(200):
        v = banded(rng, split, lo, hi, 6)
        q = Fraction(f"{float(v):.{price_places(float(v))}f}")
        if q > 0 and band_index(q, lo, hi) == band_index(v, lo, hi):
            return q
    raise RuntimeError("price sampling failed")


def tick(p: Fraction) -> Fraction:
    return Fraction(1, 10 ** price_places(float(p)))


def qty_for(rng, px: Fraction, lo_notional: float = 500.0, hi_notional: float = 400000.0) -> Fraction:
    """A quantity with 3 significant digits whose notional is roughly log-uniform in [lo, hi]."""
    import math
    notional = 10 ** rng.uniform(math.log10(lo_notional), math.log10(hi_notional))
    q = notional / float(px)
    e = math.floor(math.log10(q)) - 2
    step = Fraction(10) ** e
    v = Fraction(round(q / float(step))) * step
    return v if v > 0 else step


def move(rng, px: Fraction, lo_pct: float, hi_pct: float, sign: int) -> Fraction:
    """px moved by a random percentage in [lo, hi] in direction ``sign``, on the price tick."""
    pct_ = rng.uniform(lo_pct, hi_pct) / 100
    t = tick(px)
    out = Fraction(round(float(px) * (1 + sign * pct_) / float(t))) * t
    if out == px:
        out = px + sign * t
    return out
