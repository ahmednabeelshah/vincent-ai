"""Shared types for the verified generators.

A generator is a pure function ``fn(rng, level) -> dict`` that returns a *draft* record with keys
``prompt``, ``response``, ``spec`` (everything an independent checker needs), ``task`` (sub-family),
``template`` (template id, used for diversity accounting), optional ``lang`` and ``difficulty``.
Generators are deterministic given ``rng``; the factory derives ``rng`` from a seed string that is stored
in the record's provenance, so every record can be regenerated bit-identically.

Correctness contract: the answer is correct *by construction* (problems are built backwards from a chosen
solution, using exact ``Fraction`` arithmetic where numbers are involved), and every record is then re-checked
by a checker in :mod:`vincent.datafactory.generators.checks` that does NOT import any generator module
(enforced by a test), so a bug in a generator cannot be silently mirrored by its checker.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Callable, Dict, List, Sequence, TypeVar

T = TypeVar("T")

SYNTHETIC_SOURCE = "synthetic:vincent-generators"


@dataclass(frozen=True)
class Generator:
    """A registered generator: ``name`` is ``<domain>.<family>``; ``check`` names the independent checker."""

    name: str
    version: str
    domain: str
    check: str
    fn: Callable[[random.Random, int], Dict[str, Any]]
    source: str = SYNTHETIC_SOURCE
    description: str = ""

    def __call__(self, rng: random.Random, level: int) -> Dict[str, Any]:
        return self.fn(rng, level)


def fmt_num(x: Fraction | int | float) -> str:
    """Canonical exact rendering: integers as ints, terminating decimals as decimals, else ``p/q``."""
    f = Fraction(x)
    if f.denominator == 1:
        return str(f.numerator)
    d = f.denominator
    twos = fives = 0
    while d % 2 == 0:
        d //= 2
        twos += 1
    while d % 5 == 0:
        d //= 5
        fives += 1
    if d == 1:
        places = max(twos, fives)
        s = f"{float(f):.{places}f}" if places <= 12 else f"{f.numerator}/{f.denominator}"
        if "." in s:
            s = s.rstrip("0").rstrip(".")
        # guard against float rounding: re-check exactness
        if Fraction(s) == f:
            return s
    return f"{f.numerator}/{f.denominator}"


def is_terminating(f: Fraction, max_places: int = 6) -> bool:
    d = Fraction(f).denominator
    for p in (2, 5):
        while d % p == 0:
            d //= p
    if d != 1:
        return False
    s = fmt_num(f)
    return "/" not in s and (("." not in s) or len(s.split(".")[1]) <= max_places)


def pick(rng: random.Random, xs: Sequence[T]) -> T:
    return xs[rng.randrange(len(xs))]


def sample(rng: random.Random, xs: Sequence[T], k: int) -> List[T]:
    return rng.sample(list(xs), k)


def boxed(final_label: str, gold: str) -> str:
    return f"{final_label}: \\boxed{{{gold}}}"


NAMES = ["Amira", "Bilal", "Chen", "Dana", "Elif", "Farid", "Greta", "Hiro", "Ines", "Jonas", "Kofi", "Lena", "Mateo",
         "Nadia", "Omar", "Priya", "Quinn", "Rosa", "Samir", "Tara", "Umar", "Vera", "Wen", "Ximena", "Yusuf", "Zara",
         "Aiko", "Bruno", "Celine", "Dmitri", "Esme", "Femi", "Gul", "Hana", "Ivan", "Jae", "Kiran", "Luca", "Maya", "Nils"]


def pseudo_word(rng: random.Random, syll: int = 2) -> str:
    """Pronounceable invented word (combinatorial: ~10^4 per 2 syllables) for entity names."""
    on = ["b", "d", "f", "g", "k", "l", "m", "n", "p", "r", "s", "t", "v", "z", "br", "dr", "kl", "st", "tr", "sh", "th"]
    nu = ["a", "e", "i", "o", "u", "ai", "ei", "ou"]
    co = ["", "", "n", "r", "l", "s", "x", "m"]
    return "".join(pick(rng, on) + pick(rng, nu) + pick(rng, co) for _ in range(syll)).capitalize()
