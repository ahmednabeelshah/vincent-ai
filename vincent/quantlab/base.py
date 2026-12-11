"""Shared machinery for the quantlab generator families.

Reuses the answer contract of :mod:`vincent.quant.tasks.core` (``Item``, ``Solution``, ``Variant``, ``Family``,
``check``, exact ``Fraction`` arithmetic, split-disjoint log bands) and adds:

* high-precision transcendental helpers (``fexp``, ``fln``, ``fsqrt``, ``fphi``, ``finv_phi``) computed with
  :mod:`decimal` at 70 significant digits and returned as ``Fraction``; every variant using them has a float-based
  independent solver and an ``alt_tol`` agreement bound;
* :func:`numsol` -- one place deciding exact vs. rounded answers and their tolerance;
* :class:`QLVariant` -- adds hard-negative hooks (``neg``), counterfactual keys (``cf_keys``) and a ``valid`` filter;
* :class:`QLFamily` -- quantlab id prefix, own instruction suffixes per split, provenance ``vincent.quantlab.*`` and
  ``generate_full`` returning the parameters and the solution alongside the item (for derived items).
"""
from __future__ import annotations

import hashlib
import math
import random
from decimal import Decimal, localcontext
from fractions import Fraction
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..quant.tasks.core import (Family, Item, Solution, SolverMismatch, Variant, _jsonable, agree, band_split, banded,
                                check, exact_str, fmt, near_tie, reference_text, show, terminates)

VERSION = "quantlab-v1"
PREC = 70
SPLIT_NAMES = {"train": "train", "validation": "validation", "test": "test_ood"}

INSTRUCTIONS = {
    "train": (
        "Show your working step by step, then give the result on a final line `ANSWER: <value>`.",
        "Lay out the calculation in short numbered steps and close with the line `ANSWER: <value>`.",
        "Work it through briefly; the last line of your reply must be `ANSWER: <value>`.",
        "Explain each step concisely and finish with exactly one line `ANSWER: <value>`.",
    ),
    "validation": ("Give a compact derivation and end with a single line `ANSWER: <value>`.",),
    "test": ("Briefly justify the computation, then write one final line `ANSWER: <value>`.",),
}
LABEL_HINT = "Use exactly one of the allowed labels as <value>."
ABSTAIN_HINT = ("If the inputs are missing or contradictory so that no unique answer exists, reply with "
                "`ANSWER: INSUFFICIENT`.")
ABSTAIN_LABEL = "INSUFFICIENT"


# ------------------------------------------------------------------ high precision helpers
def D(x: Any) -> Decimal:
    x = Fraction(x) if not isinstance(x, Fraction) else x
    with localcontext() as c:
        c.prec = PREC
        return Decimal(x.numerator) / Decimal(x.denominator)


def _ctx(fn):
    def wrap(*a):
        with localcontext() as c:
            c.prec = PREC
            return fn(*a)
    return wrap


@_ctx
def fexp(x: Fraction) -> Fraction:
    return Fraction(D(x).exp())


@_ctx
def fln(x: Fraction) -> Fraction:
    if x <= 0:
        raise ValueError("log of non-positive")
    return Fraction(D(x).ln())


@_ctx
def fsqrt(x: Fraction) -> Fraction:
    if x < 0:
        raise ValueError("sqrt of negative")
    return Fraction(D(x).sqrt())


def fpow(x: Fraction, y: Fraction) -> Fraction:
    """x ** y for x > 0 and rational y (exact when y is an integer)."""
    if Fraction(y).denominator == 1:
        return Fraction(x) ** int(y)
    return fexp(Fraction(y) * fln(Fraction(x)))


_PI: Optional[Fraction] = None


def _atan_inv(n: int) -> Decimal:
    x = Decimal(1) / n
    x2, term, s, k = x * x, x, x, 1
    while True:
        term *= -x2
        t = term / (2 * k + 1)
        if abs(t) < Decimal(10) ** (-(PREC + 5)):
            return s
        s += t
        k += 1


def fpi() -> Fraction:
    global _PI
    if _PI is None:
        with localcontext() as c:
            c.prec = PREC + 10
            _PI = Fraction(16 * _atan_inv(5) - 4 * _atan_inv(239))
    return _PI


@_ctx
def ferf(x: Fraction) -> Fraction:
    """erf by its Maclaurin series (|x| <= 6 is plenty for the parameter ranges used)."""
    if abs(x) > 6:
        return Fraction(1 if x > 0 else -1)
    with localcontext() as c:
        c.prec = PREC + 30
        z = D(x)
        z2, term, s, n = z * z, z, z, 0
        while True:
            n += 1
            term *= -z2 / n
            t = term / (2 * n + 1)
            s += t
            if abs(t) < Decimal(10) ** (-(PREC + 10)):
                break
        pi = D(fpi())
        return Fraction(2 * s / pi.sqrt())


def fphi(x: Fraction) -> Fraction:
    """Standard normal CDF."""
    return (1 + ferf(Fraction(x) / fsqrt(Fraction(2)))) / 2


def fnpdf(x: Fraction) -> Fraction:
    return fexp(-Fraction(x) ** 2 / 2) / fsqrt(2 * fpi())


def finv_phi(p: Fraction, iters: int = 120) -> Fraction:
    """Inverse standard normal CDF by bisection on :func:`fphi` (monotone), to ~1e-30."""
    if not 0 < p < 1:
        raise ValueError("p outside (0, 1)")
    lo, hi = Fraction(-12), Fraction(12)
    for _ in range(iters):
        mid = (lo + hi) / 2
        if fphi(mid) < p:
            lo = mid
        else:
            hi = mid
        if hi - lo < Fraction(1, 10 ** 32):
            break
    return (lo + hi) / 2


def r30(x: Fraction) -> str:
    """30-decimal string of an (approximated) exact value, for ``meta.exact``."""
    return fmt(Fraction(x), 30)


def dec_places(x: Fraction) -> int:
    x = Fraction(x)
    if not terminates(x):
        return 99
    p = 0
    while (x * 10 ** p).denominator != 1:
        p += 1
    return p


def q(x: Any) -> Fraction:
    """Exact Fraction from a decimal string / int / Fraction (never from a float)."""
    if isinstance(x, Fraction):
        return x
    if isinstance(x, float):
        raise TypeError("float is not exact")
    return Fraction(str(x)) if not isinstance(x, int) else Fraction(x)


def qf(x: float, places: int) -> Fraction:
    """Quantize a sampled float to ``places`` decimals (sampling only; all solving is exact)."""
    return Fraction(f"{x:.{places}f}")


def fl(xs: Sequence[Fraction], places: Optional[int] = None) -> str:
    return ", ".join(fmt(x, places) if places is not None else fmt(x) for x in xs)


def numsol(value: Fraction, places: int, steps: List[str], *, unit: Optional[str] = None, difficulty: int = 2,
           signature: Tuple = (), irrational: bool = False, alt_tol: Optional[str] = None,
           confusions: Optional[Dict[str, List[str]]] = None) -> Solution:
    """Exact answer when the value terminates within ``places`` decimals, otherwise rounded to ``places`` with an
    absolute tolerance of half a unit in the last place, measured against the 30-digit exact value."""
    value = Fraction(value)
    steps = list(steps)
    if not irrational and dec_places(value) <= places:
        ans = fmt(value)
        kind = "int" if value.denominator == 1 and places == 0 else "decimal"
        return Solution(ans, kind, steps, unit=unit, difficulty=difficulty, signature=signature,
                        confusions=confusions or {}, alt_tol=alt_tol)
    ans = fmt(value, places)
    steps.append(f"Rounded to {places} decimal{'s' if places != 1 else ''}: {ans}.")
    tol = fmt(Fraction(1, 2 * 10 ** places))
    return Solution(ans, "decimal", steps, exact=r30(value) if irrational else exact_str(value),
                    tolerance={"abs": tol}, unit=unit, difficulty=difficulty, signature=signature,
                    confusions=confusions or {}, alt_tol=alt_tol or ("1e-9" if irrational else None))


def labelsol(answer: str, labels: Sequence[str], steps: List[str], *, opposites: Optional[Dict[str, str]] = None,
             difficulty: int = 2, signature: Tuple = ()) -> Solution:
    return Solution(answer, "label", list(steps), labels=list(labels), opposites=opposites, difficulty=difficulty,
                    signature=signature)


def split_int(rng: random.Random, split: str, ranges: Dict[str, Tuple[int, int]]) -> int:
    """Integer from a split-specific (disjoint) inclusive range; ``test`` ranges are usually extrapolative."""
    lo, hi = ranges[split]
    return rng.randint(lo, hi)


def banded_int(rng: random.Random, split: str, lo: float, hi: float) -> Fraction:
    """An integer-valued draw that stays inside a ``split``-owned log band of [lo, hi)."""
    for _ in range(1000):
        v = Fraction(round(float(banded(rng, split, lo, hi, 3))))
        if band_split(v, lo, hi) == split:
            return v
    raise RuntimeError("could not sample a banded integer")


def split_of_int(v: int, ranges: Dict[str, Tuple[int, int]]) -> Optional[str]:
    for s, (lo, hi) in ranges.items():
        if lo <= v <= hi:
            return s
    return None


SYMBOLS = {   # disjoint per split (names only); the test pool is also disjoint from the existing task library's
    "train": ("BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT", "DOGEUSDT", "ADAUSDT", "AVAXUSDT", "LINKUSDT",
              "DOTUSDT", "LTCUSDT", "TRXUSDT", "ATOMUSDT", "NEARUSDT"),
    "validation": ("APTUSDT", "ARBUSDT", "OPUSDT", "INJUSDT"),
    "test": ("HBARUSDT", "ICPUSDT", "VETUSDT", "GRTUSDT", "SANDUSDT"),
}


def pick_symbol(rng: random.Random, split: str) -> str:
    return rng.choice(SYMBOLS[split])


# ------------------------------------------------------------------ variants and families
class QLVariant(Variant):
    """A quantlab sub-family. Besides ``sample/solve/alt/fields/templates`` a variant may define:

    * ``neg(p, sol)`` -> {error_type: value or (value, planted_step_text)} wrong-formula answers (hard negatives);
    * ``cf_keys`` -- scalar parameters that a counterfactual may change;
    * ``valid(p)`` -- parameter constraints re-checked after a counterfactual perturbation.
    """
    cf_keys: Tuple[str, ...] = ()
    nonneg = False                # answer can never be negative: a generic sign-flip negative is implausible
    alt_kind = "float"            # how ``alt`` is computed: "float", "exact-other", "brute", "dp", ...

    def neg(self, p: Dict[str, Any], sol: Solution) -> Dict[str, Any]:
        return {}

    def valid(self, p: Dict[str, Any]) -> bool:
        return True


class QLFamily(Family):
    name = "ql_base"
    description = ""

    def generate_full(self, rng: random.Random, split: str, variant: Optional[str] = None,
                      tid: Optional[int] = None) -> Tuple[Item, QLVariant, Dict[str, Any], Solution]:
        pool = self.variants_for(split)
        if variant is not None:
            v = self.variant(variant)
            if v not in pool:
                raise ValueError(f"{variant} is held out of split {split}")
        else:
            v = rng.choices(pool, weights=[x.weight for x in pool])[0]
        for _ in range(300):
            p = v.sample(rng, split)
            if not v.valid(p):
                continue
            sol = v.solve(p)
            if not v.accept(p, sol):
                continue
            alt = v.alt(p)
            if not agree(sol, alt):
                raise SolverMismatch(f"{v.name}: primary {sol.exact or sol.answer} != independent {alt} for {p}")
            return self.make_item(v, p, sol, rng, split, tid=tid), v, p, sol
        raise RuntimeError(f"{v.name}: could not sample an acceptable instance")

    def generate(self, rng, split: str, variant: Optional[str] = None) -> Item:
        return self.generate_full(rng, split, variant)[0]

    def body(self, v: QLVariant, p: Dict[str, Any], tid: int) -> str:
        return v.templates[tid].format(**v.fields(p)).strip()

    def instruction(self, rng: random.Random, split: str, sol: Solution) -> str:
        instr = rng.choice(INSTRUCTIONS[split])
        if sol.kind == "label":
            instr += f" Allowed labels: {', '.join(sol.labels)}. " + LABEL_HINT
        return instr

    def make_item(self, v: QLVariant, p: Dict[str, Any], sol: Solution, rng: random.Random, split: str,
                  tid: Optional[int] = None, body: Optional[str] = None, kind: str = "base",
                  steps: Optional[List[str]] = None, extra_meta: Optional[Dict[str, Any]] = None) -> Item:
        if tid is None:
            tid, _ = rng.choice(v.templates_for(split))
        body = body if body is not None else self.body(v, p, tid)
        prompt = body + "\n\n" + self.instruction(rng, split, sol)
        meta = {"family": self.name, "variant": v.name, "template": tid, "holdout_variant": v.holdout,
                "kind": kind, "params": _jsonable({k: val for k, val in p.items() if not k.startswith("_")}),
                "difficulty": int(max(1, min(5, sol.difficulty))),
                "signature": [v.name, tid] + [str(s) for s in sol.signature],
                "unit": sol.unit, "exact": sol.exact, "labels": list(sol.labels) if sol.labels else None,
                "opposites": sol.opposites, "confusions": sol.confusions or None,
                "source": {"kind": "synthetic", "generator": f"vincent.quantlab.{self.name}", "version": VERSION,
                           "alt_kind": v.alt_kind},
                "band_params": {k: [lo, hi] for k, (lo, hi) in v.band_params().items() if k in p}}
        meta.update(extra_meta or {})
        meta = {k: val for k, val in meta.items() if val is not None}
        h = hashlib.sha256((v.name + "|" + kind + "\n" + prompt).encode()).hexdigest()[:12]
        item = Item(id=f"ql1-{split[:2]}-{kind}-{v.name}-{h}", family=self.name, split=split, prompt=prompt,
                    answer=sol.answer, answer_kind=sol.kind, tolerance=sol.tolerance, meta=meta,
                    reference=reference_text(steps if steps is not None else sol.steps, sol.answer))
        verdict = check(item, item.reference)
        if not verdict.correct:
            raise SolverMismatch(f"{v.name}: reference fails its own checker: {verdict}")
        return item


__all__ = ["ABSTAIN_HINT", "ABSTAIN_LABEL", "D", "INSTRUCTIONS", "Item", "LABEL_HINT", "PREC", "QLFamily",
           "QLVariant", "SPLIT_NAMES", "SYMBOLS", "Solution", "VERSION", "agree", "band_split", "banded", "banded_int", "check",
           "dec_places", "exact_str", "fexp", "finv_phi", "fl", "fln", "fmt", "fnpdf", "fphi", "fpi", "fpow",
           "fsqrt", "labelsol", "math", "near_tie", "numsol", "pick_symbol", "q", "qf", "r30", "show", "split_int",
           "split_of_int"]
