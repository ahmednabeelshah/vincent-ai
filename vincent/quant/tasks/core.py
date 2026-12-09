"""Trading task contract: ``Item``, ``Verdict``, ``Variant`` / ``Family`` and the single reply checker.

Answer contract (what a model must emit)
---------------------------------------
* Optional reasoning, then a final line ``ANSWER: <value>``. Only the text after the reasoning is graded.
* Qwen3 reasoning markup: balanced ``<think>...</think>`` blocks are removed. A single orphan ``</think>`` (the
  opening tag lives in the chat template's generation prompt) ends the reasoning: everything before it is ignored.
  An unterminated ``<think>`` or more than one orphan ``</think>`` is malformed (``format``). The V5 reply
  ``"-4066\\n</think>\\n\\n-4066"`` therefore grades the tail ``"-4066"``, which has no ``ANSWER:`` line: ``format``.
* Several ``ANSWER:`` lines are allowed only if they all parse to the same value; distinct values are a hedge
  (``format``). A single line holding two values ("5 or 6") does not parse (``format``).

Comparison is exact on rationals (``fractions.Fraction``; decimals are exact rationals, no float). An item may
carry an explicit tolerance ``{"abs": "0.005"}`` / ``{"rel": "..."}`` measured against the *unrounded* exact value
in ``meta["exact"]``; it is used only where it is economically meaningful (a USDT amount "to the cent", a ratio
"to 2 decimals" of an irrational quantity). Everything else is exact.

Error classes: ``correct``, ``format``, ``sign_error`` (negated value / flipped LONG-SHORT), ``magnitude_error``
(off by a factor 10^k, with or without a sign flip), ``rounding`` (within one unit of the last stated digit, or a
coarser rounding of the exact value), ``unit_error`` (a different unit suffix, bps/% /fraction confusion by
100/10000, or a solver-listed unit confusion such as a per-interval rate reported as annual), ``abstain``
(an abstention word where a value was expected), ``wrong_value`` (anything else).
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass, field
from decimal import Decimal
from fractions import Fraction
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

SPLITS = ("train", "validation", "test")
ANSWER_KINDS = ("int", "decimal", "fraction", "label", "json")
ERROR_CLASSES = ("correct", "format", "sign_error", "magnitude_error", "rounding", "wrong_value", "unit_error", "abstain")
MAX_REPLY_CHARS = 20000
VERSION = "quant-tasks-v1"

ABSTAIN_WORDS = frozenset({
    "ABSTAIN", "UNKNOWN", "CANNOT_DETERMINE", "CANNOT_BE_DETERMINED", "INSUFFICIENT_DATA", "INSUFFICIENT_INFORMATION",
    "INSUFFICIENT_SAMPLE", "NOT_ENOUGH_DATA", "N/A", "NA", "UNDETERMINED", "I_DON'T_KNOW", "DON'T_KNOW"})

UNIT_ALIASES: Dict[str, frozenset] = {
    "USDT": frozenset({"usdt", "usd", "dollars", "tether"}),
    "bps": frozenset({"bps", "bp", "basis points", "basis point"}),
    "%": frozenset({"%", "percent", "pct", "per cent"}),
    "units": frozenset({"units", "unit", "contracts", "contract", "coins", "coin", "lots"}),
    "x": frozenset({"x", "times"}),
    "R": frozenset({"r"}),
}
KNOWN_UNITS = frozenset().union(*UNIT_ALIASES.values())
RATE_UNITS = frozenset({"bps", "%", "fraction"})


# ------------------------------------------------------------------ data classes
@dataclass(frozen=True)
class Verdict:
    correct: bool
    extracted: Optional[str]
    error_class: str
    detail: str = ""


@dataclass(frozen=True)
class Item:
    id: str
    family: str
    split: str
    prompt: str
    answer: str                       # canonical answer string
    answer_kind: str                  # int | decimal | fraction | label | json
    tolerance: Optional[Dict[str, str]] = None   # None = exact; {"abs": d} / {"rel": d} vs meta["exact"]
    meta: Dict[str, Any] = field(default_factory=dict)
    reference: str = ""               # solver-generated working ending with the ANSWER line

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Item":
        return cls(**{k: d[k] for k in ("id", "family", "split", "prompt", "answer", "answer_kind")},
                   tolerance=d.get("tolerance"), meta=d.get("meta", {}), reference=d.get("reference", ""))


@dataclass
class Solution:
    """What a variant's solver returns for one parameter set."""
    answer: str
    kind: str
    steps: List[str]
    exact: Optional[str] = None            # unrounded exact value (Fraction / long Decimal string)
    tolerance: Optional[Dict[str, str]] = None
    unit: Optional[str] = None
    labels: Optional[Sequence[str]] = None
    opposites: Optional[Dict[str, str]] = None
    confusions: Dict[str, List[str]] = field(default_factory=dict)
    json_sets: bool = False                # json list answers compare as sets
    difficulty: int = 2
    signature: Tuple = ()
    alt_tol: Optional[str] = None          # relative tolerance for primary vs independent solver (sqrt only)


# ------------------------------------------------------------------ number helpers
def F(x: Any) -> Fraction:
    if isinstance(x, Fraction):
        return x
    if isinstance(x, float):
        raise TypeError("floats are not exact; pass a string")
    return Fraction(str(x)) if not isinstance(x, int) else Fraction(x)


def round_half_up(x: Fraction, places: int) -> Fraction:
    s = -1 if x < 0 else 1
    scaled = abs(x) * 10 ** places
    return s * Fraction(math.floor(scaled + Fraction(1, 2)), 10 ** places)


def floor_to(x: Fraction, step: Fraction) -> Fraction:
    return math.floor(x / step) * step


def fmt(x: Fraction, places: Optional[int] = None) -> str:
    """Exact decimal string. With ``places``: rounded half-up to fixed places. Without: x must terminate."""
    x = F(x)
    if places is not None:
        r = round_half_up(x, places)
        sign = "-" if r < 0 else ""
        n = abs(r) * 10 ** places
        assert n.denominator == 1
        n = int(n)
        if places == 0:
            return f"{sign}{n}"
        whole, frac = divmod(n, 10 ** places)
        return f"{sign}{whole}.{frac:0{places}d}"
    if not terminates(x):
        raise ValueError(f"{x} is not a terminating decimal")
    p = 0
    while (x * 10 ** p).denominator != 1:
        p += 1
    return fmt(x, p)


def terminates(x: Fraction) -> bool:
    d = x.denominator
    for f in (2, 5):
        while d % f == 0:
            d //= f
    return d == 1


def show(x: Any, places: Optional[int] = None, maxp: int = 8) -> str:
    """Human display for traces: exact if it terminates within ``maxp`` places, else rounded with an ``≈``."""
    x = F(x) if not isinstance(x, Decimal) else Fraction(x)
    if places is not None:
        return fmt(x, places)
    if terminates(x):
        s = fmt(x)
        if "." not in s or len(s.split(".")[1]) <= maxp:
            return s
    return fmt(x, maxp).rstrip("0").rstrip(".") + "…"


def near_tie(x: Fraction, places: int, eps: Fraction = Fraction(1, 10 ** 9)) -> bool:
    """True if x is within eps (in units of the last place) of a rounding midpoint -> ambiguous rounding."""
    scaled = abs(F(x)) * 10 ** places
    frac = scaled - math.floor(scaled)
    return abs(frac - Fraction(1, 2)) < eps


def dec_sqrt(x: Fraction, digits: int = 50) -> Fraction:
    """sqrt to ``digits`` significant digits as a Fraction (via integer sqrt, exact floor)."""
    if x < 0:
        raise ValueError("negative")
    scale = 10 ** (2 * digits)
    n = x.numerator * scale // x.denominator
    return Fraction(math.isqrt(n), 10 ** digits)


# ------------------------------------------------------------------ reply parsing
_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.S | re.I)
_ANSWER_LINE = re.compile(r"^[ \t>*_`#-]*ANSWER[ \t]*[:=][ \t]*(.*?)[ \t]*$", re.M)
_NUMBER = re.compile(
    r"^(?P<cur>\$)?\s*(?P<num>[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|[+-]?\.\d+)(?:[eE](?P<exp>[+-]?\d{1,3}))?"
    r"(?:\s*/\s*(?P<den>[+-]?\d+))?\s*(?P<unit>[A-Za-z%$][A-Za-z% ]{0,20})?$")


def final_segment(reply: str) -> Tuple[Optional[str], str]:
    """Graded tail of a reply with Qwen3 reasoning removed, or (None, reason) if the markup is malformed."""
    if not isinstance(reply, str):
        return None, "reply is not text"
    text = reply[:MAX_REPLY_CHARS]
    text = _THINK_BLOCK.sub("", text)
    if re.search(r"<think>", text, re.I):
        return None, "unterminated <think> block"
    closes = len(re.findall(r"</think>", text, re.I))
    if closes > 1:
        return None, "several orphan </think> tags"
    if closes == 1:
        text = re.split(r"</think>", text, flags=re.I)[1]
    return text, ""


def answer_lines(text: str) -> List[str]:
    out = []
    for m in _ANSWER_LINE.finditer(text or ""):
        v = m.group(1).strip()
        v = re.sub(r"^\*\*|\*\*$", "", v).strip()
        v = v.strip("`").strip()
        if v.endswith("."):
            v = v[:-1].rstrip()
        out.append(v)
    return out


def parse_number(s: str) -> Tuple[Fraction, int, Optional[str]]:
    """(value, decimals shown, unit suffix or None). Raises ValueError for anything that is not ONE number."""
    s = s.replace("−", "-").replace(" ", "").strip()
    m = _NUMBER.match(s)
    if not m:
        raise ValueError("not a single number")
    num = m.group("num").replace(",", "")
    places = len(num.split(".")[1]) if "." in num else 0
    v = Fraction(num)
    if m.group("exp"):
        e = int(m.group("exp"))
        v *= Fraction(10) ** e
        places = max(0, places - e)
    if m.group("den"):
        den = int(m.group("den"))
        if den == 0:
            raise ValueError("zero denominator")
        v /= den
        places = 0
    unit = m.group("unit")
    if m.group("cur"):
        if unit and unit.strip().lower() not in UNIT_ALIASES["USDT"]:
            raise ValueError("currency symbol with another unit")
        unit = unit or "usd"
    return v, places, (unit.strip().lower() if unit else None)


def norm_label(s: str) -> str:
    return re.sub(r"[\s\-]+", "_", s.strip().strip("\"'").upper())


def _to_exact(obj: Any) -> Any:
    if isinstance(obj, bool) or obj is None:
        return obj
    if isinstance(obj, (int, Decimal)):
        return Fraction(obj)
    if isinstance(obj, dict):
        return {str(k): _to_exact(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_exact(v) for v in obj]
    return obj


def parse_json_answer(s: str, as_set: bool) -> Any:
    obj = _to_exact(json.loads(s, parse_float=Decimal))
    if as_set:
        if not isinstance(obj, list) or not all(isinstance(x, str) for x in obj):
            raise ValueError("expected a JSON list of strings")
        if len(set(obj)) != len(obj):
            raise ValueError("duplicate list entries")
        return tuple(sorted(obj))
    return obj


def _key(obj: Any) -> str:
    return json.dumps(obj, default=str, sort_keys=True)


# ------------------------------------------------------------------ checking
def _close(a: Fraction, b: Fraction, tol: Optional[Dict[str, str]]) -> bool:
    if not tol:
        return a == b
    if "abs" in tol:
        return abs(a - b) <= F(tol["abs"])
    if "rel" in tol:
        return abs(a - b) <= F(tol["rel"]) * abs(b)
    raise ValueError(f"unknown tolerance {tol}")


def _classify_number(item: Item, v: Fraction, places: int) -> Tuple[str, str]:
    gold = F(item.answer)
    exact = F(item.meta["exact"]) if item.meta.get("exact") is not None else gold
    tol = item.tolerance
    unit = item.meta.get("unit")
    for cls, values in (item.meta.get("confusions") or {}).items():
        for c in values:
            if _close(v, F(c), tol) or v == F(c):
                return cls, "matches a known confusion"
    if exact != 0 and (_close(v, -exact, tol) or v == -gold):
        return "sign_error", "negated value"
    if exact != 0:
        for k in range(-8, 9):
            if k == 0:
                continue
            for s in (1, -1):
                cand = s * exact * Fraction(10) ** k
                t = None if not tol else ({"abs": str(F(tol["abs"]) * Fraction(10) ** max(k, 0))} if "abs" in tol else tol)
                if _close(v, cand, t) or v == s * gold * Fraction(10) ** k:
                    if unit in RATE_UNITS and abs(k) in (2, 4) and s == 1:
                        return "unit_error", f"rate unit confusion (factor 10^{k})"
                    return "magnitude_error", f"factor {'-' if s < 0 else ''}10^{k}"
    last = Fraction(1, 10 ** gold_places(item.answer))
    if abs(v - gold) <= last or abs(v - exact) <= last:
        return "rounding", "within one unit of the last digit"
    if exact != 0 and abs(v - exact) <= Fraction(1, 10 ** places) and abs(v - exact) / abs(exact) < Fraction(1, 100):
        return "rounding", "a coarser rounding of the exact value"
    return "wrong_value", ""


def gold_places(s: str) -> int:
    s = s.strip()
    return len(s.split(".")[1]) if "." in s and "/" not in s else 0


def _check_numeric(item: Item, answers: List[str]) -> Verdict:
    parsed = []
    for a in answers:
        try:
            parsed.append(("num",) + parse_number(a))
        except ValueError:
            if norm_label(a) in ABSTAIN_WORDS:
                parsed.append(("abstain", a))
            else:
                return Verdict(False, a, "format", "unparseable answer value")
    keys = {(p[1], p[3]) if p[0] == "num" else ("abstain",) for p in parsed}
    if len(keys) > 1:
        return Verdict(False, answers[-1], "format", "multiple distinct answers")
    p = parsed[-1]
    if p[0] == "abstain":
        return Verdict(False, answers[-1], "abstain", "abstained on a computable question")
    _, v, places, unit = p
    want = item.meta.get("unit")
    if unit is not None:
        if want and unit in UNIT_ALIASES.get(want, frozenset()):
            pass
        elif unit in KNOWN_UNITS:
            return Verdict(False, answers[-1], "unit_error", f"unit {unit!r} but {want!r} expected")
        else:
            return Verdict(False, answers[-1], "format", f"unexpected suffix {unit!r}")
    if item.answer_kind == "int" and v.denominator != 1:
        cls, detail = _classify_number(item, v, places)
        return Verdict(False, answers[-1], cls if cls != "correct" else "wrong_value", detail or "not an integer")
    exact = F(item.meta["exact"]) if item.tolerance and item.meta.get("exact") is not None else F(item.answer)
    if _close(v, exact, item.tolerance):
        return Verdict(True, answers[-1], "correct", "match")
    cls, detail = _classify_number(item, v, places)
    return Verdict(False, answers[-1], cls, detail)


def _check_label(item: Item, answers: List[str]) -> Verdict:
    labels = {norm_label(x) for x in item.meta.get("labels") or ()}
    got = []
    for a in answers:
        n = norm_label(a)
        if n in labels or n in ABSTAIN_WORDS:
            got.append(n)
        else:
            return Verdict(False, a, "format", "not one of the allowed labels")
    if len(set(got)) > 1:
        return Verdict(False, answers[-1], "format", "multiple distinct answers")
    n, gold = got[-1], norm_label(item.answer)
    if n == gold:
        return Verdict(True, answers[-1], "correct", "match")
    if n in ABSTAIN_WORDS:
        return Verdict(False, answers[-1], "abstain", "abstained although the data decide the question")
    opp = {norm_label(k): norm_label(v) for k, v in (item.meta.get("opposites") or {}).items()}
    if opp.get(gold) == n:
        return Verdict(False, answers[-1], "sign_error", "opposite direction")
    return Verdict(False, answers[-1], "wrong_value", "")


def _flatten_numbers(obj: Any, prefix: str = "") -> Dict[str, Any]:
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            out.update(_flatten_numbers(v, f"{prefix}.{k}"))
        return out
    return {prefix: obj}


def _check_json(item: Item, answers: List[str]) -> Verdict:
    as_set = bool(item.meta.get("json_sets"))
    vals = []
    for a in answers:
        try:
            vals.append(parse_json_answer(a, as_set))
        except (ValueError, TypeError, json.JSONDecodeError):
            if norm_label(a) in ABSTAIN_WORDS:
                vals.append(("__abstain__",))
                continue
            return Verdict(False, a, "format", "answer is not valid JSON of the required shape")
    if len({_key(v) for v in vals}) > 1:
        return Verdict(False, answers[-1], "format", "multiple distinct answers")
    got = vals[-1]
    if got == ("__abstain__",):
        return Verdict(False, answers[-1], "abstain", "abstained")
    gold = parse_json_answer(item.answer, as_set)
    if _key(got) == _key(gold):
        return Verdict(True, answers[-1], "correct", "match")
    if isinstance(gold, dict) and isinstance(got, dict):
        fg, fv = _flatten_numbers(gold), _flatten_numbers(got)
        if set(fg) != set(fv):
            return Verdict(False, answers[-1], "format", "JSON keys differ from the required keys")
        diffs = [(fv[k], fg[k]) for k in fg if fv[k] != fg[k]]
        if all(isinstance(a, Fraction) and isinstance(b, Fraction) for a, b in diffs):
            if all(a == -b for a, b in diffs):
                return Verdict(False, answers[-1], "sign_error", "negated fields")
            if all(b != 0 and abs(a / b) in {Fraction(10) ** k for k in range(-8, 9) if k} for a, b in diffs):
                return Verdict(False, answers[-1], "magnitude_error", "fields off by 10^k")
            unit = Fraction(1, 10 ** int(item.meta.get("json_places", 0)))
            if all(abs(a - b) <= unit for a, b in diffs):
                return Verdict(False, answers[-1], "rounding", "fields within one unit of the last digit")
    return Verdict(False, answers[-1], "wrong_value", "")


def check(item: Item, reply: str) -> Verdict:
    """Grade one reply against one item. Never trusts ``item.reference``."""
    text, err = final_segment(reply)
    if text is None:
        return Verdict(False, None, "format", err)
    answers = [a for a in answer_lines(text)]
    if not answers:
        return Verdict(False, None, "format", "no ANSWER line")
    if any(not a for a in answers):
        return Verdict(False, None, "format", "empty ANSWER line")
    if item.answer_kind in ("int", "decimal", "fraction"):
        return _check_numeric(item, answers)
    if item.answer_kind == "label":
        return _check_label(item, answers)
    if item.answer_kind == "json":
        return _check_json(item, answers)
    raise ValueError(f"unknown answer kind {item.answer_kind!r}")


# ------------------------------------------------------------------ split-disjoint parameter bands
SLOTS = {"train": (0, 1, 2, 3), "validation": (4,), "test": (5,)}
CYCLE = 6
NBANDS = 36


def band_index(v: Any, lo: float, hi: float, nbands: int = NBANDS) -> int:
    x = float(F(v)) if not isinstance(v, float) else v
    if not lo <= x < hi:
        return -1
    return min(nbands - 1, int(math.log(x / lo) / math.log(hi / lo) * nbands))


def band_split(v: Any, lo: float, hi: float, nbands: int = NBANDS) -> Optional[str]:
    i = band_index(v, lo, hi, nbands)
    if i < 0:
        return None
    for s, slots in SLOTS.items():
        if i % CYCLE in slots:
            return s
    return None


def banded(rng, split: str, lo: float, hi: float, places: int, nbands: int = NBANDS, step: Optional[Fraction] = None) -> Fraction:
    """A value in [lo, hi) whose log-band (nbands bands, band i owned by split slot i % 6) belongs to ``split``.
    Bands interleave, so every split spans the same scale while values never coincide across splits."""
    choices = [i for i in range(nbands) if i % CYCLE in SLOTS[split]]
    for _ in range(1000):
        i = rng.choice(choices)
        a = lo * (hi / lo) ** (i / nbands)
        b = lo * (hi / lo) ** ((i + 1) / nbands)
        x = rng.uniform(a, b)
        v = Fraction(f"{x:.{places}f}")
        if step is not None:
            v = floor_to(v, step)
        if v > 0 and band_index(v, lo, hi, nbands) == i:
            return v
    raise RuntimeError("could not sample a banded value")


# ------------------------------------------------------------------ variants and families
INSTRUCTIONS = {
    "train": (
        "Work step by step, then finish with a final line of the form `ANSWER: <value>`.",
        "Show concise working. The last line must be `ANSWER: <value>`.",
        "Explain the calculation briefly and end with `ANSWER: <value>` on its own line.",
        "Give short numbered steps, then `ANSWER: <value>` as the final line.",
    ),
    "validation": (
        "Reason through it in a few steps and conclude with a line reading `ANSWER: <value>`.",
    ),
    "test": (
        "Provide brief working followed by one closing line `ANSWER: <value>`.",
    ),
}
LABEL_HINT = "Use exactly one of the allowed labels as <value>."
JSON_HINT = "<value> must be a single-line JSON value."


def reference_text(steps: Sequence[str], answer: str) -> str:
    return "\n".join(f"{i}. {s}" for i, s in enumerate(steps, 1)) + f"\nANSWER: {answer}"


class Variant:
    """One sub-family: parameter sampler, primary solver, independent second solver, templates."""
    name = "base"
    holdout = False               # True: test split only (whole held-out sub-family)
    templates: Sequence[str] = ()
    weight = 1.0

    def sample(self, rng, split: str) -> Dict[str, Any]:
        raise NotImplementedError

    def solve(self, p: Dict[str, Any]) -> Solution:
        raise NotImplementedError

    def alt(self, p: Dict[str, Any]) -> Any:
        """Independent implementation; must equal Solution's exact value (or label / JSON)."""
        raise NotImplementedError

    def fields(self, p: Dict[str, Any]) -> Dict[str, Any]:
        """Template fields (strings)."""
        return {k: v for k, v in p.items()}

    def accept(self, p: Dict[str, Any], sol: Solution) -> bool:
        """Reject ambiguous instances (rounding ties, degenerate data)."""
        return True

    def templates_for(self, split: str) -> List[Tuple[int, str]]:
        t = list(enumerate(self.templates))
        if self.holdout:
            return t
        if len(t) < 3:
            raise ValueError(f"{self.name}: needs >= 3 templates for split-disjoint phrasing")
        return {"train": t[:-2], "validation": t[-2:-1], "test": t[-1:]}[split]

    def band_params(self) -> Dict[str, Tuple[float, float]]:
        """Parameters drawn with :func:`banded`: name -> (lo, hi). Used to audit cross-split disjointness."""
        return {}


def agree(sol: Solution, alt: Any) -> bool:
    """Primary and independent solver agree: exactly, or within ``sol.alt_tol`` (relative) for quantities that
    involve a square root, where both sides are 50-digit / float approximations of an irrational value."""
    if sol.kind == "label":
        return norm_label(str(alt)) == norm_label(sol.answer)
    if sol.kind == "json":
        return _key(_to_exact(alt)) == _key(parse_json_answer(sol.answer, sol.json_sets))
    target = F(sol.exact) if sol.exact is not None else F(sol.answer)
    a = Fraction(alt) if isinstance(alt, float) else F(alt)
    if sol.alt_tol is None:
        return a == target
    return abs(a - target) <= F(sol.alt_tol) * max(1, abs(target))


class SolverMismatch(AssertionError):
    pass


class Family:
    name = "base"
    variants: Tuple[Variant, ...] = ()
    description = ""

    def variants_for(self, split: str) -> List[Variant]:
        if split not in SPLITS:
            raise ValueError(f"unknown split {split!r}")
        return [v for v in self.variants if split == "test" or not v.holdout]

    def variant(self, name: str) -> Variant:
        for v in self.variants:
            if v.name == name:
                return v
        raise KeyError(name)

    def generate(self, rng, split: str, variant: Optional[str] = None) -> Item:
        pool = self.variants_for(split)
        if variant is not None:
            v = self.variant(variant)
            if v not in pool:
                raise ValueError(f"{variant} is held out of split {split}")
        else:
            v = rng.choices(pool, weights=[x.weight for x in pool])[0]
        for _ in range(200):
            p = v.sample(rng, split)
            sol = v.solve(p)
            if not v.accept(p, sol):
                continue
            alt = v.alt(p)
            if not agree(sol, alt):
                raise SolverMismatch(f"{v.name}: primary {sol.exact or sol.answer} != independent {alt} for {p}")
            return self._item(v, p, sol, rng, split)
        raise RuntimeError(f"{v.name}: could not sample an unambiguous instance")

    def _item(self, v: Variant, p: Dict[str, Any], sol: Solution, rng, split: str) -> Item:
        tid, tmpl = rng.choice(v.templates_for(split))
        body = tmpl.format(**v.fields(p)).strip()
        instr = rng.choice(INSTRUCTIONS[split])
        if sol.kind == "label":
            instr += " " + LABEL_HINT
        elif sol.kind == "json":
            instr += " " + JSON_HINT
        prompt = body + "\n\n" + instr
        bands = p.get("_bands") or v.band_params()
        meta = {"variant": v.name, "template": tid, "holdout_variant": v.holdout,
                "params": _jsonable({k: val for k, val in p.items() if not k.startswith("_")}),
                "difficulty": int(max(1, min(5, sol.difficulty))),
                "signature": [v.name, tid] + [str(s) for s in sol.signature],
                "unit": sol.unit, "exact": sol.exact, "labels": list(sol.labels) if sol.labels else None,
                "opposites": sol.opposites, "confusions": sol.confusions or None, "json_sets": sol.json_sets,
                "source": {"kind": "synthetic", "generator": f"vincent.quant.tasks.{self.name}", "version": VERSION},
                "band_params": {k: [lo, hi] for k, (lo, hi) in bands.items() if k in p}}
        if hasattr(v, "provenance"):
            meta["source"]["rule_source"] = v.provenance
        meta = {k: val for k, val in meta.items() if val is not None}
        if "json_places" in p:
            meta["json_places"] = p["json_places"]
        h = hashlib.sha256((v.name + "\n" + prompt).encode()).hexdigest()[:12]
        item = Item(id=f"q1-{split[:2]}-{v.name}-{h}", family=self.name, split=split, prompt=prompt,
                    answer=sol.answer, answer_kind=sol.kind, tolerance=sol.tolerance, meta=meta,
                    reference=reference_text(sol.steps, sol.answer))
        verdict = check(item, item.reference)
        if not verdict.correct:
            raise SolverMismatch(f"{v.name}: reference fails its own checker: {verdict}")
        if hasattr(v, "xcheck_case"):
            item.meta["_xcheck"] = v.xcheck_case(p)      # transient: consumed (and removed) by the corpus builder
        return item

    def check(self, item: Item, reply: str) -> Verdict:
        return check(item, reply)


def _jsonable(x: Any) -> Any:
    if isinstance(x, Fraction):
        return fmt(x) if terminates(x) else f"{x.numerator}/{x.denominator}"
    if isinstance(x, Decimal):
        return str(x)
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    return x


def exact_str(x: Fraction) -> str:
    return fmt(x) if terminates(x) else f"{x.numerator}/{x.denominator}"
