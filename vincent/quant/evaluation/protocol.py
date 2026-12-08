"""Structural interface to the quant task families (``vincent.quant.tasks``), which this package does NOT define.

The task package provides ``Item(id, family, split, prompt, answer, answer_kind, tolerance, meta)``,
``Family.generate(rng, split) -> Item``, ``Family.check(item, reply) -> Verdict(correct, extracted, error_class)`` and a
registry ``FAMILIES`` (name -> Family). Everything here is coded against these Protocols so the evaluation stack stays
independent of (and testable without) the task implementation.

Meta conventions read by the holdout builders (all optional; key paths are configurable in ``HoldoutSpec``):
  ``meta["variant"]``    sub-variant of a family (e.g. funding "short_pays"); ``meta["holdout_variant"] is True`` marks a
                         sub-variant the generator itself never emits for train/validation
  ``meta["template"]``   prompt-template id
  ``meta["params"]``     {name: number or numeric string} generating parameters (parameter-range holdout and
                         parameter-tuple contamination)
  ``meta["band_params"]`` {name: [lo, hi]} parameters the generator draws from split-disjoint bands (declared)
  ``meta["provenance"]["snapshot_date"]`` (or ``meta["snapshot_date"]``) ISO date of a source-grounded item's snapshot
"""
from __future__ import annotations

import hashlib
import importlib
import inspect
import json
import math
import re
from dataclasses import asdict, dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Any, Dict, Mapping, Optional, Protocol, runtime_checkable

ERROR_CLASSES = ("correct", "format", "sign_error", "magnitude_error", "rounding", "wrong_value", "unit_error",
                 "abstain")
DEFAULT_FAMILIES = "vincent.quant.tasks:FAMILIES"
SCORE_SOURCE = "exact_match"          # lineage.EXECUTED_SOURCES member: scores come from executed Family.check


@runtime_checkable
class ItemLike(Protocol):
    id: str
    family: str
    split: str
    prompt: str
    answer: Any
    answer_kind: str
    tolerance: Any
    meta: Dict[str, Any]


@runtime_checkable
class VerdictLike(Protocol):
    correct: bool
    extracted: Any
    error_class: str


@runtime_checkable
class FamilyLike(Protocol):
    def generate(self, rng: Any, split: str) -> ItemLike: ...

    def check(self, item: ItemLike, reply: str) -> VerdictLike: ...


@dataclass
class EvalItem:
    """Frozen-set item; structurally an ``Item`` so ``Family.check`` accepts it."""
    id: str
    family: str
    split: str
    prompt: str
    answer: Any
    answer_kind: str = "number"
    tolerance: Any = 0
    meta: Dict[str, Any] = field(default_factory=dict)
    reference: str = ""                     # optional solver working (``Item.reference`` when the tasks provide it)

    @classmethod
    def from_item(cls, it: ItemLike) -> "EvalItem":
        return cls(id=str(it.id), family=str(it.family), split=str(it.split), prompt=str(it.prompt),
                   answer=_jsonable(it.answer), answer_kind=str(getattr(it, "answer_kind", "number")),
                   tolerance=_jsonable(getattr(it, "tolerance", 0)), meta=_jsonable(dict(getattr(it, "meta", {}) or {})),
                   reference=str(getattr(it, "reference", "") or ""))

    def to_json(self) -> Dict[str, Any]:
        return asdict(self)

    def content_sha256(self) -> str:
        return sha256_json(self.to_json())


@dataclass
class Verdict:
    correct: bool
    extracted: Any
    error_class: str


def canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def sha256_json(obj: Any) -> str:
    return hashlib.sha256(canonical(obj).encode()).hexdigest()


def _jsonable(x: Any) -> Any:
    return json.loads(canonical(x))


def load_families(spec: str = DEFAULT_FAMILIES) -> Dict[str, FamilyLike]:
    """``module:attr`` -> mapping name -> family. Raises ImportError with a clear message if the tasks are absent."""
    mod, _, attr = spec.partition(":")
    try:
        m = importlib.import_module(mod)
    except ImportError as e:
        raise ImportError(f"task families not importable from {spec!r} ({e}); pass --families module:attr") from e
    fams = getattr(m, attr or "FAMILIES")
    fams = dict(fams() if callable(fams) else fams)
    bad = [k for k, f in fams.items() if not isinstance(f, FamilyLike)]
    if bad:
        raise TypeError(f"families without generate/check: {bad}")
    return fams


def family_source_sha256(fam: Any) -> str:
    """Digest of the module source that implements a family (generator + checker), or of its repr if unavailable."""
    try:
        src = inspect.getsource(inspect.getmodule(type(fam)) or type(fam))
    except (OSError, TypeError):
        src = repr(type(fam))
    return hashlib.sha256(src.encode()).hexdigest()


def to_float(v: Any) -> Optional[float]:
    """int/float or a numeric string ("12.5", "1/3"); None otherwise (bools excluded)."""
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        from fractions import Fraction
        try:
            return float(Fraction(v.strip().replace(",", "")))
        except (ValueError, ZeroDivisionError):
            return None
    return None


def get_path(d: Mapping[str, Any], path: str) -> Any:
    cur: Any = d
    for part in path.split("."):
        if not isinstance(cur, Mapping) or part not in cur:
            return None
        cur = cur[part]
    return cur


# ---------------------------------------------------------------------------------------------- reply helpers
_THINK = re.compile(r"<think>.*?</think>", re.S | re.I)
_ANSWER = re.compile(r"ANSWER:\s*([^\n]+)", re.I)
_CONF = re.compile(r"CONFIDENCE:\s*([0-9]*\.?[0-9]+)\s*(%?)", re.I)
_NUM = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?")


def strip_think(reply: str) -> str:
    return _THINK.sub("", reply or "")


def parse_confidence(reply: str) -> Optional[float]:
    m = list(_CONF.finditer(strip_think(reply)))
    if not m:
        return None
    v = float(m[-1].group(1)) / (100.0 if m[-1].group(2) or float(m[-1].group(1)) > 1 else 1.0)
    return v if 0.0 <= v <= 1.0 else None


def numbers(text: str) -> list:
    """Normalized numeric literals in order (commas dropped, Decimal-normalized strings)."""
    out = []
    for m in _NUM.finditer(text or ""):
        try:
            d = Decimal(m.group(0).replace(",", ""))
        except InvalidOperation:
            continue
        s = format(d.normalize(), "f")
        out.append("0" if s in ("-0", "+0") else s)
    return out


def fallback_numeric_verdict(reply: str, expected: Any, tolerance: float = 0.0) -> Verdict:
    """Minimal ``ANSWER:``-contract classifier for numeric answers. Used ONLY to classify owner-reported historical
    outputs (regression fixtures) and by the scripted harness backend; live scoring always calls ``Family.check``.
    A bare number without ``ANSWER:`` is accepted only when the reply has no stray think tags (legacy strict-integer
    pilots had no ``ANSWER:`` contract)."""
    raw = reply or ""
    body = strip_think(raw)
    if re.search(r"</?think>", body, re.I):
        return Verdict(False, None, "format")
    m = list(_ANSWER.finditer(body))
    text = m[-1].group(1) if m else body.strip()
    if re.fullmatch(r"\s*(abstain|unknown|insufficient information)\s*", text, re.I):
        return Verdict(False, None, "abstain")
    nums = numbers(text)
    if len(nums) != 1 or (not m and not re.fullmatch(r"\s*[-+]?[\d,]*\.?\d+\s*", text)):
        return Verdict(False, text[:80] or None, "format")
    got, exp = float(nums[0]), float(expected)
    tol = float(tolerance or 0.0)
    if abs(got - exp) <= tol:
        return Verdict(True, nums[0], "correct")
    if exp != 0 and abs(-got - exp) <= tol:
        return Verdict(False, nums[0], "sign_error")
    if exp != 0 and got != 0:
        r = abs(got / exp)
        k = round(math.log10(r)) if r > 0 else 0
        if k != 0 and abs(r / 10 ** k - 1) < 1e-9:
            return Verdict(False, nums[0], "magnitude_error")
        if abs(got - exp) <= max(1.0, abs(exp) * 0.005):
            return Verdict(False, nums[0], "rounding")
    return Verdict(False, nums[0], "wrong_value")
