"""Independently verified figures.

Every number in a supervision report is a :class:`Figure` computed by two independent implementations:

* :func:`from_variant` reuses a task-family :class:`~vincent.quant.tasks.core.Variant` (its exact-rational
  ``solve`` and its independent ``alt``) and compares them with :func:`~vincent.quant.tasks.core.agree`, the same
  check that gates every training/evaluation item;
* :func:`dual` takes a primary exact-rational function and an independently written second function (different
  algorithm, and usually float arithmetic), and compares them exactly or within a stated relative tolerance.

A figure whose implementations disagree is kept (``agree = False``) so the disagreement is visible; the report
then withholds every recommendation that cites it. An undefined figure (e.g. a Sharpe ratio of fewer than two
distinct returns) has ``value = None`` and a reason, never a guessed number.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Callable, Dict, Mapping, Optional, Type

from ..tasks.core import Variant, agree, exact_str, fmt

ALT_REL_TOL = Fraction(1, 10 ** 9)   # float second implementations of rational quantities


@dataclass(frozen=True)
class Figure:
    name: str
    value: Optional[str]          # exact value: terminating decimal or "p/q" (30-place decimal for irrationals)
    display: Optional[str]        # rounded for humans
    unit: str
    method: str                   # "<primary> | <independent>"
    primary: Optional[str]
    independent: Optional[str]
    agree: bool
    note: str = ""

    @property
    def defined(self) -> bool:
        return self.value is not None

    def fraction(self) -> Optional[Fraction]:
        return None if self.value is None else Fraction(self.value)

    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "value": self.value, "display": self.display, "unit": self.unit,
                "method": self.method, "primary": self.primary, "independent": self.independent,
                "agree": self.agree, "note": self.note}


def _s(x: Any) -> str:
    if isinstance(x, float):
        return repr(x)
    if isinstance(x, (int, Fraction)):
        return exact_str(Fraction(x))
    return str(x)


def undefined(name: str, unit: str, reason: str) -> Figure:
    return Figure(name, None, None, unit, "undefined", None, None, True, reason)


def from_variant(name: str, variant: Type[Variant], params: Mapping[str, Any], unit: str = "") -> Figure:
    """Primary = ``variant.solve`` (exact), independent = ``variant.alt``; compared by ``core.agree``."""
    v = variant()
    sol = v.solve(dict(params))
    alt = v.alt(dict(params))
    value = sol.exact if sol.exact is not None else sol.answer
    return Figure(name, value, sol.answer, unit or (sol.unit or ""), f"{v.name}.solve | {v.name}.alt",
                  value, _s(alt), bool(agree(sol, alt)))


def dual(name: str, primary: Callable[[], Fraction], independent: Callable[[], Any], unit: str = "",
         places: int = 6, method: str = "exact | independent", rel_tol: Optional[Fraction] = None) -> Figure:
    """Exact primary vs independent second implementation. Exact agreement is required unless the independent
    side is a float (then ``ALT_REL_TOL``) or ``rel_tol`` is given."""
    p = Fraction(primary())
    a = independent()
    tol = rel_tol if rel_tol is not None else (ALT_REL_TOL if isinstance(a, float) else None)
    af = Fraction(a)
    ok = af == p if tol is None else abs(af - p) <= tol * max(1, abs(p))
    return Figure(name, exact_str(p), fmt(p, places), unit, method, exact_str(p), _s(a), bool(ok))


def all_agree(figures) -> bool:
    return all(f.agree for f in figures)
