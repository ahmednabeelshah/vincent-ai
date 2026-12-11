"""Registry of quantlab generator families (name -> family instance)."""
from __future__ import annotations

from typing import Dict

from ..base import QLFamily, QLVariant
from .book import Book
from .calib import Calib
from .deriv import Deriv
from .execution import Execution
from .perf import Perf
from .port import Port
from .prob import Prob
from .sizing import Sizing
from .statarb import StatArb
from .stats import Stats
from .vol import Vol

FAMILIES: Dict[str, QLFamily] = {f.name: f for f in (Prob(), Stats(), Vol(), Book(), Deriv(), Sizing(), Port(), Perf(),
                                                       Execution(), StatArb(), Calib())}


def variants() -> Dict[str, QLVariant]:
    return {v.name: v for f in FAMILIES.values() for v in f.variants}


def family_of_variant(name: str) -> QLFamily:
    for f in FAMILIES.values():
        for v in f.variants:
            if v.name == name:
                return f
    raise KeyError(name)


__all__ = ["FAMILIES", "family_of_variant", "variants"]
