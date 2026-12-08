"""Vincent trading task library: exact, independently cross-checked quantitative trading tasks.

Public interface (other modules code against this; keep it stable):

* :class:`Item` -- ``id, family, split, prompt, answer, answer_kind, tolerance, meta, reference``.
* :class:`Family` -- ``generate(rng, split, variant=None) -> Item`` and ``check(item, reply) -> Verdict``.
* :class:`Verdict` -- ``correct, extracted, error_class, detail``.
* :data:`FAMILIES` -- name -> Family registry; :func:`check` grades any item; :func:`variants` lists sub-families.

Reply contract: optional working, then ``ANSWER: <value>`` on its own line (Qwen3 ``<think>`` blocks stripped).
See :mod:`vincent.quant.tasks.core` for parsing, tolerances and the error-class taxonomy.
"""
from __future__ import annotations

from typing import Dict, List

from .core import (ANSWER_KINDS, ERROR_CLASSES, SPLITS, Family, Item, Variant, Verdict, check, final_segment)
from .funding import Funding
from .margin import Margin
from .micro import Micro
from .pnl import Pnl
from .research import Research
from .risk import Risk
from .scanner import Scanner
from .sizing import Sizing

FAMILIES: Dict[str, Family] = {f.name: f for f in (Funding(), Pnl(), Sizing(), Margin(), Micro(), Risk(), Research(), Scanner())}


def variants() -> Dict[str, Variant]:
    return {v.name: v for f in FAMILIES.values() for v in f.variants}


def holdout_variants() -> List[str]:
    return sorted(v.name for v in variants().values() if v.holdout)


def family_of(item: Item) -> Family:
    return FAMILIES[item.family]


__all__ = ["ANSWER_KINDS", "ERROR_CLASSES", "FAMILIES", "SPLITS", "Family", "Item", "Variant", "Verdict", "check",
           "family_of", "final_segment", "holdout_variants", "variants"]
