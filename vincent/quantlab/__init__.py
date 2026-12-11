"""quantlab: verified quantitative-trading task generators and corpus infrastructure for fine-tuning.

* :mod:`.families` -- 11 generator families (probability, statistics, volatility, order books, derivatives, sizing,
  portfolio, performance, execution, stat-arb validation, calibration); every item is solved exactly (Fractions or
  70-digit decimals) and cross-checked by an independent solver at generation time.
* :mod:`.infra` -- hard negatives, counterfactuals, error detection, self-correction, adversarial items, curriculum.
* :mod:`.abstain` -- under-specified / contradictory prompts answered ``INSUFFICIENT`` with re-executable reasons.
* :mod:`.verifier` -- reply grading (abstention-aware) and independent re-verification of every item.
* :mod:`.dedupe` -- prompt / numeric / parameter dedupe and contamination checks against the frozen quant eval sets.
* :mod:`.build` -- writes ``data/gptoss/quant_v1``.

Accuracy on these tasks measures calculation and convention correctness, not trading profitability.
"""
from __future__ import annotations

from .base import VERSION
from .families import FAMILIES, variants

__all__ = ["FAMILIES", "VERSION", "variants"]
