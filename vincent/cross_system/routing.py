"""Adaptive neural routing compatible with Codex ``codex_adaptive.fusion``.

Same contract as ``route_banks`` / ``dispatch_banks`` /
``routing_utilization``: gate logits ``[rows, banks]``, optional top-k,
bounded confidence fallback to dense routing, and honest utilisation
accounting (executed bank-rows, not gate sparsity theatre).  Disabled
routing is exact dense softmax dispatch, i.e. baseline behaviour.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence

from .tensors import Matrix, Vector, copy_matrix, require_shape, shape, softmax

Bank = Callable[[Matrix], Matrix]


@dataclass
class RoutingDecision:
    gates: Matrix            # [rows, banks] weights actually used
    dense_probs: Matrix      # [rows, banks] full softmax, always recorded
    selected: List[List[int]]
    fallback: List[bool]     # rows that fell back to dense routing
    enabled: bool

    @property
    def executed_bank_rows(self) -> int:
        return sum(len(s) for s in self.selected)


def route_banks(
    logits: Sequence[Sequence[float]],
    *,
    enabled: bool = False,
    top_k: Optional[int] = None,
    confidence: float = 0.0,
) -> RoutingDecision:
    rows, banks = shape(logits)
    if rows == 0 or banks == 0:
        raise ValueError("routing logits must be non-empty [rows, banks]")
    if top_k is not None and not (1 <= top_k <= banks):
        raise ValueError(f"top_k must be within [1, {banks}]")
    if not (0.0 <= confidence <= 1.0):
        raise ValueError("confidence must be in [0, 1]")

    dense = [softmax(row) for row in logits]
    if not enabled:
        return RoutingDecision(
            gates=copy_matrix(dense),
            dense_probs=dense,
            selected=[list(range(banks)) for _ in range(rows)],
            fallback=[False] * rows,
            enabled=False,
        )

    gates: Matrix = []
    selected: List[List[int]] = []
    fallback: List[bool] = []
    for probs in dense:
        ranked = sorted(range(banks), key=lambda i: (-probs[i], i))
        keep = ranked[: top_k] if top_k is not None else ranked
        kept_mass = math.fsum(probs[i] for i in keep)
        if confidence > 0.0 and kept_mass < confidence:
            # Bounded confidence fallback: uncertain rows route densely
            # rather than trusting a sparse guess.
            gates.append(list(probs))
            selected.append(list(range(banks)))
            fallback.append(True)
            continue
        row = [0.0] * banks
        for i in keep:
            row[i] = probs[i] / kept_mass if kept_mass > 0 else 0.0
        gates.append(row)
        selected.append(sorted(keep))
        fallback.append(False)
    return RoutingDecision(
        gates=gates, dense_probs=dense, selected=selected, fallback=fallback, enabled=True
    )


def dispatch_banks(
    hidden: Sequence[Sequence[float]],
    banks: Sequence[Bank],
    decision: RoutingDecision,
    *,
    sparse: bool = False,
) -> Matrix:
    """Weighted bank dispatch.  With ``sparse=True`` only selected banks run
    (row-wise); otherwise every bank runs and gates only reweight, which
    saves no compute and is reported as such by ``routing_utilization``."""
    rows, dim = shape(hidden)
    if len(banks) != len(decision.gates[0]):
        raise ValueError("bank count does not match routing decision")
    if rows != len(decision.gates):
        raise ValueError("hidden rows do not match routing decision")

    out: Matrix = [[0.0] * dim for _ in range(rows)]
    if sparse and decision.enabled:
        for bank_index, bank in enumerate(banks):
            member_rows = [
                r for r in range(rows) if bank_index in decision.selected[r]
            ]
            if not member_rows:
                continue
            result = bank([list(hidden[r]) for r in member_rows])
            require_shape(result, rows=len(member_rows), cols=dim, name="bank output")
            for position, r in enumerate(member_rows):
                weight = decision.gates[r][bank_index]
                for c in range(dim):
                    out[r][c] += weight * result[position][c]
        return out

    for bank_index, bank in enumerate(banks):
        result = bank(copy_matrix(hidden))
        require_shape(result, rows=rows, cols=dim, name="bank output")
        for r in range(rows):
            weight = decision.gates[r][bank_index]
            if weight == 0.0:
                continue
            for c in range(dim):
                out[r][c] += weight * result[r][c]
    return out


def routing_utilization(decision: RoutingDecision, *, sparse: bool = False) -> dict:
    rows = len(decision.gates)
    banks = len(decision.gates[0]) if rows else 0
    dense_rows = rows * banks
    executed = decision.executed_bank_rows if (sparse and decision.enabled) else dense_rows
    return {
        "rows": rows,
        "banks": banks,
        "dense_bank_rows": dense_rows,
        "executed_bank_rows": executed,
        "executed_fraction": (executed / dense_rows) if dense_rows else 0.0,
        "fallback_rows": sum(1 for f in decision.fallback if f),
        "sparse": bool(sparse and decision.enabled),
    }
