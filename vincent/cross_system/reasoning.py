"""Recursive reasoning and adaptive computation (Gemini contract).

Gemini's matched-compute screen rejected recursive/adaptive training, so
this module is disabled by default at the config layer and the integrator
refuses to enable it without explicit experimental acknowledgement.  The
contracts preserved here are the ones that were verified: bounded steps
``[1, 8]``, exact disabled passthrough, halting telemetry, verifier veto,
and an exact prefix cache keyed by weights version.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .tensors import Matrix, Vector, copy_matrix, norm, shape, softmax

RefineFn = Callable[[Matrix, Matrix, int], Matrix]  # (state, anchor, step) -> state
LogitsFn = Callable[[Matrix], Matrix]


@dataclass
class ComputeTelemetry:
    steps_executed: int
    max_steps: int
    mean_effective_steps: float
    early_exit_rate: float
    compute_saved_ratio: float
    halting_reasons: Tuple[str, ...]
    prefix_cache_hit: bool = False

    def to_dict(self) -> dict:
        data = asdict(self)
        data["halting_reasons"] = list(self.halting_reasons)
        return data


def logit_uncertainty(logits: Sequence[float]) -> Dict[str, float]:
    probs = softmax(logits)
    ranked = sorted(probs, reverse=True)
    margin = ranked[0] - (ranked[1] if len(ranked) > 1 else 0.0)
    entropy = -math.fsum(p * math.log(p) for p in probs if p > 0.0)
    max_entropy = math.log(len(probs)) if len(probs) > 1 else 1.0
    return {
        "confidence": ranked[0],
        "margin": margin,
        "entropy": entropy,
        "norm_entropy": entropy / max_entropy if max_entropy else 0.0,
    }


class PrefixStateCache:
    """Exact cache for invariant prefix representations.

    Keyed by weights version plus input identity; a weights update must
    invalidate, never serve stale hidden states.
    """

    def __init__(self, max_entries: int = 256) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be >= 1")
        self.max_entries = max_entries
        self._entries: Dict[str, Matrix] = {}

    @staticmethod
    def _key(weights_version: int, input_ids: Sequence[int]) -> str:
        payload = f"{weights_version}:".encode() + ",".join(
            str(int(i)) for i in input_ids
        ).encode()
        return hashlib.sha256(payload).hexdigest()

    def get(self, weights_version: int, input_ids: Sequence[int]) -> Optional[Matrix]:
        cached = self._entries.get(self._key(weights_version, input_ids))
        return copy_matrix(cached) if cached is not None else None

    def put(
        self, weights_version: int, input_ids: Sequence[int], hidden: Matrix
    ) -> None:
        if len(self._entries) >= self.max_entries:
            self._entries.pop(next(iter(self._entries)))
        self._entries[self._key(weights_version, input_ids)] = copy_matrix(hidden)

    def clear(self) -> None:
        self._entries.clear()


class RecursiveReasoner:
    """Shared-weight latent refinement with adaptive halting.

    ``enabled=False`` returns the input state exactly (bitwise parity) and
    executes zero refinement steps.
    """

    def __init__(
        self,
        refine: RefineFn,
        *,
        enabled: bool = False,
        adaptive: bool = False,
        max_steps: int = 4,
        min_steps: int = 1,
        halt_prob_threshold: float = 0.85,
        entropy_threshold: float = 0.35,
        convergence_delta_threshold: float = 0.08,
    ) -> None:
        if not (1 <= min_steps <= max_steps <= 8):
            raise ValueError("recursive steps must satisfy 1 <= min <= max <= 8")
        self.refine = refine
        self.enabled = enabled
        self.adaptive = adaptive
        self.max_steps = max_steps
        self.min_steps = min_steps
        self.halt_prob_threshold = halt_prob_threshold
        self.entropy_threshold = entropy_threshold
        self.convergence_delta_threshold = convergence_delta_threshold

    def run(
        self,
        hidden: Sequence[Sequence[float]],
        *,
        logits_fn: Optional[LogitsFn] = None,
        verifier_ok: Optional[Callable[[Matrix], bool]] = None,
    ) -> Tuple[Matrix, ComputeTelemetry]:
        rows, dim = shape(hidden)
        state = copy_matrix(hidden)
        if not self.enabled:
            return state, ComputeTelemetry(
                steps_executed=0,
                max_steps=self.max_steps,
                mean_effective_steps=0.0,
                early_exit_rate=0.0,
                compute_saved_ratio=1.0,
                halting_reasons=("disabled",),
            )

        anchor = copy_matrix(hidden)
        reasons: List[str] = []
        steps = 0
        for step in range(self.max_steps):
            previous = state
            state = self.refine(copy_matrix(state), copy_matrix(anchor), step)
            got_rows, got_dim = shape(state)
            if (got_rows, got_dim) != (rows, dim):
                raise ValueError(
                    f"refine step changed shape {(rows, dim)} -> {(got_rows, got_dim)}"
                )
            steps += 1
            if step + 1 < self.min_steps:
                continue
            if not self.adaptive:
                continue
            # Verifier veto: a failed independent check forces continuation
            # regardless of confidence (false-confidence prevention).
            if verifier_ok is not None and not verifier_ok(copy_matrix(state)):
                reasons.append("verifier_veto")
                continue
            delta = math.sqrt(
                math.fsum(
                    (state[r][c] - previous[r][c]) ** 2
                    for r in range(rows)
                    for c in range(dim)
                )
            )
            base = math.sqrt(
                math.fsum(v * v for row in previous for v in row)
            ) or 1.0
            if delta / base <= self.convergence_delta_threshold:
                reasons.append("converged")
                break
            if logits_fn is not None:
                logits = logits_fn(copy_matrix(state))
                uncertainties = [logit_uncertainty(row) for row in logits]
                mean_confidence = math.fsum(
                    u["confidence"] for u in uncertainties
                ) / len(uncertainties)
                mean_entropy = math.fsum(
                    u["norm_entropy"] for u in uncertainties
                ) / len(uncertainties)
                if (
                    mean_confidence >= self.halt_prob_threshold
                    and mean_entropy <= self.entropy_threshold
                ):
                    reasons.append("confident")
                    break
        else:
            reasons.append("max_steps")

        early = 1.0 if steps < self.max_steps else 0.0
        telemetry = ComputeTelemetry(
            steps_executed=steps,
            max_steps=self.max_steps,
            mean_effective_steps=float(steps),
            early_exit_rate=early,
            compute_saved_ratio=1.0 - (steps / self.max_steps),
            halting_reasons=tuple(reasons) or ("max_steps",),
        )
        return state, telemetry
