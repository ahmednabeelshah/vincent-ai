"""Consolidated validation framework for cross-system mechanisms.

One framework, reused by every arm, instead of per-branch screens:

* shared baseline identity (every arm records the same baseline digest);
* individual mechanism ablations and the combined configuration;
* a compute-matched baseline arm given the combined arm's compute budget,
  so extra compute is never mistaken for a mechanism gain;
* gradient-interference and parameter-utilisation diagnostics;
* intelligence-per-CPU-second (accuracy gain over baseline per CPU second,
  reported with its raw inputs, never as a bare score);
* automatic regression rejection: an arm that regresses beyond tolerance
  on accuracy or retention is rejected in the receipt, not promoted.

This framework measures synthetic/public fixtures.  It does not establish
actual 617M intelligence improvements.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Mapping, Optional, Sequence

from .config import IntegrationConfig, Mechanism
from .learning import gradient_interference
from .tensors import Vector, norm

# evaluate(config, compute_budget) -> (accuracy, retention, compute_units_used)
EvaluateFn = Callable[[IntegrationConfig, float], tuple]


@dataclass
class ArmResult:
    name: str
    mechanisms: List[str]
    accuracy: float
    retention: float
    compute_units: float
    cpu_seconds: float
    baseline_digest: str
    config_digest: str
    verdict: str = "pending"       # "accepted" | "rejected" | "baseline"
    rejection_reasons: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ValidationReceipt:
    scope: str
    baseline_digest: str
    arms: List[ArmResult]
    diagnostics: Dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "scope": self.scope,
            "baseline_digest": self.baseline_digest,
            "arms": [arm.to_dict() for arm in self.arms],
            "diagnostics": self.diagnostics,
            "claims": {
                "actual_617m_intelligence_improvement": False,
                "synthetic_or_public_fixture_only": True,
                "automatic_promotion": False,
            },
        }


def parameter_utilization(
    parameters: Mapping[str, Sequence[float]],
    gradients: Optional[Mapping[str, Sequence[float]]] = None,
) -> dict:
    """Observed utilisation: nonzero parameters and gradient mass per group.

    Nonzero weights do not imply use; this is an inventory diagnostic in the
    spirit of Codex ``parameter_inventory``, labelled as such.
    """
    groups: Dict[str, dict] = {}
    total = 0
    nonzero = 0
    for name, values in parameters.items():
        count = len(values)
        nz = sum(1 for v in values if v != 0.0)
        entry = {
            "parameters": count,
            "nonzero": nz,
            "nonzero_fraction": (nz / count) if count else 0.0,
        }
        if gradients is not None and name in gradients:
            entry["gradient_norm"] = norm(list(gradients[name]))
        groups[name] = entry
        total += count
        nonzero += nz
    return {
        "groups": groups,
        "total_parameters": total,
        "nonzero_parameters": nonzero,
        "nonzero_fraction": (nonzero / total) if total else 0.0,
    }


def intelligence_per_cpu_second(
    *, accuracy: float, baseline_accuracy: float, cpu_seconds: float
) -> dict:
    """Accuracy gain per CPU second, with raw inputs always attached."""
    gain = accuracy - baseline_accuracy
    return {
        "accuracy": accuracy,
        "baseline_accuracy": baseline_accuracy,
        "accuracy_gain": gain,
        "cpu_seconds": cpu_seconds,
        "gain_per_cpu_second": (gain / cpu_seconds) if cpu_seconds > 0 else 0.0,
    }


class ValidationFramework:
    def __init__(
        self,
        *,
        baseline_digest: str,
        accuracy_tolerance: float = 0.01,
        retention_tolerance: float = 0.01,
    ) -> None:
        self.baseline_digest = baseline_digest
        self.accuracy_tolerance = accuracy_tolerance
        self.retention_tolerance = retention_tolerance

    def _run_arm(
        self,
        name: str,
        config: IntegrationConfig,
        evaluate: EvaluateFn,
        compute_budget: float,
    ) -> ArmResult:
        start = time.perf_counter()
        accuracy, retention, compute_units = evaluate(config, compute_budget)
        cpu_seconds = time.perf_counter() - start
        return ArmResult(
            name=name,
            mechanisms=[
                m.value for m in Mechanism if config.is_enabled(m)
            ],
            accuracy=float(accuracy),
            retention=float(retention),
            compute_units=float(compute_units),
            cpu_seconds=cpu_seconds,
            baseline_digest=self.baseline_digest,
            config_digest=config.digest(),
        )

    def _judge(self, arm: ArmResult, baseline: ArmResult) -> ArmResult:
        reasons: List[str] = []
        if arm.accuracy < baseline.accuracy - self.accuracy_tolerance:
            reasons.append(
                f"accuracy {arm.accuracy:.4f} regresses vs baseline "
                f"{baseline.accuracy:.4f} beyond tolerance {self.accuracy_tolerance}"
            )
        if arm.retention < baseline.retention - self.retention_tolerance:
            reasons.append(
                f"retention {arm.retention:.4f} regresses vs baseline "
                f"{baseline.retention:.4f} beyond tolerance {self.retention_tolerance}"
            )
        arm.rejection_reasons = reasons
        arm.verdict = "rejected" if reasons else "accepted"
        return arm

    def run_ablation(
        self,
        evaluate: EvaluateFn,
        *,
        base_config: Optional[IntegrationConfig] = None,
        mechanisms: Optional[Sequence[Mechanism]] = None,
        combined_config: Optional[IntegrationConfig] = None,
        compute_budget: float = 1.0,
    ) -> ValidationReceipt:
        """Baseline, each mechanism alone, combined, compute-matched baseline.

        The compute-matched arm reruns the baseline with the combined arm's
        measured compute budget; combined must beat that arm, not merely
        the cheap baseline, before anyone talks about a mechanism gain.
        """
        base = base_config or IntegrationConfig()
        mechanisms = list(mechanisms or Mechanism)
        arms: List[ArmResult] = []

        baseline = self._run_arm("baseline", base, evaluate, compute_budget)
        baseline.verdict = "baseline"
        arms.append(baseline)

        for mechanism in mechanisms:
            cfg = IntegrationConfig.from_dict(base.to_dict())
            cfg.enable(mechanism)
            if mechanism.value in ("recursive_reasoning", "adaptive_computation"):
                cfg.experimental_acknowledged = True
            arm = self._run_arm(f"only_{mechanism.value}", cfg, evaluate, compute_budget)
            arms.append(self._judge(arm, baseline))

        combined = combined_config or IntegrationConfig.from_dict(base.to_dict())
        if combined_config is None:
            combined.enable(*mechanisms)
            combined.experimental_acknowledged = True
        combined_arm = self._run_arm("combined", combined, evaluate, compute_budget)
        arms.append(self._judge(combined_arm, baseline))

        matched = self._run_arm(
            "compute_matched_baseline",
            base,
            evaluate,
            max(compute_budget, combined_arm.compute_units),
        )
        matched.verdict = "baseline"
        arms.append(matched)

        diagnostics: Dict[str, object] = {
            "combined_vs_compute_matched": {
                "combined_accuracy": combined_arm.accuracy,
                "compute_matched_accuracy": matched.accuracy,
                "combined_compute_units": combined_arm.compute_units,
                "compute_matched_compute_units": matched.compute_units,
                "beats_compute_matched": combined_arm.accuracy > matched.accuracy,
            },
            "intelligence_per_cpu_second": {
                arm.name: intelligence_per_cpu_second(
                    accuracy=arm.accuracy,
                    baseline_accuracy=baseline.accuracy,
                    cpu_seconds=arm.cpu_seconds,
                )
                for arm in arms
            },
        }
        return ValidationReceipt(
            scope="PUBLIC_SYNTHETIC_ONLY",
            baseline_digest=self.baseline_digest,
            arms=arms,
            diagnostics=diagnostics,
        )


def gradient_diagnostics(
    gradients_by_mechanism: Mapping[str, Vector]
) -> Dict[str, dict]:
    """Pairwise gradient interference between mechanisms."""
    names = sorted(gradients_by_mechanism)
    out: Dict[str, dict] = {}
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            out[f"{left}__vs__{right}"] = gradient_interference(
                list(gradients_by_mechanism[left]),
                list(gradients_by_mechanism[right]),
            )
    return out
