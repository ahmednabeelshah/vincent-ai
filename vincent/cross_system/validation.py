"""Consolidated validation framework (Phase 2 hardened).

Corrections over Phase 1:
* Compute matching is genuinely enforced with measured CPU time
  (``time.process_time``), wall-clock time (``time.perf_counter``) and
  deterministic operation counts reported by the evaluator.  A
  compute-matched baseline is given the candidate's operation budget and
  must actually consume it (within tolerance); if it does not, matching
  has failed and the candidate cannot be accepted.
* A candidate is accepted only if it beats BOTH the original baseline and
  the compute-matched baseline on every independent seed (strict
  superiority), with no retention regression on any seed.  Winning on the
  mean while losing a seed is a rejection.
* Train/eval leakage is checked by sample-id disjointness.
* Efficiency is claimed only from measured execution time: receipts carry
  raw cpu/wall seconds and operation counts for every arm.

No new scheduler is created; this reuses the existing experiment
infrastructure by interface.
"""
from __future__ import annotations

import json
import resource
import statistics
import time
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Set

from .config import IntegrationConfig, Mechanism
from .learning import gradient_interference


@dataclass
class EvalOutcome:
    accuracy: float
    retention: float
    operation_counts: Dict[str, int] = field(default_factory=dict)
    extra: Dict[str, float] = field(default_factory=dict)

    @property
    def total_operations(self) -> int:
        return sum(self.operation_counts.values())


@dataclass
class ArmResult:
    name: str
    config_digest: str
    accuracy: float
    retention: float
    compute_units: float  # operation total, kept for receipt compatibility
    cpu_seconds: float = 0.0
    wall_seconds: float = 0.0
    peak_rss_kb: int = 0
    operation_counts: Dict[str, int] = field(default_factory=dict)
    seed: Optional[int] = None
    verdict: str = "pending"
    reasons: List[str] = field(default_factory=list)
    mechanisms: List[str] = field(default_factory=list)

    @property
    def rejection_reasons(self) -> List[str]:
        return self.reasons
    extra: Dict[str, float] = field(default_factory=dict)

    @property
    def total_operations(self) -> int:
        return sum(self.operation_counts.values()) or int(self.compute_units)


# evaluate(config, operation_budget, seed) -> EvalOutcome
# operation_budget=None means the arm's natural budget; the compute-matched
# baseline receives the candidate's measured operation total as its budget
# and must consume it.
EvaluateFn = Callable[[IntegrationConfig, Optional[int], int], EvalOutcome]


def parameter_utilization(named_parameters, executed_parameters=None) -> dict:
    """Parameter inventory/utilisation from named parameter vectors.

    ``executed_parameters`` (same names) marks which parameters actually
    executed; utilisation is the nonzero executed fraction.  Counts are
    exact, not estimated."""
    total = sum(len(v) for v in named_parameters.values())
    if total <= 0:
        raise ValueError("no parameters supplied")
    nonzero = sum(1 for v in named_parameters.values() for x in v if x != 0.0)
    result = {
        "total_parameters": total,
        "nonzero_parameters": nonzero,
        "nonzero_fraction": nonzero / total,
    }
    if executed_parameters is not None:
        executed = sum(
            1 for v in executed_parameters.values() for x in v if x != 0.0
        )
        result["executed_parameters"] = executed
        result["executed_fraction"] = executed / total
    return result


def intelligence_per_cpu_second(
    accuracy: float, baseline_accuracy: float, cpu_seconds: float
) -> dict:
    """Accuracy gain per measured CPU second, raw inputs preserved.  No
    efficiency claim unless cpu_seconds was actually measured."""
    if cpu_seconds <= 0:
        raise ValueError("cpu_seconds must be measured and positive")
    gain = accuracy - baseline_accuracy
    return {
        "accuracy": accuracy,
        "baseline_accuracy": baseline_accuracy,
        "gain": gain,
        "cpu_seconds": cpu_seconds,
        "gain_per_cpu_second": gain / cpu_seconds,
    }


def gradient_diagnostics(named_gradients: Mapping[str, Sequence[float]]) -> dict:
    names = sorted(named_gradients)
    pairs: Dict[str, dict] = {}
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            pairs[f"{a}__vs__{b}"] = gradient_interference(
                named_gradients[a], named_gradients[b]
            )
    return pairs


def check_disjoint(train_ids: Set[str], eval_ids: Set[str]) -> None:
    overlap = train_ids & eval_ids
    if overlap:
        raise ValueError(
            f"train/eval leakage: {len(overlap)} sample ids overlap "
            f"(e.g. {sorted(overlap)[:3]})"
        )


@dataclass
class ValidationReceipt:
    baseline_digest: str
    arms: List[ArmResult]
    diagnostics: Dict[str, dict] = field(default_factory=dict)
    claims: Dict[str, object] = field(
        default_factory=lambda: {
            "actual_617m_intelligence_improvement": False,
            "synthetic_or_public_fixture_only": True,
            "automatic_promotion": False,
            "efficiency_claim_basis": (
                "measured cpu/wall seconds and operation counts only"
            ),
        }
    )

    def to_dict(self) -> dict:
        data = asdict(self)
        for arm in data["arms"]:
            arm["rejection_reasons"] = arm["reasons"]
        return data

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True)


class ValidationFramework:
    def __init__(
        self,
        baseline: Optional[IntegrationConfig] = None,
        *,
        baseline_digest: Optional[str] = None,
        accuracy_tolerance: float = 0.0,
        retention_tolerance: float = 0.005,
        compute_match_tolerance: float = 0.05,
    ):
        if baseline is None:
            baseline = IntegrationConfig()
        baseline.require_valid()
        if baseline.any_enabled():
            raise ValueError("shared baseline must have every mechanism disabled")
        self.baseline = baseline
        self.baseline_digest = baseline_digest or baseline.digest()
        self.accuracy_tolerance = accuracy_tolerance
        self.retention_tolerance = retention_tolerance
        self.compute_match_tolerance = compute_match_tolerance

    def _run_arm(
        self,
        name: str,
        config: IntegrationConfig,
        evaluate: EvaluateFn,
        *,
        budget: Optional[int],
        seed: int,
    ) -> ArmResult:
        config.require_valid()
        cpu_start = time.process_time()
        wall_start = time.perf_counter()
        outcome = evaluate(config, budget, seed)
        wall = time.perf_counter() - wall_start
        cpu = time.process_time() - cpu_start
        peak_rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if outcome.total_operations <= 0:
            raise ValueError(
                f"arm {name}: evaluator reported no operation counts; "
                "compute matching cannot be verified"
            )
        return ArmResult(
            name=name,
            config_digest=config.digest(),
            accuracy=outcome.accuracy,
            retention=outcome.retention,
            compute_units=float(outcome.total_operations),
            cpu_seconds=cpu,
            wall_seconds=wall,
            peak_rss_kb=int(peak_rss_kb),
            operation_counts=dict(outcome.operation_counts),
            seed=seed,
            extra=dict(outcome.extra),
            mechanisms=[m.value for m in Mechanism if config.is_enabled(m)],
        )

    def judge(
        self,
        candidate: ArmResult,
        baseline: ArmResult,
        matched: ArmResult,
    ) -> ArmResult:
        """Strict superiority over BOTH baselines; regression => rejection."""
        reasons: List[str] = []
        if candidate.total_operations > 0:
            ratio = matched.total_operations / candidate.total_operations
            if abs(ratio - 1.0) > self.compute_match_tolerance:
                reasons.append(
                    f"compute matching failed: matched baseline consumed "
                    f"{matched.total_operations} ops vs candidate "
                    f"{candidate.total_operations} (ratio {ratio:.3f}, "
                    f"tolerance {self.compute_match_tolerance})"
                )
        if candidate.accuracy <= baseline.accuracy + self.accuracy_tolerance:
            reasons.append(
                f"does not beat original baseline: {candidate.accuracy:.4f} "
                f"<= {baseline.accuracy:.4f}"
            )
        if candidate.accuracy <= matched.accuracy + self.accuracy_tolerance:
            reasons.append(
                f"does not beat compute-matched baseline: "
                f"{candidate.accuracy:.4f} <= {matched.accuracy:.4f}"
            )
        if candidate.retention < baseline.retention - self.retention_tolerance:
            reasons.append(
                f"retention regression: {candidate.retention:.4f} < "
                f"{baseline.retention:.4f} - {self.retention_tolerance}"
            )
        candidate.reasons = reasons
        candidate.verdict = "rejected" if reasons else "accepted"
        return candidate

    def run_ablation(
        self,
        evaluate: EvaluateFn,
        *,
        mechanisms: Optional[Sequence[Mechanism]] = None,
        combined: Optional[IntegrationConfig] = None,
        seed: int = 0,
    ) -> ValidationReceipt:
        mechanisms = list(mechanisms or Mechanism)
        arms: List[ArmResult] = []
        baseline_arm = self._run_arm(
            "baseline", self.baseline, evaluate, budget=None, seed=seed
        )
        baseline_arm.verdict = "baseline"
        arms.append(baseline_arm)
        candidates: List[ArmResult] = []
        for mechanism in mechanisms:
            config = IntegrationConfig.from_dict(self.baseline.to_dict())
            config.enable(mechanism)
            if mechanism in (
                Mechanism.RECURSIVE_REASONING,
                Mechanism.ADAPTIVE_COMPUTATION,
            ):
                config.experimental_acknowledged = True
            # Adaptive halting has no standalone semantic arm. Evaluate
            # the actual dependency combination and name it accordingly.
            name = f"only_{mechanism.value}"
            if mechanism is Mechanism.ADAPTIVE_COMPUTATION:
                config.enable(Mechanism.RECURSIVE_REASONING)
                name = "recursive_plus_adaptive_computation"
            arm = self._run_arm(
                name, config, evaluate, budget=None, seed=seed
            )
            candidates.append(arm)
            arms.append(arm)
        if combined is not None:
            combined_arm = self._run_arm(
                "combined", combined, evaluate, budget=None, seed=seed
            )
            candidates.append(combined_arm)
            arms.append(combined_arm)
        target = max(c.total_operations for c in candidates) if candidates else 0
        matched_arm = self._run_arm(
            "compute_matched_baseline",
            self.baseline,
            evaluate,
            budget=target,
            seed=seed,
        )
        matched_arm.verdict = "baseline"
        arms.append(matched_arm)
        for candidate in candidates:
            if matched_arm.total_operations != candidate.total_operations:
                dedicated = self._run_arm(
                    f"compute_matched_for_{candidate.name}",
                    self.baseline,
                    evaluate,
                    budget=candidate.total_operations,
                    seed=seed,
                )
                dedicated.verdict = "baseline"
                arms.append(dedicated)
                self.judge(candidate, baseline_arm, dedicated)
            else:
                self.judge(candidate, baseline_arm, matched_arm)
        return ValidationReceipt(baseline_digest=self.baseline_digest, arms=arms)

    def evaluate_candidate(
        self,
        name: str,
        config: IntegrationConfig,
        evaluate: EvaluateFn,
        *,
        seed: int,
        baseline_arm: Optional[ArmResult] = None,
    ) -> ArmResult:
        """Judge one hypothesis candidate against original + matched
        baselines for one seed, with early rejection before compute."""
        reasons = early_rejection_reasons(config)
        if reasons:
            arm = ArmResult(
                name=name, config_digest=config.digest(), accuracy=0.0,
                retention=0.0, compute_units=0.0, seed=seed,
                verdict="rejected", reasons=reasons,
            )
            return arm
        if baseline_arm is None:
            baseline_arm = self._run_arm(
                "baseline", self.baseline, evaluate, budget=None, seed=seed
            )
            baseline_arm.verdict = "baseline"
        candidate = self._run_arm(name, config, evaluate, budget=None, seed=seed)
        matched = self._run_arm(
            f"compute_matched_for_{name}", self.baseline, evaluate,
            budget=candidate.total_operations, seed=seed,
        )
        matched.verdict = "baseline"
        candidate.extra["matched_accuracy"] = matched.accuracy
        candidate.extra["matched_operations"] = float(matched.total_operations)
        candidate.extra["baseline_accuracy"] = baseline_arm.accuracy
        return self.judge(candidate, baseline_arm, matched)

    def run_multi_seed(
        self,
        evaluate: EvaluateFn,
        *,
        combined: IntegrationConfig,
        seeds: Sequence[int],
        mechanisms: Optional[Sequence[Mechanism]] = None,
    ) -> dict:
        """Independent-seed evaluation.  Acceptance requires strict
        superiority over both baselines on EVERY seed."""
        if len(seeds) < 2:
            raise ValueError("multi-seed superiority requires at least 2 seeds")
        per_seed: Dict[int, ValidationReceipt] = {}
        for seed in seeds:
            per_seed[seed] = self.run_ablation(
                evaluate, mechanisms=mechanisms, combined=combined, seed=seed
            )
        summary: Dict[str, dict] = {}
        arm_names = [a.name for a in per_seed[seeds[0]].arms]
        for name in arm_names:
            rows = [
                next(a for a in per_seed[s].arms if a.name == name) for s in seeds
            ]
            verdicts = [r.verdict for r in rows]
            summary[name] = {
                "accuracy_mean": statistics.fmean(r.accuracy for r in rows),
                "accuracy_per_seed": [r.accuracy for r in rows],
                "retention_mean": statistics.fmean(r.retention for r in rows),
                "operations_mean": statistics.fmean(
                    r.total_operations for r in rows
                ),
                "cpu_seconds_mean": statistics.fmean(r.cpu_seconds for r in rows),
                "wall_seconds_mean": statistics.fmean(
                    r.wall_seconds for r in rows
                ),
                "verdicts_per_seed": verdicts,
                "accepted_all_seeds": all(v == "accepted" for v in verdicts),
            }
        return {
            "seeds": list(seeds),
            "per_seed": {
                str(s): json.loads(r.to_json()) for s, r in per_seed.items()
            },
            "summary": summary,
            "acceptance_rule": (
                "strict superiority over original and compute-matched "
                "baselines on every independent seed, retention within "
                "tolerance, compute matching verified by operation counts"
            ),
        }


def early_rejection_reasons(
    config: IntegrationConfig,
    *,
    train_ids: Optional[Set[str]] = None,
    eval_ids: Optional[Set[str]] = None,
) -> List[str]:
    """Scientifically-invalid candidates are rejected before any compute:
    config conflicts, rejected mechanisms without acknowledgement, and
    train/eval leakage."""
    reasons = [
        f"{c.code}: {c.message}"
        for c in config.conflicts()
        if c.severity == "error"
    ]
    if train_ids is not None and eval_ids is not None:
        overlap = train_ids & eval_ids
        if overlap:
            reasons.append(
                f"train_eval_leakage: {len(overlap)} overlapping sample ids"
            )
    return reasons
