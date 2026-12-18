"""Intelligence Failure-Analysis Engine.

Diagnoses WHY a model fails on verifiable tasks using measurable diagnostic
interventions, matched controls, and counterfactual tests rather than
speculative heuristics.

Distinguishes all 11 required failure categories:
  1. missing_primitive_knowledge
  2. incorrect_reasoning
  3. memory_failure
  4. retrieval_failure
  5. premature_conclusion
  6. incorrect_intermediate_calculation
  7. poor_generalization
  8. contextual_interference
  9. catastrophic_forgetting
 10. calibration_failure
 11. computational_limitation

SCIENTIFIC GUARD: Classifications are reported as measurable diagnostic
hypotheses (`causal_proof_claimed=False`) backed by intervention deltas, never
as proven causal explanations without independent confirmatory experiments.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

from .contracts import ResearchHypothesis, require, stable_digest
from .curriculum import CurriculumEngine, CurriculumTask, normalize_answer

FAILURE_MODES: Tuple[str, ...] = (
    "missing_primitive_knowledge",
    "incorrect_reasoning",
    "memory_failure",
    "retrieval_failure",
    "premature_conclusion",
    "incorrect_intermediate_calculation",
    "poor_generalization",
    "contextual_interference",
    "catastrophic_forgetting",
    "calibration_failure",
    "computational_limitation",
)

# Maps diagnostic failure modes to candidate neural / learning interventions
_INTERVENTION_MAP: Dict[str, Tuple[str, Dict[str, Any]]] = {
    "missing_primitive_knowledge": ("curriculum_primitive_first", {"complexity": 1, "trace_supervision": True}),
    "incorrect_reasoning": ("cognitive_extension", {"component": "hierarchical_reasoning", "coarse_dim": 24}),
    "memory_failure": ("cognitive_extension", {"component": "working_memory", "state_dim": 24}),
    "retrieval_failure": ("cognitive_extension", {"component": "learned_latent_addressing", "rank": 24, "slots": 6}),
    "premature_conclusion": ("cognitive_extension", {"component": "dynamic_computational_depth", "max_passes": 3}),
    "incorrect_intermediate_calculation": ("cognitive_extension", {"component": "intermediate_state_retention", "rank": 24}),
    "poor_generalization": ("curriculum_ood_counterfactual", {"counterfactual_mix": 0.35, "trace_supervision": True}),
    "contextual_interference": ("cognitive_extension", {"component": "selective_attention", "attn_dim": 24}),
    "catastrophic_forgetting": ("continual_replay_protection", {"component": "continual_learning", "replay_ratio": 0.5}),
    "calibration_failure": ("cognitive_extension", {"component": "confidence_estimation", "hidden_dim": 24}),
    "computational_limitation": ("progressive_expansion", {"expansion_kind": "residual_branch", "rank": 16}),
}


@dataclass(frozen=True)
class DiagnosticObservation:
    """Single task evaluation record enriched with confidence, length, and probes."""

    task: CurriculumTask
    prediction: str
    correct: bool
    confidence: float
    generated_tokens: int
    expected_tokens: int
    counterfactual_correct: Optional[bool] = None
    primitive_accuracy: Optional[float] = None
    hinted_correct: Optional[bool] = None
    distractor_correct: Optional[bool] = None
    prior_accuracy: Optional[float] = None
    budget_exhausted: bool = False


@dataclass
class FailureBreakdown:
    failure_mode: str
    count: int
    rate: float
    evidence_metric: str
    evidence_value: float
    causal_proof_claimed: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CapabilityProfile:
    """Structured per-domain capability and failure profile with recommendations."""

    profile_id: str
    domain_accuracy: Dict[str, float]
    domain_counts: Dict[str, int]
    weakest_domain: str
    weakest_accuracy: float
    failure_breakdowns: List[FailureBreakdown]
    calibration_ece: float
    counterfactual_consistency: float
    ood_generalization_gap: float
    retention_delta: float
    recommendations: List[ResearchHypothesis]
    causal_proof_claimed: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "domain_accuracy": self.domain_accuracy,
            "domain_counts": self.domain_counts,
            "weakest_domain": self.weakest_domain,
            "weakest_accuracy": self.weakest_accuracy,
            "failure_breakdowns": [fb.to_dict() for fb in self.failure_breakdowns],
            "calibration_ece": self.calibration_ece,
            "counterfactual_consistency": self.counterfactual_consistency,
            "ood_generalization_gap": self.ood_generalization_gap,
            "retention_delta": self.retention_delta,
            "recommendations": [r.to_dict() for r in self.recommendations],
            "causal_proof_claimed": self.causal_proof_claimed,
        }


PredictFn = Callable[[str], Tuple[str, float, int]]


def compute_ece(confidences: Sequence[float], corrects: Sequence[bool], bins: int = 10) -> float:
    """Expected Calibration Error (ECE) across uniform probability bins."""
    if not confidences:
        return 0.0
    require(len(confidences) == len(corrects), "confidences/corrects length mismatch")
    n = len(confidences)
    ece = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idxs = [i for i, c in enumerate(confidences) if (lo <= c < hi) or (b == bins - 1 and c == 1.0)]
        if not idxs:
            continue
        avg_conf = sum(confidences[i] for i in idxs) / len(idxs)
        avg_acc = sum(1.0 for i in idxs if corrects[i]) / len(idxs)
        ece += (len(idxs) / n) * abs(avg_acc - avg_conf)
    return float(ece)


class FailureAnalysisEngine:
    """Runs diagnostic interventions and matched controls to classify model failures."""

    def __init__(self, curriculum: Optional[CurriculumEngine] = None) -> None:
        self.curriculum = curriculum or CurriculumEngine()

    def classify_observation(self, obs: DiagnosticObservation) -> str:
        """Assign the primary diagnostic failure hypothesis for an incorrect observation.

        Uses measurable intervention deltas rather than text heuristics alone.
        """
        require(not obs.correct, "classify_observation expects an incorrect observation")

        if obs.budget_exhausted:
            return "computational_limitation"

        if obs.prior_accuracy is not None and obs.prior_accuracy >= 0.70:
            return "catastrophic_forgetting"

        if obs.generated_tokens < max(1, obs.expected_tokens // 2):
            return "premature_conclusion"

        if obs.task.is_ood_structure:
            return "poor_generalization"

        if obs.distractor_correct is False and obs.hinted_correct is True:
            return "contextual_interference"

        if obs.task.domain in ("contextual", "conflicting"):
            if obs.hinted_correct is True:
                return "retrieval_failure"
            return "memory_failure"

        if obs.primitive_accuracy is not None and obs.primitive_accuracy < 0.50:
            return "missing_primitive_knowledge"

        if obs.task.domain in ("arithmetic", "symbolic", "temporal", "trading", "uncertainty"):
            if obs.hinted_correct is True:
                return "incorrect_intermediate_calculation"
            if obs.confidence >= 0.85:
                return "calibration_failure"
            return "incorrect_intermediate_calculation"

        if obs.confidence >= 0.85 and obs.counterfactual_correct is False:
            return "calibration_failure"

        if obs.counterfactual_correct is False:
            return "incorrect_reasoning"

        return "incorrect_reasoning"

    def run_diagnostic_probes(
        self,
        predict_fn: PredictFn,
        tasks: Sequence[CurriculumTask],
        *,
        prior_domain_accuracy: Optional[Dict[str, float]] = None,
        run_interventions: bool = True,
    ) -> List[DiagnosticObservation]:
        """Execute base, counterfactual, hint, and distractor diagnostic probes."""
        require(len(tasks) > 0, "At least one task is required for diagnostics")
        prior_domain_accuracy = prior_domain_accuracy or {}
        primitive_hits: Dict[str, List[bool]] = {}
        raw_rows: List[Tuple[CurriculumTask, str, bool, float, int]] = []

        for task in tasks:
            pred, conf, gen_toks = predict_fn(task.prompt)
            ok = task.verify(pred)
            raw_rows.append((task, pred, ok, float(max(0.0, min(1.0, conf))), int(gen_toks)))
            if task.complexity == 1 and not task.is_ood_structure:
                primitive_hits.setdefault(task.domain, []).append(ok)

        prim_acc = {
            dom: (sum(vals) / len(vals)) for dom, vals in primitive_hits.items() if vals
        }

        observations: List[DiagnosticObservation] = []
        for task, pred, ok, conf, gen_toks in raw_rows:
            cf_ok: Optional[bool] = None
            hint_ok: Optional[bool] = None
            dist_ok: Optional[bool] = None

            if run_interventions:
                cf_task = self.curriculum.generate_counterfactual(task)
                cf_pred, _, _ = predict_fn(cf_task.prompt)
                cf_ok = cf_task.verify(cf_pred)

                if not ok:
                    # Matched diagnostic hint intervention: prepend partial intermediate trace
                    hint_prompt = f"HINT[{task.trace[:24]}] {task.prompt}"
                    h_pred, _, _ = predict_fn(hint_prompt)
                    hint_ok = task.verify(h_pred)

                    # Distractor intervention: prepend irrelevant key-value noise
                    dist_prompt = f"NOISE[X9=99; Y8=88] {task.prompt}"
                    d_pred, _, _ = predict_fn(dist_prompt)
                    dist_ok = task.verify(d_pred)

            exp_toks = max(1, len(normalize_answer(task.answer)))
            observations.append(
                DiagnosticObservation(
                    task=task,
                    prediction=pred,
                    correct=ok,
                    confidence=conf,
                    generated_tokens=gen_toks,
                    expected_tokens=exp_toks,
                    counterfactual_correct=cf_ok,
                    primitive_accuracy=prim_acc.get(task.domain),
                    hinted_correct=hint_ok,
                    distractor_correct=dist_ok,
                    prior_accuracy=prior_domain_accuracy.get(task.domain),
                )
            )
        return observations

    def analyze(
        self,
        observations: Sequence[DiagnosticObservation],
        *,
        prior_retention_accuracy: Optional[float] = None,
        current_retention_accuracy: Optional[float] = None,
    ) -> CapabilityProfile:
        """Build a structured capability profile and falsifiable research hypotheses."""
        require(len(observations) > 0, "Cannot analyze empty observations")

        by_domain_hits: Dict[str, int] = {}
        by_domain_tot: Dict[str, int] = {}
        failure_counts: Dict[str, int] = {m: 0 for m in FAILURE_MODES}
        in_dist_hits, in_dist_tot = 0, 0
        ood_hits, ood_tot = 0, 0
        cf_both, cf_tot = 0, 0
        confidences: List[float] = []
        corrects: List[bool] = []
        incorrect_total = 0

        for obs in observations:
            dom = obs.task.domain
            by_domain_tot[dom] = by_domain_tot.get(dom, 0) + 1
            if obs.correct:
                by_domain_hits[dom] = by_domain_hits.get(dom, 0) + 1
            else:
                incorrect_total += 1
                mode = self.classify_observation(obs)
                failure_counts[mode] += 1

            if obs.task.is_ood_structure:
                ood_tot += 1
                ood_hits += int(obs.correct)
            else:
                in_dist_tot += 1
                in_dist_hits += int(obs.correct)

            if obs.counterfactual_correct is not None:
                cf_tot += 1
                if obs.correct and obs.counterfactual_correct:
                    cf_both += 1

            confidences.append(obs.confidence)
            corrects.append(obs.correct)

        domain_acc = {d: by_domain_hits.get(d, 0) / by_domain_tot[d] for d in sorted(by_domain_tot)}
        weakest_domain = min(sorted(domain_acc), key=lambda d: domain_acc[d])
        weakest_acc = domain_acc[weakest_domain]

        ece = compute_ece(confidences, corrects)
        if ece >= 0.25 and incorrect_total > 0 and failure_counts["calibration_failure"] == 0:
            failure_counts["calibration_failure"] = max(1, int(round(ece * incorrect_total * 0.25)))

        retention_delta = 0.0
        if prior_retention_accuracy is not None and current_retention_accuracy is not None:
            retention_delta = float(current_retention_accuracy - prior_retention_accuracy)
            if retention_delta < -0.05:
                failure_counts["catastrophic_forgetting"] = max(1, failure_counts["catastrophic_forgetting"])

        ood_gap = (in_dist_hits / in_dist_tot - ood_hits / ood_tot) if (in_dist_tot and ood_tot) else 0.0
        cf_consistency = (cf_both / cf_tot) if cf_tot else 0.0

        denom = max(incorrect_total, 1)
        breakdowns = [
            FailureBreakdown(
                failure_mode=m,
                count=failure_counts[m],
                rate=round(failure_counts[m] / denom, 4),
                evidence_metric="diagnostic_intervention_share",
                evidence_value=round(failure_counts[m] / denom, 4),
                causal_proof_claimed=False,
            )
            for m in FAILURE_MODES
            if failure_counts[m] > 0
        ]
        breakdowns.sort(key=lambda x: (-x.count, x.failure_mode))

        recommendations = self._build_recommendations(weakest_domain, weakest_acc, breakdowns, ece)
        profile_id = stable_digest([domain_acc, [b.to_dict() for b in breakdowns], round(ece, 5)])
        return CapabilityProfile(
            profile_id=profile_id,
            domain_accuracy=domain_acc,
            domain_counts=by_domain_tot,
            weakest_domain=weakest_domain,
            weakest_accuracy=weakest_acc,
            failure_breakdowns=breakdowns,
            calibration_ece=round(ece, 5),
            counterfactual_consistency=round(cf_consistency, 5),
            ood_generalization_gap=round(ood_gap, 5),
            retention_delta=round(retention_delta, 5),
            recommendations=recommendations,
            causal_proof_claimed=False,
        )

    def _build_recommendations(
        self,
        weakest_domain: str,
        weakest_acc: float,
        breakdowns: Sequence[FailureBreakdown],
        ece: float,
    ) -> List[ResearchHypothesis]:
        recs: List[ResearchHypothesis] = []
        top_modes = [b.failure_mode for b in breakdowns[:3]] or ["missing_primitive_knowledge"]
        for idx, mode in enumerate(top_modes):
            kind, spec = _INTERVENTION_MAP[mode]
            hyp_id = stable_digest([weakest_domain, mode, kind, spec, idx])[:16]
            recs.append(
                ResearchHypothesis(
                    hypothesis_id=f"hyp-{hyp_id}",
                    target_domain=weakest_domain,
                    failure_mode=mode,
                    intervention_kind=kind,
                    intervention_spec=dict(spec),
                    control_spec={"kind": "matched_compute_baseline", "mode": "fast"},
                    expected_metric=f"heldout_accuracy:{weakest_domain}",
                    minimum_gain=0.05 if weakest_acc < 0.90 else 0.01,
                    max_retention_drop=0.02,
                    evidence_basis="diagnostic_intervention_not_proven_cause",
                    rationale=(
                        f"Domain '{weakest_domain}' accuracy is {weakest_acc:.3f} with diagnostic "
                        f"signal '{mode}' (ECE={ece:.3f}); test '{kind}' against matched control."
                    ),
                )
            )
        return recs
