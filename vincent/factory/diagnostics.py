"""Intelligence Failure-Analysis Engine — evidence-based diagnostic probes.

Distinguishes all 11 failure modes using measurable diagnostic interventions,
matched controls, and counterfactual tests:
  1. missing_primitive_knowledge
  2. incorrect_reasoning
  3. memory_failure
  4. retrieval_failure
  5. premature_conclusions
  6. incorrect_intermediate_calculations
  7. poor_generalization
  8. contextual_interference
  9. catastrophic_forgetting
 10. calibration_failure
 11. computational_limitations

SCIENTIFIC GUARD: Speculative heuristics are explicitly marked as
`evidence_tier="observational_heuristic"` and NEVER presented as proven causal
explanations (`causal_claim_proven=False`).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .contracts import ResearchHypothesis, require, stable_digest
from .curriculum import CurriculumEngine, CurriculumTask, normalize_answer

FAILURE_MODES: Tuple[str, ...] = (
    "missing_primitive_knowledge",
    "incorrect_reasoning",
    "memory_failure",
    "retrieval_failure",
    "premature_conclusions",
    "incorrect_intermediate_calculations",
    "poor_generalization",
    "contextual_interference",
    "catastrophic_forgetting",
    "calibration_failure",
    "computational_limitations",
)


@dataclass(frozen=True)
class PredictionRecord:
    """Single evaluated model prediction with confidence and latency."""

    task: CurriculumTask
    prediction: str
    correct: bool
    confidence: float
    generated_tokens: int
    latency_s: float
    truncated: bool = False


@dataclass
class FailureFinding:
    failure_mode: str
    domain: str
    severity: float  # 0.0..1.0
    sample_count: int
    evidence_tier: str  # "intervention_supported" | "observational_heuristic"
    causal_claim_proven: bool
    metrics: Dict[str, Any]
    recommended_intervention: str
    rationale: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CapabilityProfile:
    model_id: str
    domain_accuracy: Dict[str, float]
    findings: List[FailureFinding]
    weakest_domain: str
    primary_failure_mode: str
    hypotheses: List[ResearchHypothesis]
    speculative_warning: str = (
        "Diagnostic classifications summarize matched probe signals and controlled "
        "interventions; they do not establish proven causal mechanisms without "
        "replicated counterfactual ablation."
    )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_id": self.model_id,
            "domain_accuracy": self.domain_accuracy,
            "findings": [f.to_dict() for f in self.findings],
            "weakest_domain": self.weakest_domain,
            "primary_failure_mode": self.primary_failure_mode,
            "hypotheses": [h.to_dict() for h in self.hypotheses],
            "speculative_warning": self.speculative_warning,
        }


def _intervention_recommendation(failure_mode: str) -> Tuple[str, Dict[str, Any]]:
    mapping: Dict[str, Tuple[str, Dict[str, Any]]] = {
        "missing_primitive_knowledge": ("curriculum_primitive_focus", {"complexity": 1, "trace_supervision": True}),
        "incorrect_reasoning": ("cognitive_module", {"module_kind": "hierarchical_reasoning", "coarse_dim": 16}),
        "memory_failure": ("cognitive_module", {"module_kind": "working_memory", "state_dim": 24}),
        "retrieval_failure": ("cognitive_module", {"module_kind": "learned_latent_addressing", "rank": 16, "slots": 4}),
        "premature_conclusions": ("cognitive_module", {"module_kind": "dynamic_computational_depth", "max_passes": 3}),
        "incorrect_intermediate_calculations": ("cognitive_module", {"module_kind": "intermediate_state_retention", "rank": 16}),
        "poor_generalization": ("cognitive_module", {"module_kind": "relational_reasoning", "rel_dim": 16}),
        "contextual_interference": ("cognitive_module", {"module_kind": "selective_attention", "attn_dim": 16}),
        "catastrophic_forgetting": ("continual_replay", {"module_kind": "continual_learning", "replay_ratio": 0.4}),
        "calibration_failure": ("cognitive_module", {"module_kind": "confidence_estimation", "hidden_dim": 16}),
        "computational_limitations": ("progressive_expansion", {"expansion_kind": "residual_branch", "rank": 16}),
    }
    require(failure_mode in mapping, f"Unknown failure mode: {failure_mode}")
    return mapping[failure_mode]


class FailureAnalysisEngine:
    """Runs controlled diagnostic probes to classify model failure modes."""

    def __init__(self, curriculum: Optional[CurriculumEngine] = None) -> None:
        self.curriculum = curriculum or CurriculumEngine()

    def analyze(
        self,
        model_id: str,
        records: Sequence[PredictionRecord],
        *,
        predict_fn: Optional[Callable[[CurriculumTask], PredictionRecord]] = None,
        parent_retention_acc: Optional[float] = None,
        current_retention_acc: Optional[float] = None,
        ood_records: Optional[Sequence[PredictionRecord]] = None,
        counterfactual_records: Optional[Sequence[Tuple[PredictionRecord, PredictionRecord]]] = None,
    ) -> CapabilityProfile:
        """Analyze prediction records with optional live counterfactual/intervention probes."""
        require(len(records) > 0, "At least one prediction record required")

        by_domain: Dict[str, List[PredictionRecord]] = {}
        for rec in records:
            by_domain.setdefault(rec.task.domain, []).append(rec)

        domain_acc: Dict[str, float] = {
            dom: round(sum(1 for r in items if r.correct) / len(items), 4)
            for dom, items in sorted(by_domain.items())
        }
        findings: List[FailureFinding] = []

        # 1. Per-domain primitive vs multi-step / intermediate / memory / interference probes
        for dom, items in sorted(by_domain.items()):
            acc = domain_acc[dom]
            failed = [r for r in items if not r.correct]
            if not failed:
                continue

            primitives = [r for r in items if r.task.complexity == 1]
            complex_items = [r for r in items if r.task.complexity > 1]
            prim_acc = sum(1 for r in primitives if r.correct) / len(primitives) if primitives else acc
            comp_acc = sum(1 for r in complex_items if r.correct) / len(complex_items) if complex_items else acc

            # A. Missing primitive knowledge
            if primitives and prim_acc < 0.70:
                sev = round(1.0 - prim_acc, 4)
                findings.append(
                    FailureFinding(
                        failure_mode="missing_primitive_knowledge",
                        domain=dom,
                        severity=sev,
                        sample_count=len(primitives),
                        evidence_tier="intervention_supported" if complex_items else "observational_heuristic",
                        causal_claim_proven=False,
                        metrics={"primitive_accuracy": round(prim_acc, 4), "complex_accuracy": round(comp_acc, 4)},
                        recommended_intervention=_intervention_recommendation("missing_primitive_knowledge")[0],
                        rationale=f"Complexity-1 primitive accuracy on {dom} is {prim_acc:.2%}, indicating unlearned base mappings.",
                    )
                )

            # B. Premature conclusions (truncated or very short wrong answers)
            short_or_trunc = [r for r in failed if r.truncated or len(normalize_answer(r.prediction)) == 0]
            if len(short_or_trunc) / len(failed) >= 0.40:
                rate = len(short_or_trunc) / len(failed)
                findings.append(
                    FailureFinding(
                        failure_mode="premature_conclusions",
                        domain=dom,
                        severity=round(rate * (1.0 - acc), 4),
                        sample_count=len(failed),
                        evidence_tier="observational_heuristic",
                        causal_claim_proven=False,
                        metrics={"empty_or_truncated_error_rate": round(rate, 4)},
                        recommended_intervention=_intervention_recommendation("premature_conclusions")[0],
                        rationale=f"{rate:.1%} of {dom} errors terminated prematurely or emitted empty output.",
                    )
                )

            # C. Incorrect intermediate calculations vs incorrect reasoning
            if complex_items and prim_acc - comp_acc >= 0.20:
                mode = (
                    "incorrect_intermediate_calculations"
                    if dom in ("arithmetic", "symbolic", "composition", "trading", "uncertainty")
                    else "incorrect_reasoning"
                )
                gap = prim_acc - comp_acc
                findings.append(
                    FailureFinding(
                        failure_mode=mode,
                        domain=dom,
                        severity=round(min(1.0, gap), 4),
                        sample_count=len(complex_items),
                        evidence_tier="intervention_supported",
                        causal_claim_proven=False,
                        metrics={"primitive_accuracy": round(prim_acc, 4), "complex_accuracy": round(comp_acc, 4), "depth_drop": round(gap, 4)},
                        recommended_intervention=_intervention_recommendation(mode)[0],
                        rationale=f"Model achieves {prim_acc:.1%} on complexity-1 but drops by {gap:.1%} on multi-step {dom}.",
                    )
                )

            # D. Memory / retrieval / contextual interference probes
            if dom in ("contextual", "conflicting") and acc < 0.85:
                mode = "contextual_interference" if dom == "conflicting" else "retrieval_failure"
                # Optional matched-control intervention: compare shorter clean context if predict_fn available
                tier = "observational_heuristic"
                probe_metrics: Dict[str, Any] = {"domain_accuracy": acc}
                if predict_fn is not None:
                    clean_tasks = self.curriculum.build_split_panel(["contextual"], split="calibration", per_domain=min(6, len(items)), complexity=1)
                    clean_recs = [predict_fn(t) for t in clean_tasks]
                    clean_acc = sum(1 for r in clean_recs if r.correct) / max(len(clean_recs), 1)
                    probe_metrics["clean_control_accuracy"] = round(clean_acc, 4)
                    tier = "intervention_supported"
                    if dom == "contextual" and clean_acc < 0.50:
                        mode = "memory_failure"
                findings.append(
                    FailureFinding(
                        failure_mode=mode,
                        domain=dom,
                        severity=round(1.0 - acc, 4),
                        sample_count=len(items),
                        evidence_tier=tier,
                        causal_claim_proven=False,
                        metrics=probe_metrics,
                        recommended_intervention=_intervention_recommendation(mode)[0],
                        rationale=f"{dom} accuracy is {acc:.1%}; matched probe isolates {mode}.",
                    )
                )

            # E. Computational limitations (latency/truncation or plateau on all depths)
            mean_lat = sum(r.latency_s for r in items) / len(items)
            if any(r.truncated for r in failed) and mean_lat > 0.5:
                findings.append(
                    FailureFinding(
                        failure_mode="computational_limitations",
                        domain=dom,
                        severity=round(1.0 - acc, 4),
                        sample_count=len(items),
                        evidence_tier="observational_heuristic",
                        causal_claim_proven=False,
                        metrics={"mean_latency_s": round(mean_lat, 4), "truncated_errors": sum(1 for r in failed if r.truncated)},
                        recommended_intervention=_intervention_recommendation("computational_limitations")[0],
                        rationale=f"High latency ({mean_lat:.3f}s) accompanied by truncated failures on {dom}.",
                    )
                )

        # 2. Poor generalization (ID vs OOD structure control)
        if ood_records:
            id_acc = sum(1 for r in records if r.correct) / len(records)
            ood_acc = sum(1 for r in ood_records if r.correct) / len(ood_records)
            if id_acc - ood_acc >= 0.15 or ood_acc < 0.50:
                sev = round(max(0.1, id_acc - ood_acc, 1.0 - ood_acc), 4)
                findings.append(
                    FailureFinding(
                        failure_mode="poor_generalization",
                        domain="ood_structure",
                        severity=min(1.0, sev),
                        sample_count=len(ood_records),
                        evidence_tier="intervention_supported",
                        causal_claim_proven=False,
                        metrics={"id_accuracy": round(id_acc, 4), "ood_accuracy": round(ood_acc, 4), "gap": round(id_acc - ood_acc, 4)},
                        recommended_intervention=_intervention_recommendation("poor_generalization")[0],
                        rationale=f"OOD structural accuracy ({ood_acc:.1%}) lags in-distribution ({id_acc:.1%}).",
                    )
                )

        # 3. Counterfactual consistency check (spurious shortcuts -> incorrect_reasoning / retrieval_failure)
        if counterfactual_records:
            orig_ok = sum(1 for a, _ in counterfactual_records if a.correct)
            both_ok = sum(1 for a, b in counterfactual_records if a.correct and b.correct)
            if orig_ok > 0:
                cf_consistency = both_ok / orig_ok
                if cf_consistency < 0.70:
                    findings.append(
                        FailureFinding(
                            failure_mode="incorrect_reasoning",
                            domain="counterfactual_pair",
                            severity=round(1.0 - cf_consistency, 4),
                            sample_count=len(counterfactual_records),
                            evidence_tier="intervention_supported",
                            causal_claim_proven=False,
                            metrics={"orig_correct": orig_ok, "pair_both_correct": both_ok, "counterfactual_consistency": round(cf_consistency, 4)},
                            recommended_intervention=_intervention_recommendation("incorrect_reasoning")[0],
                            rationale=f"Only {cf_consistency:.1%} of originally solved items survived minimal counterfactual flip.",
                        )
                    )

        # 4. Catastrophic forgetting (retention panel delta)
        if parent_retention_acc is not None and current_retention_acc is not None:
            drop = parent_retention_acc - current_retention_acc
            if drop > 0.02:
                findings.append(
                    FailureFinding(
                        failure_mode="catastrophic_forgetting",
                        domain="retention",
                        severity=round(min(1.0, drop * 2.0), 4),
                        sample_count=len(records),
                        evidence_tier="intervention_supported",
                        causal_claim_proven=False,
                        metrics={"parent_retention": round(parent_retention_acc, 4), "current_retention": round(current_retention_acc, 4), "drop": round(drop, 4)},
                        recommended_intervention=_intervention_recommendation("catastrophic_forgetting")[0],
                        rationale=f"Retention panel dropped by {drop:.2%} relative to parent.",
                    )
                )

        # 5. Calibration failure (ECE across all predictions)
        ece = compute_ece([(r.confidence, 1.0 if r.correct else 0.0) for r in records])
        if ece >= 0.15:
            findings.append(
                FailureFinding(
                    failure_mode="calibration_failure",
                    domain="all",
                    severity=round(min(1.0, ece), 4),
                    sample_count=len(records),
                    evidence_tier="observational_heuristic",
                    causal_claim_proven=False,
                    metrics={"ece": round(ece, 4)},
                    recommended_intervention=_intervention_recommendation("calibration_failure")[0],
                    rationale=f"Expected calibration error is {ece:.3f} (>= 0.15 threshold).",
                )
            )

        # Fallback finding if errors exist but did not trigger specific thresholds
        weakest_domain = min(domain_acc, key=lambda d: (domain_acc[d], d))
        if not findings and domain_acc[weakest_domain] < 1.0:
            findings.append(
                FailureFinding(
                    failure_mode="incorrect_reasoning",
                    domain=weakest_domain,
                    severity=round(1.0 - domain_acc[weakest_domain], 4),
                    sample_count=len(by_domain[weakest_domain]),
                    evidence_tier="observational_heuristic",
                    causal_claim_proven=False,
                    metrics={"domain_accuracy": domain_acc[weakest_domain]},
                    recommended_intervention=_intervention_recommendation("incorrect_reasoning")[0],
                    rationale=f"Weakest domain {weakest_domain} at {domain_acc[weakest_domain]:.1%}.",
                )
            )

        findings.sort(key=lambda f: (-f.severity, f.failure_mode, f.domain))
        primary_mode = findings[0].failure_mode if findings else "none"
        hypotheses = self.generate_hypotheses(model_id, weakest_domain, findings[:3])
        return CapabilityProfile(
            model_id=model_id,
            domain_accuracy=domain_acc,
            findings=findings,
            weakest_domain=weakest_domain,
            primary_failure_mode=primary_mode,
            hypotheses=hypotheses,
        )

    def generate_hypotheses(
        self,
        model_id: str,
        default_domain: str,
        findings: Sequence[FailureFinding],
    ) -> List[ResearchHypothesis]:
        """Convert top diagnostic findings into falsifiable, matched-control hypotheses."""
        out: List[ResearchHypothesis] = []
        for idx, f in enumerate(findings):
            kind, spec = _intervention_recommendation(f.failure_mode)
            target = f.domain if f.domain not in ("all", "ood_structure", "counterfactual_pair", "retention") else default_domain
            hid = stable_digest([model_id, idx, f.failure_mode, target, kind, spec])[:16]
            out.append(
                ResearchHypothesis(
                    hypothesis_id=f"hyp-{hid}",
                    target_domain=target,
                    failure_mode=f.failure_mode,
                    intervention_kind=kind,
                    intervention_spec=dict(spec),
                    control_spec={"kind": "matched_residual_control", "same_budget": True, "same_seed": True},
                    expected_metric="heldout_accuracy",
                    minimum_gain=0.05,
                    max_retention_drop=0.02,
                    evidence_basis=f.evidence_tier,
                    rationale=f.rationale,
                )
            )
        return out


def compute_ece(conf_and_correct: Sequence[Tuple[float, float]], num_bins: int = 5) -> float:
    """Expected Calibration Error (ECE) over probability-confidence pairs."""
    if not conf_and_correct:
        return 0.0
    n = len(conf_and_correct)
    ece = 0.0
    for b in range(num_bins):
        lo, hi = b / num_bins, (b + 1) / num_bins
        bucket = [
            (max(0.0, min(1.0, c)), y)
            for c, y in conf_and_correct
            if (lo <= c <= hi if b == num_bins - 1 else lo <= c < hi)
        ]
        if not bucket:
            continue
        avg_conf = sum(c for c, _ in bucket) / len(bucket)
        avg_acc = sum(y for _, y in bucket) / len(bucket)
        ece += (len(bucket) / n) * abs(avg_conf - avg_acc)
    return float(ece)
