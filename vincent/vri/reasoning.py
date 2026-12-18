"""A. Scientific Reasoning Engine for Vincent Research Intelligence (VRI).

Performs evidence-driven scientific analysis without external LLM APIs:
  - Analyses VIF evaluation reports, diagnostic capability profiles, and memory records
  - Generates multiple competing falsifiable scientific hypotheses with uncertainty estimates
  - Strictly distinguishes correlational observations from causal intervention evidence
  - Detects contradictions across experimental records and surfaces unresolved questions
  - Identifies unexplored mechanism combinations and research opportunities
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .contracts import (
    EpistemicStatus,
    InventionKind,
    ScientificHypothesis,
    require,
    stable_digest,
)


@dataclass(frozen=True)
class ContradictionRecord:
    """Detected tension between two or more empirical outcomes."""

    contradiction_id: str
    mechanism_family: str
    domain: str
    positive_evidence_ids: Tuple[str, ...]
    negative_evidence_ids: Tuple[str, ...]
    magnitude_spread: float
    explanation_candidates: Tuple[str, ...]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ResearchOpportunity:
    """Identified gap or unexplored region in mechanism/domain space."""

    opportunity_id: str
    target_domain: str
    unexplored_mechanism_family: str
    estimated_information_gain: float
    rationale: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class EvidenceAnalysisReport:
    """Structured output of scientific evidence analysis."""

    analysis_id: str
    weakest_domain: str
    weakest_accuracy: float
    causal_classification: Dict[str, str]
    contradictions: List[ContradictionRecord]
    opportunities: List[ResearchOpportunity]
    unresolved_questions: List[str]
    competing_hypotheses: List[ScientificHypothesis]
    evidence_summary: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "analysis_id": self.analysis_id,
            "weakest_domain": self.weakest_domain,
            "weakest_accuracy": self.weakest_accuracy,
            "causal_classification": dict(self.causal_classification),
            "contradictions": [c.to_dict() for c in self.contradictions],
            "opportunities": [o.to_dict() for o in self.opportunities],
            "unresolved_questions": list(self.unresolved_questions),
            "competing_hypotheses": [h.to_dict() for h in self.competing_hypotheses],
            "evidence_summary": dict(self.evidence_summary),
        }


ALL_MECHANISM_FAMILIES: Tuple[str, ...] = (
    "gated_recurrent_memory",
    "content_addressed_slots",
    "salience_routed_attention",
    "adaptive_ponder_refinement",
    "symbolic_nonlinear_gating",
    "cross_scale_residual_bridge",
    "stability_aware_update_rule",
)


class ScientificReasoningEngine:
    """Generates falsifiable competing hypotheses and audits causal vs correlational claims."""

    def classify_evidence_tier(
        self,
        *,
        has_matched_control: bool,
        has_counterfactual_intervention: bool,
        seeds_replicated: int,
        retention_checked: bool,
        holm_adjusted_p: Optional[float] = None,
        effect_size: float = 0.0,
    ) -> str:
        """Strictly distinguish correlation from intervention-supported causal evidence."""
        if not has_matched_control:
            return EpistemicStatus.CORRELATIONAL.value
        if effect_size <= 0.0:
            return EpistemicStatus.FALSIFIED.value
        if (
            has_counterfactual_intervention
            and seeds_replicated >= 2
            and retention_checked
            and holm_adjusted_p is not None
            and holm_adjusted_p <= 0.10
        ):
            return EpistemicStatus.CAUSAL_SUPPORTED.value
        return EpistemicStatus.DIAGNOSTIC_INTERVENTION.value

    def detect_contradictions(
        self,
        experiment_records: Sequence[Dict[str, Any]],
        *,
        spread_threshold: float = 0.12,
    ) -> List[ContradictionRecord]:
        """Identify conflicting outcomes for the same (mechanism_family, domain) pair."""
        grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
        for rec in experiment_records:
            fam = str(rec.get("mechanism_family", "unknown"))
            dom = str(rec.get("target_domain", "unknown"))
            grouped.setdefault((fam, dom), []).append(rec)

        contradictions: List[ContradictionRecord] = []
        for (fam, dom), rows in sorted(grouped.items()):
            pos = [r for r in rows if float(r.get("accuracy_gain", 0.0)) >= 0.05]
            neg = [r for r in rows if float(r.get("accuracy_gain", 0.0)) <= 0.0 or not r.get("qualified_for_review", True)]
            if not pos or not neg:
                continue
            gains = [float(r.get("accuracy_gain", 0.0)) for r in rows]
            spread = max(gains) - min(gains)
            if spread < spread_threshold:
                continue
            pos_ids = tuple(str(r.get("experiment_id", r.get("invention_id", "pos"))) for r in pos[:4])
            neg_ids = tuple(str(r.get("experiment_id", r.get("invention_id", "neg"))) for r in neg[:4])
            cid = f"contra-{stable_digest([fam, dom, pos_ids, neg_ids])[:12]}"
            contradictions.append(
                ContradictionRecord(
                    contradiction_id=cid,
                    mechanism_family=fam,
                    domain=dom,
                    positive_evidence_ids=pos_ids,
                    negative_evidence_ids=neg_ids,
                    magnitude_spread=round(spread, 5),
                    explanation_candidates=(
                        "seed_sensitivity_or_optimization_instability",
                        "hidden_retention_vs_plasticity_tradeoff",
                        "uncontrolled_parameter_or_compute_confounder",
                    ),
                )
            )
        return contradictions

    def find_unexplored_opportunities(
        self,
        weakest_domain: str,
        experiment_records: Sequence[Dict[str, Any]],
    ) -> List[ResearchOpportunity]:
        """Surface mechanism families not yet tested (or under-sampled) on the weak domain."""
        counts: Dict[str, int] = {fam: 0 for fam in ALL_MECHANISM_FAMILIES}
        for rec in experiment_records:
            if rec.get("target_domain") == weakest_domain:
                fam = str(rec.get("mechanism_family", ""))
                if fam in counts:
                    counts[fam] += 1

        opportunities: List[ResearchOpportunity] = []
        for fam in ALL_MECHANISM_FAMILIES:
            n = counts[fam]
            info_gain = round(1.0 / math.sqrt(n + 1.0), 4)
            if n <= 1:
                oid = f"opp-{stable_digest([weakest_domain, fam, n])[:12]}"
                opportunities.append(
                    ResearchOpportunity(
                        opportunity_id=oid,
                        target_domain=weakest_domain,
                        unexplored_mechanism_family=fam,
                        estimated_information_gain=info_gain,
                        rationale=(
                            f"Mechanism family '{fam}' has n={n} trials on weak domain "
                            f"'{weakest_domain}' (expected info gain={info_gain:.3f})."
                        ),
                    )
                )
        opportunities.sort(key=lambda o: (-o.estimated_information_gain, o.unexplored_mechanism_family))
        return opportunities

    def generate_competing_hypotheses(
        self,
        *,
        eval_report: Dict[str, Any],
        diagnostic_profile: Dict[str, Any],
        memory_records: Sequence[Dict[str, Any]] = (),
        human_objective: Optional[Dict[str, Any]] = None,
        max_hypotheses: int = 4,
    ) -> EvidenceAnalysisReport:
        """Analyse current evidence and generate multiple competing falsifiable hypotheses."""
        per_domain = eval_report.get("per_domain") or {}
        diag_acc = diagnostic_profile.get("domain_accuracy") or {}
        domain_scores: Dict[str, float] = {}
        for d, info in per_domain.items():
            domain_scores[d] = float(info.get("accuracy", 0.0)) if isinstance(info, dict) else float(info)
        for d, acc in diag_acc.items():
            if d not in domain_scores:
                domain_scores[d] = float(acc)
        require(len(domain_scores) > 0, "Cannot reason without per-domain evaluation evidence")

        if human_objective and human_objective.get("target_domain") in domain_scores:
            weakest_domain = str(human_objective["target_domain"])
            weakest_acc = float(domain_scores[weakest_domain])
        else:
            weakest_domain = min(sorted(domain_scores), key=lambda d: domain_scores[d])
            weakest_acc = float(domain_scores[weakest_domain])

        dims = eval_report.get("dimensions", {})
        ece = float(dims.get("confidence_calibration", {}).get("ece", diagnostic_profile.get("calibration_ece", 0.0)))
        ood_acc = float(dims.get("unseen_problem_structures", {}).get("accuracy", 0.0))
        ret_acc = float(dims.get("catastrophic_forgetting", {}).get("retention_accuracy", 0.0))
        cf_tot = int(eval_report.get("counterfactual_total", 0))
        cf_both = int(eval_report.get("counterfactual_both_correct", 0))
        cf_rate = (cf_both / cf_tot) if cf_tot > 0 else float(diagnostic_profile.get("counterfactual_consistency", 0.0))

        breakdowns = diagnostic_profile.get("failure_breakdowns", [])
        top_failure = breakdowns[0]["failure_mode"] if breakdowns else "incorrect_reasoning"

        contradictions = self.detect_contradictions(memory_records)
        opportunities = self.find_unexplored_opportunities(weakest_domain, memory_records)

        # Evaluate historical success rates per mechanism family to calibrate priors & uncertainty
        fam_stats: Dict[str, Tuple[int, int]] = {}
        for rec in memory_records:
            fam = str(rec.get("mechanism_family", ""))
            ok = 1 if rec.get("qualified_for_review") else 0
            s, n = fam_stats.get(fam, (0, 0))
            fam_stats[fam] = (s + ok, n + 1)

        def _prior_and_uncertainty(fam: str, base_prior: float) -> Tuple[float, float]:
            s, n = fam_stats.get(fam, (0, 0))
            # Beta-Binomial posterior mean & std
            alpha = 1.0 + base_prior * 2.0 + s
            beta = 1.0 + (1.0 - base_prior) * 2.0 + (n - s)
            mean = alpha / (alpha + beta)
            std = math.sqrt((alpha * beta) / (((alpha + beta) ** 2) * (alpha + beta + 1.0)))
            return round(mean, 4), round(std, 4)

        parent_digest = str(eval_report.get("panel_digest", stable_digest(eval_report)))
        candidates_blueprint: List[Dict[str, Any]] = [
            {
                "family": "gated_recurrent_memory",
                "claim": (
                    f"Weakness in '{weakest_domain}' (acc={weakest_acc:.3f}, cf={cf_rate:.3f}) stems from "
                    "insufficient sequential state propagation; a synthesized gated memory-routing DAG will "
                    "improve held-out and counterfactual accuracy over parameter-matched residual controls."
                ),
                "falsification": (
                    f"Falsified if multi-seed held-out gain on '{weakest_domain}' <= 0.04 OR "
                    "fails to exceed parameter-matched control OR retention drops > 0.08."
                ),
                "competing": (
                    "Improvement could be pure parameter-count scaling rather than state-propagation structure.",
                    "Weakness could be optimization/curriculum exposure rather than architectural bottleneck.",
                ),
                "kinds": (
                    InventionKind.NEURAL_ARCHITECTURE_GRAPH.value,
                    InventionKind.MATHEMATICAL_MEMORY_RULE.value,
                ),
                "base_prior": 0.62 if top_failure in ("memory_failure", "missing_primitive_knowledge", "incorrect_reasoning") else 0.48,
            },
            {
                "family": "symbolic_nonlinear_gating",
                "claim": (
                    f"Weakness in '{weakest_domain}' (acc={weakest_acc:.3f}, ECE={ece:.3f}) stems from "
                    "suboptimal smooth gating nonlinearity; a symbolically discovered bounded activation and "
                    "residual propagation equation will improve generalization and calibration."
                ),
                "falsification": (
                    f"Falsified if synthesized activation+propagation fails numerical stability OR "
                    f"held-out gain on '{weakest_domain}' <= 0.04 OR ECE worsens by > 0.05."
                ),
                "competing": (
                    "Standard SiLU residual branch with matched parameters may achieve identical gains.",
                    "Calibration error may originate in label entropy rather than hidden activation shape.",
                ),
                "kinds": (
                    InventionKind.MATHEMATICAL_ACTIVATION.value,
                    InventionKind.MATHEMATICAL_PROPAGATION.value,
                ),
                "base_prior": 0.54 if ece >= 0.30 else 0.44,
            },
            {
                "family": "salience_routed_attention",
                "claim": (
                    f"Weakness in '{weakest_domain}' (acc={weakest_acc:.3f}, OOD={ood_acc:.3f}) stems from "
                    "distractor interference across token positions; a novel salience-routed causal graph with "
                    "learned gating will improve OOD structural transfer while preserving retention."
                ),
                "falsification": (
                    f"Falsified if OOD and held-out accuracy do not beat fixed-search and matched controls "
                    "across multiple seeds or if compute overhead violates RAM/wall ceilings."
                ),
                "competing": (
                    "OOD errors may stem from unencountered token layouts rather than attention routing.",
                    "Salience gating could overfit in-distribution prompt templates.",
                ),
                "kinds": (
                    InventionKind.NEURAL_ARCHITECTURE_GRAPH.value,
                    InventionKind.HYBRID_ALGORITHMIC_MECHANISM.value,
                ),
                "base_prior": 0.56 if top_failure in ("contextual_interference", "retrieval_failure", "poor_generalization") else 0.46,
            },
            {
                "family": "stability_aware_update_rule",
                "claim": (
                    f"Weakness in '{weakest_domain}' (retention={ret_acc:.3f}) stems from gradient interference "
                    "between new tasks and retained representations; a synthesized curvature-damped update rule "
                    "will achieve better plasticity-retention balance than standard fixed updates."
                ),
                "falsification": (
                    "Falsified if retention drops > 0.05 OR held-out gain fails to exceed standard AdamW baseline."
                ),
                "competing": (
                    "Replay ratio alone may account for retention preservation without changing update math.",
                    "Damped updates could slow convergence within bounded CPU step budgets.",
                ),
                "kinds": (
                    InventionKind.MATHEMATICAL_OPTIMIZER.value,
                    InventionKind.HYBRID_ALGORITHMIC_MECHANISM.value,
                ),
                "base_prior": 0.45,
            },
        ]

        hypotheses: List[ScientificHypothesis] = []
        for idx, bp in enumerate(candidates_blueprint[: max(2, max_hypotheses)]):
            prior, unc = _prior_and_uncertainty(bp["family"], bp["base_prior"])
            hid = f"vri-hyp-{stable_digest([weakest_domain, bp['family'], parent_digest, idx])[:12]}"
            hypotheses.append(
                ScientificHypothesis(
                    hypothesis_id=hid,
                    target_domain=weakest_domain,
                    weakness_metric=f"heldout_accuracy:{weakest_domain}",
                    weakness_value=round(weakest_acc, 5),
                    claim=bp["claim"],
                    mechanism_family=bp["family"],
                    falsification_criterion=bp["falsification"],
                    expected_direction="increase",
                    minimum_effect_size=0.05 if weakest_acc < 0.85 else 0.02,
                    max_retention_drop=0.08,
                    epistemic_status=EpistemicStatus.DIAGNOSTIC_INTERVENTION.value
                    if breakdowns
                    else EpistemicStatus.CORRELATIONAL.value,
                    prior_confidence=prior,
                    uncertainty_std=unc,
                    competing_explanations=bp["competing"],
                    proposed_invention_kinds=bp["kinds"],
                    parent_evidence_digests=(parent_digest,),
                    metadata={"primary_diagnostic_signal": top_failure},
                )
            )

        # Prioritize by expected value of information: prior * (1 - weakest_acc) + 0.5 * uncertainty
        hypotheses.sort(
            key=lambda h: -(h.prior_confidence * (1.0 - weakest_acc + 0.1) + 0.5 * h.uncertainty_std)
        )

        causal_classification = {
            "weakness_detection": EpistemicStatus.CORRELATIONAL.value,
            "diagnostic_probes": EpistemicStatus.DIAGNOSTIC_INTERVENTION.value if breakdowns else EpistemicStatus.CORRELATIONAL.value,
            "prior_memory_causal_claims": (
                EpistemicStatus.CAUSAL_SUPPORTED.value
                if any(r.get("epistemic_status") == EpistemicStatus.CAUSAL_SUPPORTED.value for r in memory_records)
                else EpistemicStatus.UNRESOLVED.value
            ),
        }

        unresolved_questions = [
            f"Does the top mechanism for '{weakest_domain}' generalize to unseen OOD depths without extra replay?",
            f"Can synthesized math/graph primitives beat parameter-matched residual controls across >=2 fresh seeds?",
        ]
        if contradictions:
            unresolved_questions.append(
                f"Resolve {len(contradictions)} contradiction(s) in mechanism family '{contradictions[0].mechanism_family}'."
            )

        analysis_id = f"analysis-{stable_digest([weakest_domain, parent_digest, [h.hypothesis_id for h in hypotheses]])[:12]}"
        return EvidenceAnalysisReport(
            analysis_id=analysis_id,
            weakest_domain=weakest_domain,
            weakest_accuracy=round(weakest_acc, 5),
            causal_classification=causal_classification,
            contradictions=contradictions,
            opportunities=opportunities[:5],
            unresolved_questions=unresolved_questions,
            competing_hypotheses=hypotheses,
            evidence_summary={
                "domain_scores": domain_scores,
                "calibration_ece": round(ece, 5),
                "ood_accuracy": round(ood_acc, 5),
                "counterfactual_consistency": round(cf_rate, 5),
                "retention_accuracy": round(ret_acc, 5),
                "historical_records_consulted": len(memory_records),
            },
        )

    def generate_followup_hypothesis(
        self,
        *,
        previous_hypothesis: ScientificHypothesis,
        verdicts: Sequence[Dict[str, Any]],
        post_eval_report: Dict[str, Any],
        post_diagnostic_profile: Dict[str, Any],
        memory_records: Sequence[Dict[str, Any]],
    ) -> ScientificHypothesis:
        """Synthesize a next-step falsifiable hypothesis directly from completed experimental verdicts."""
        next_analysis = self.generate_competing_hypotheses(
            eval_report=post_eval_report,
            diagnostic_profile=post_diagnostic_profile,
            memory_records=memory_records,
            max_hypotheses=3,
        )
        qualified = [v for v in verdicts if v.get("qualified_for_review")]
        rejected = [v for v in verdicts if not v.get("qualified_for_review")]
        best_next = next_analysis.competing_hypotheses[0]

        # If previous mechanism family failed across all arms, pivot explicitly to a competing family
        if not qualified and len(next_analysis.competing_hypotheses) > 1:
            for cand_h in next_analysis.competing_hypotheses:
                if cand_h.mechanism_family != previous_hypothesis.mechanism_family:
                    best_next = cand_h
                    break

        note = (
            f"Follow-up after '{previous_hypothesis.hypothesis_id}' "
            f"(qualified={len(qualified)}, rejected={len(rejected)})."
        )
        hid = f"vri-next-{stable_digest([previous_hypothesis.hypothesis_id, best_next.hypothesis_id, len(memory_records)])[:12]}"
        return ScientificHypothesis(
            hypothesis_id=hid,
            target_domain=best_next.target_domain,
            weakness_metric=best_next.weakness_metric,
            weakness_value=best_next.weakness_value,
            claim=f"{note} {best_next.claim}",
            mechanism_family=best_next.mechanism_family,
            falsification_criterion=best_next.falsification_criterion,
            expected_direction=best_next.expected_direction,
            minimum_effect_size=best_next.minimum_effect_size,
            max_retention_drop=best_next.max_retention_drop,
            epistemic_status=best_next.epistemic_status,
            prior_confidence=best_next.prior_confidence,
            uncertainty_std=best_next.uncertainty_std,
            competing_explanations=best_next.competing_explanations,
            proposed_invention_kinds=best_next.proposed_invention_kinds,
            parent_evidence_digests=(previous_hypothesis.hypothesis_id,) + best_next.parent_evidence_digests,
            metadata={
                **best_next.metadata,
                "parent_hypothesis_id": previous_hypothesis.hypothesis_id,
                "prior_cycle_qualified": len(qualified),
                "prior_cycle_rejected": len(rejected),
            },
        )
