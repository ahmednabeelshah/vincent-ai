"""Section 3: Advanced Scientific Reasoning Engine (`AutonomousScientificReasoner`).

Moves beyond fixed hypothesis templates to dynamic, evidence-driven scientific inquiry:
  - Detects unexplained neural behaviors / anomalies from multi-axis evaluation & logs
  - Generates original, falsifiable hypotheses by composing anomaly signatures,
    knowledge gaps, cross-finding syntheses, and theory revisions
  - Explicitly distinguishes correlation, diagnostic intervention, and causal evidence
  - Produces competing mechanistic explanations + concrete discriminating experiments
    designed to separate competing explanations
  - Quantifies epistemic uncertainty & Bayesian Expected Information Gain (EIG)
  - Revises theories systematically after falsified experiments
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

from vincent.vri.contracts import EpistemicStatus

from .contracts import require, stable_digest
from .knowledge import ScientificKnowledgeBase


@dataclass(frozen=True)
class NeuralAnomaly:
    """Detected unexplained behavior in evaluation, retention, calibration, or scaling."""

    anomaly_id: str
    kind: str  # "retention_plasticity_conflict" | "ood_generalization_collapse" | "control_matching_plateau" | "calibration_inversion" | "counterfactual_shortcut" | "domain_deficit"
    domain: str
    observed_value: float
    expected_value: float
    severity: float
    evidence_tier: str
    description: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DiscriminatingExperimentPlan:
    """Experiment explicitly designed to separate two competing mechanistic explanations."""

    plan_id: str
    explanation_a: str
    explanation_b: str
    intervention_arm: str
    control_arm: str
    discriminating_observable: str
    decision_rule_a: str
    decision_rule_b: str
    expected_information_gain_bits: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DynamicScientificHypothesis:
    """Original falsifiable hypothesis synthesized dynamically from anomalies & knowledge graph."""

    hypothesis_id: str
    origin_kind: str  # "anomaly_driven" | "contradiction_resolution" | "cross_finding_synthesis" | "theory_revision" | "human_assisted"
    target_domain: str
    mechanism_family: str
    anomaly_ids: Tuple[str, ...]
    statement: str
    falsification_criterion: str
    competing_explanations: Tuple[str, ...]
    discriminating_plan: DiscriminatingExperimentPlan
    epistemic_status: str
    prior_probability: float
    uncertainty_std: float
    expected_information_gain_bits: float
    recommended_primitives: Tuple[str, ...]
    requires_retention_protection: bool
    revised_from_hypothesis_id: Optional[str] = None
    combined_finding_ids: Tuple[str, ...] = ()
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["discriminating_plan"] = self.discriminating_plan.to_dict()
        return d

    def digest(self) -> str:
        return stable_digest(self.to_dict())


def binary_entropy(p: float) -> float:
    p = max(1e-6, min(1.0 - 1e-6, float(p)))
    return -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))


def compute_expected_information_gain(prior_p: float, *, sensitivity: float = 0.85, specificity: float = 0.85) -> float:
    """Bayesian Expected Information Gain I(H; Y) in bits for a discriminating test Y."""
    p = max(1e-6, min(1.0 - 1e-6, float(prior_p)))
    p_y1 = p * sensitivity + (1.0 - p) * (1.0 - specificity)
    p_y0 = 1.0 - p_y1
    p_h_given_y1 = (p * sensitivity) / max(p_y1, 1e-9)
    p_h_given_y0 = (p * (1.0 - sensitivity)) / max(p_y0, 1e-9)
    h_prior = binary_entropy(p)
    h_post = p_y1 * binary_entropy(p_h_given_y1) + p_y0 * binary_entropy(p_h_given_y0)
    return round(max(0.0, h_prior - h_post), 5)


class AutonomousScientificReasoner:
    """Synthesizes original hypotheses, discriminating experiments, and theory revisions."""

    MECHANISM_AXES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
        ("anchor_protected_memory", ("gated_recurrence", "discovered_activation", "stability_residual_gate")),
        ("cross_bank_salience_routing", ("causal_salience_attn", "cross_bank_mixer", "discovered_propagation")),
        ("error_verifying_ponder", ("adaptive_ponder_cell", "error_verification_gate", "discovered_activation")),
        ("content_slot_latent_bridge", ("content_slot_memory", "latent_key_router", "discovered_propagation")),
        ("curvature_damped_plasticity", ("discovered_propagation", "stability_residual_gate", "routed_dual_expert")),
    )

    def detect_anomalies(
        self,
        *,
        eval_report: Dict[str, Any],
        diagnostic_profile: Dict[str, Any],
        knowledge: ScientificKnowledgeBase,
    ) -> List[NeuralAnomaly]:
        """Inspect evaluation, diagnostics, and history to isolate unexplained neural behaviors."""
        anomalies: List[NeuralAnomaly] = []
        per_domain = eval_report.get("per_domain", {})
        dims = eval_report.get("dimensions", {})
        ece = float(dims.get("confidence_calibration", {}).get("ece", 0.0))
        ood_acc = float(dims.get("unseen_problem_structures", {}).get("accuracy", 0.0))
        main_acc = float(dims.get("generated_answer_accuracy", {}).get("accuracy", 0.0))
        ret_acc = float(dims.get("catastrophic_forgetting", {}).get("retention_accuracy", 0.0))
        cf_tot = int(eval_report.get("counterfactual_total", 0))
        cf_rate = (int(eval_report.get("counterfactual_both_correct", 0)) / cf_tot) if cf_tot > 0 else 0.0

        # 1. Domain deficit anomaly
        if per_domain:
            dom_accs = {d: float(v.get("accuracy", 0.0)) if isinstance(v, dict) else float(v) for d, v in per_domain.items()}
            weak_dom = min(sorted(dom_accs), key=lambda d: dom_accs[d])
            strong_dom = max(sorted(dom_accs), key=lambda d: dom_accs[d])
            if dom_accs[weak_dom] < 0.70:
                gap = max(0.1, dom_accs[strong_dom] - dom_accs[weak_dom])
                anomalies.append(
                    NeuralAnomaly(
                        anomaly_id=f"anom-dom-{stable_digest([weak_dom, round(dom_accs[weak_dom], 4)])[:10]}",
                        kind="domain_deficit",
                        domain=weak_dom,
                        observed_value=round(dom_accs[weak_dom], 5),
                        expected_value=round(dom_accs[strong_dom], 5),
                        severity=round(min(1.0, gap + (1.0 - dom_accs[weak_dom]) * 0.5), 4),
                        evidence_tier=EpistemicStatus.CORRELATIONAL.value,
                        description=f"Sharp domain asymmetry: '{weak_dom}'={dom_accs[weak_dom]:.3f} vs '{strong_dom}'={dom_accs[strong_dom]:.3f}.",
                    )
                )
        else:
            weak_dom = "causal"

        # 2. Retention-plasticity conflict detected in prior negative results (directly addresses VRI Phase 1/2 issue!)
        ret_drops = [
            float(r.get("retention_delta", 0.0))
            for r in knowledge.negative_results + knowledge.positive_results
            if float(r.get("retention_delta", 0.0)) < -0.02
        ]
        if ret_drops:
            worst_drop = min(ret_drops)
            anomalies.append(
                NeuralAnomaly(
                    anomaly_id=f"anom-ret-{stable_digest([len(ret_drops), round(worst_drop, 4)])[:10]}",
                    kind="retention_plasticity_conflict",
                    domain=weak_dom,
                    observed_value=round(worst_drop, 5),
                    expected_value=0.0,
                    severity=round(min(1.0, abs(worst_drop) * 2.5), 4),
                    evidence_tier=EpistemicStatus.DIAGNOSTIC_INTERVENTION.value,
                    description=f"Prior plasticity updates degraded retention by up to {worst_drop:.3f} across {len(ret_drops)} runs.",
                )
            )

        # 3. Control-matching plateau (invented arms failed to beat strong controls)
        plateau_runs = [
            r
            for r in knowledge.negative_results + knowledge.positive_results
            if float(r.get("excess_over_strong_control", 0.0)) <= 0.0
        ]
        if plateau_runs:
            anomalies.append(
                NeuralAnomaly(
                    anomaly_id=f"anom-plat-{stable_digest([len(plateau_runs), weak_dom])[:10]}",
                    kind="control_matching_plateau",
                    domain=weak_dom,
                    observed_value=float(len(plateau_runs)),
                    expected_value=0.0,
                    severity=0.75,
                    evidence_tier=EpistemicStatus.DIAGNOSTIC_INTERVENTION.value,
                    description=f"{len(plateau_runs)} prior candidate(s) failed to exceed strong conventional/fixed controls.",
                )
            )

        # 4. Counterfactual shortcut / OOD collapse / calibration inversion
        if main_acc - cf_rate >= 0.10 or cf_rate < 0.30:
            anomalies.append(
                NeuralAnomaly(
                    anomaly_id=f"anom-cf-{stable_digest([round(cf_rate, 4), weak_dom])[:10]}",
                    kind="counterfactual_shortcut",
                    domain=weak_dom,
                    observed_value=round(cf_rate, 5),
                    expected_value=round(max(main_acc, 0.5), 5),
                    severity=round(min(1.0, max(0.25, main_acc - cf_rate + 0.3)), 4),
                    evidence_tier=EpistemicStatus.DIAGNOSTIC_INTERVENTION.value,
                    description=f"Counterfactual pair consistency ({cf_rate:.3f}) lags base accuracy ({main_acc:.3f}), indicating surface shortcuts.",
                )
            )
        if ece >= 0.25:
            anomalies.append(
                NeuralAnomaly(
                    anomaly_id=f"anom-cal-{stable_digest([round(ece, 4), weak_dom])[:10]}",
                    kind="calibration_inversion",
                    domain=weak_dom,
                    observed_value=round(ece, 5),
                    expected_value=0.10,
                    severity=round(min(1.0, ece), 4),
                    evidence_tier=EpistemicStatus.CORRELATIONAL.value,
                    description=f"Severe overconfidence / miscalibration (ECE={ece:.3f}, retention={ret_acc:.3f}).",
                )
            )
        if main_acc - ood_acc >= 0.10:
            anomalies.append(
                NeuralAnomaly(
                    anomaly_id=f"anom-ood-{stable_digest([round(ood_acc, 4), weak_dom])[:10]}",
                    kind="ood_generalization_collapse",
                    domain=weak_dom,
                    observed_value=round(ood_acc, 5),
                    expected_value=round(main_acc, 5),
                    severity=round(min(1.0, (main_acc - ood_acc) * 2.0), 4),
                    evidence_tier=EpistemicStatus.DIAGNOSTIC_INTERVENTION.value,
                    description=f"OOD accuracy ({ood_acc:.3f}) trails in-distribution accuracy ({main_acc:.3f}).",
                )
            )

        anomalies.sort(key=lambda a: (-a.severity, a.anomaly_id))
        return anomalies

    def synthesize_hypotheses(
        self,
        *,
        eval_report: Dict[str, Any],
        diagnostic_profile: Dict[str, Any],
        knowledge: ScientificKnowledgeBase,
        human_objective: Optional[Dict[str, Any]] = None,
        max_hypotheses: int = 4,
    ) -> Tuple[List[NeuralAnomaly], List[DynamicScientificHypothesis]]:
        """Generate original, falsifiable, discriminating hypotheses from live evidence & knowledge."""
        anomalies = self.detect_anomalies(
            eval_report=eval_report,
            diagnostic_profile=diagnostic_profile,
            knowledge=knowledge,
        )
        summary = knowledge.synthesize_evidence_summary()
        fam_stats = summary["family_statistics"]

        target_domain = (
            str(human_objective["target_domain"])
            if (human_objective and human_objective.get("target_domain"))
            else (anomalies[0].domain if anomalies else "causal")
        )
        has_ret_conflict = any(a.kind == "retention_plasticity_conflict" for a in anomalies)

        hypotheses: List[DynamicScientificHypothesis] = []
        used_families: set[str] = set()

        def _beta_prior(fam: str, base_p: float) -> Tuple[float, float]:
            st = fam_stats.get(fam, {})
            n = int(st.get("trials", 0))
            q = int(round(float(st.get("qualification_rate", 0.0)) * n))
            alpha = 1.0 + base_p * 2.0 + q
            beta = 1.0 + (1.0 - base_p) * 2.0 + (n - q)
            mean = alpha / (alpha + beta)
            std = math.sqrt((alpha * beta) / (((alpha + beta) ** 2) * (alpha + beta + 1.0)))
            return round(mean, 4), round(std, 4)

        # 1. Contradiction-driven hypothesis if any open contradictions exist in knowledge graph
        open_contras = [c for c in knowledge.contradictions.values() if c.get("status") == "open"]
        if open_contras:
            c = open_contras[0]
            fam = str(c["mechanism_family"])
            used_families.add(fam)
            p, u = _beta_prior(fam, 0.50)
            eig = compute_expected_information_gain(p, sensitivity=0.88, specificity=0.85)
            plan = DiscriminatingExperimentPlan(
                plan_id=f"disc-{stable_digest([c['contradiction_id'], target_domain])[:10]}",
                explanation_a=f"Gains in '{fam}' require anchor-protected replay + step-0 stability to prevent retention collapse.",
                explanation_b=f"Gains in '{fam}' are seed-dependent optimization artifacts indistinguishable from matched controls.",
                intervention_arm=f"{fam}_anchor_stabilized",
                control_arm="parameter_matched_residual_with_identical_replay",
                discriminating_observable="multi_seed_excess_over_matched_control_AND_retention_delta",
                decision_rule_a="excess_over_matched >= 0.02 AND retention_delta >= -0.02 across >=2 seeds",
                decision_rule_b="excess_over_matched < 0.02 OR retention_delta < -0.02",
                expected_information_gain_bits=eig,
            )
            hid = f"sci-contra-{stable_digest([c['contradiction_id'], target_domain, len(knowledge.hypotheses)])[:10]}"
            hypotheses.append(
                DynamicScientificHypothesis(
                    hypothesis_id=hid,
                    origin_kind="contradiction_resolution",
                    target_domain=target_domain,
                    mechanism_family=fam,
                    anomaly_ids=tuple(a.anomaly_id for a in anomalies[:2]),
                    statement=(
                        f"Resolve open contradiction '{c['contradiction_id']}' (spread={c['spread']:.3f}) in "
                        f"'{fam}' on '{target_domain}' by isolating stability-protected gating from replay effects."
                    ),
                    falsification_criterion=plan.decision_rule_b,
                    competing_explanations=(plan.explanation_a, plan.explanation_b),
                    discriminating_plan=plan,
                    epistemic_status=EpistemicStatus.DIAGNOSTIC_INTERVENTION.value,
                    prior_probability=p,
                    uncertainty_std=u,
                    expected_information_gain_bits=eig,
                    recommended_primitives=("gated_recurrence", "stability_residual_gate", "discovered_activation"),
                    requires_retention_protection=True,
                    metadata={"contradiction_id": c["contradiction_id"]},
                )
            )

        # 2. Cross-finding synthesis hypothesis combining previously unrelated findings
        unrelated_pairs = knowledge.find_unrelated_findings_to_combine()
        if unrelated_pairs and len(hypotheses) < max_hypotheses:
            fa, fb = unrelated_pairs[0]
            id_a = str(fa.get("candidate_id", fa.get("algorithm_id", "finding_a")))
            id_b = str(fb.get("candidate_id", fb.get("algorithm_id", "finding_b")))
            fam = "cross_bank_salience_routing"
            used_families.add(fam)
            p, u = _beta_prior(fam, 0.52)
            eig = compute_expected_information_gain(p, sensitivity=0.86, specificity=0.84)
            plan = DiscriminatingExperimentPlan(
                plan_id=f"disc-comb-{stable_digest([id_a, id_b, target_domain])[:10]}",
                explanation_a=f"Composing mechanisms from '{id_a}' and '{id_b}' yields super-additive generalization + efficiency.",
                explanation_b="Combining distinct findings increases interference/compute cost with zero net gain over single arms.",
                intervention_arm="composed_cross_finding_dag",
                control_arm="strongest_single_baseline_control",
                discriminating_observable="fresh_confirmation_excess_AND_gain_per_cpu_second",
                decision_rule_a="fresh_excess >= 0.02 AND retention_delta >= -0.02",
                decision_rule_b="fresh_excess < 0.02 OR wall_time_regression > 2.5x without accuracy gain",
                expected_information_gain_bits=eig,
            )
            hid = f"sci-comb-{stable_digest([id_a, id_b, target_domain])[:10]}"
            hypotheses.append(
                DynamicScientificHypothesis(
                    hypothesis_id=hid,
                    origin_kind="cross_finding_synthesis",
                    target_domain=target_domain,
                    mechanism_family=fam,
                    anomaly_ids=tuple(a.anomaly_id for a in anomalies[:2]),
                    statement=(
                        f"Cross-finding synthesis combining '{id_a}' with '{id_b}' to address "
                        f"'{target_domain}' weakness while maintaining compute efficiency and retention."
                    ),
                    falsification_criterion=plan.decision_rule_b,
                    competing_explanations=(plan.explanation_a, plan.explanation_b),
                    discriminating_plan=plan,
                    epistemic_status=EpistemicStatus.DIAGNOSTIC_INTERVENTION.value,
                    prior_probability=p,
                    uncertainty_std=u,
                    expected_information_gain_bits=eig,
                    recommended_primitives=("causal_salience_attn", "cross_bank_mixer", "discovered_propagation"),
                    requires_retention_protection=True,
                    combined_finding_ids=(id_a, id_b),
                )
            )

        # 3. Anomaly-driven hypotheses across remaining unexplored mechanism axes
        for fam, prims in self.MECHANISM_AXES:
            if len(hypotheses) >= max_hypotheses:
                break
            if fam in used_families:
                continue
            used_families.add(fam)
            top_anom = anomalies[len(hypotheses) % max(len(anomalies), 1)] if anomalies else None
            anom_desc = top_anom.description if top_anom else f"Deficit in {target_domain}."
            base_p = 0.58 if (has_ret_conflict and "anchor" in fam or "stability" in fam) else 0.50
            p, u = _beta_prior(fam, base_p)
            eig = compute_expected_information_gain(p, sensitivity=0.84, specificity=0.84)
            plan = DiscriminatingExperimentPlan(
                plan_id=f"disc-{stable_digest([fam, target_domain, anom_desc])[:10]}",
                explanation_a=f"Inductive bias '{fam}' ({', '.join(prims)}) causally resolves {top_anom.kind if top_anom else 'deficit'} beyond parameter scaling.",
                explanation_b="Observed gains are fully explained by conventional replay training or parameter-matched residual capacity.",
                intervention_arm=f"invented_{fam}",
                control_arm="strongest_of_conventional_matched_fixed_random",
                discriminating_observable="fresh_confirmation_excess_over_strong_controls_AND_retention_delta",
                decision_rule_a="excess_over_strong_control >= 0.02 AND retention_delta >= -0.02 AND holm_p <= 0.10",
                decision_rule_b="excess_over_strong_control < 0.02 OR retention_delta < -0.02",
                expected_information_gain_bits=eig,
            )
            origin = "human_assisted" if (human_objective and len(hypotheses) == 0) else "anomaly_driven"
            hid = f"sci-{stable_digest([origin, fam, target_domain, len(knowledge.hypotheses)])[:10]}"
            hypotheses.append(
                DynamicScientificHypothesis(
                    hypothesis_id=hid,
                    origin_kind=origin,
                    target_domain=target_domain,
                    mechanism_family=fam,
                    anomaly_ids=(top_anom.anomaly_id,) if top_anom else (),
                    statement=(
                        f"Targeting anomaly [{top_anom.kind if top_anom else 'domain_deficit'}] on '{target_domain}': "
                        f"{anom_desc} Test newly synthesized '{fam}' architecture with retention-preserving anchor regularization."
                    ),
                    falsification_criterion=plan.decision_rule_b,
                    competing_explanations=(plan.explanation_a, plan.explanation_b),
                    discriminating_plan=plan,
                    epistemic_status=top_anom.evidence_tier if top_anom else EpistemicStatus.CORRELATIONAL.value,
                    prior_probability=p,
                    uncertainty_std=u,
                    expected_information_gain_bits=eig,
                    recommended_primitives=prims,
                    requires_retention_protection=True,
                )
            )

        # Rank by Bayesian Expected Information Gain + epistemic uncertainty
        hypotheses.sort(key=lambda h: -(h.expected_information_gain_bits + 0.35 * h.uncertainty_std))
        return anomalies, hypotheses

    def revise_theory_after_failure(
        self,
        *,
        failed_hypothesis: DynamicScientificHypothesis,
        failure_reasons: Sequence[str],
        knowledge: ScientificKnowledgeBase,
    ) -> DynamicScientificHypothesis:
        """Systematically revise a falsified hypothesis into a refined, testable successor."""
        reasons_joined = "; ".join(failure_reasons) if failure_reasons else "failed_strong_control_gate"
        retention_failed = any("retention" in r for r in failure_reasons)
        control_failed = any("strong_control" in r or "insufficient" in r for r in failure_reasons)

        if retention_failed:
            next_fam = "anchor_protected_memory"
            next_prims = ("stability_residual_gate", "gated_recurrence", "discovered_activation")
            revision_note = "Prior theory suffered retention degradation; revising to enforce adaptive-scope + anchor-regularized zero-init residual pathways."
        elif control_failed:
            # Pivot mechanism family away from the failed family
            alt_axes = [ax for ax in self.MECHANISM_AXES if ax[0] != failed_hypothesis.mechanism_family]
            next_fam, next_prims = alt_axes[len(knowledge.negative_results) % len(alt_axes)]
            revision_note = f"Prior family '{failed_hypothesis.mechanism_family}' failed to exceed strong controls; pivoting theory to '{next_fam}'."
        else:
            next_fam = "error_verifying_ponder"
            next_prims = ("error_verification_gate", "adaptive_ponder_cell", "discovered_propagation")
            revision_note = f"Revising theory after falsification ({reasons_joined}) toward self-verifying adaptive refinement."

        p_rev = round(max(0.20, min(0.75, failed_hypothesis.prior_probability * 0.85 + 0.12)), 4)
        u_rev = round(min(0.35, failed_hypothesis.uncertainty_std + 0.04), 4)
        eig = compute_expected_information_gain(p_rev, sensitivity=0.86, specificity=0.86)
        plan = DiscriminatingExperimentPlan(
            plan_id=f"disc-rev-{stable_digest([failed_hypothesis.hypothesis_id, next_fam, reasons_joined])[:10]}",
            explanation_a=f"Revised mechanism '{next_fam}' corrects failure mode ({reasons_joined}) and beats strong controls.",
            explanation_b="Task bottleneck lies in data/curriculum representation rather than pre-head architectural bias.",
            intervention_arm=f"revised_{next_fam}",
            control_arm="strongest_prior_control_plus_replay",
            discriminating_observable="fresh_confirmation_excess_AND_zero_retention_regression",
            decision_rule_a="excess_over_strong_control >= 0.02 AND retention_delta >= -0.02",
            decision_rule_b="excess_over_strong_control < 0.02 OR retention_delta < -0.02",
            expected_information_gain_bits=eig,
        )
        hid = f"sci-rev-{stable_digest([failed_hypothesis.hypothesis_id, next_fam, len(knowledge.hypotheses)])[:10]}"
        return DynamicScientificHypothesis(
            hypothesis_id=hid,
            origin_kind="theory_revision",
            target_domain=failed_hypothesis.target_domain,
            mechanism_family=next_fam,
            anomaly_ids=failed_hypothesis.anomaly_ids,
            statement=f"Theory revision of '{failed_hypothesis.hypothesis_id}': {revision_note}",
            falsification_criterion=plan.decision_rule_b,
            competing_explanations=(plan.explanation_a, plan.explanation_b),
            discriminating_plan=plan,
            epistemic_status=EpistemicStatus.DIAGNOSTIC_INTERVENTION.value,
            prior_probability=p_rev,
            uncertainty_std=u_rev,
            expected_information_gain_bits=eig,
            recommended_primitives=next_prims,
            requires_retention_protection=True,
            revised_from_hypothesis_id=failed_hypothesis.hypothesis_id,
            metadata={"prior_failure_reasons": list(failure_reasons)},
        )
