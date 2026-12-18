"""Section 11: Independent Scientific Verification Authority (`SealedVerificationAuthority`).

Decouples final qualification completely from the autonomous research controller:
  1. Holds a cryptographically sealed `ImmutableAcceptancePolicy` whose digest cannot
     be mutated or weakened by the research controller (attempts raise `PermissionError`).
  2. Strictly separates 3 disjoint evaluation panel tiers to prevent adaptive overfitting:
       - `exploratory_dev_panel`: used during search, ranking, and strategy selection
       - `fresh_confirmation_panel`: freshly minted, one-time-use sealed panel per confirmation
       - `sealed_retention_panel`: catastrophic forgetting guard
  3. Computes paired McNemar exact p-values, Holm-Bonferroni correction, Wilson 95% CIs,
     and paired bootstrap 95% CIs against BOTH the untrained baseline AND the strongest
     trained control, alongside semantic overlap checks, reproducibility, and retention gates.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from torch import nn

from vincent.factory import CurriculumEngine, EvaluationReport, SealedEvaluationPanel, UniversalEvaluator
from vincent.factory.evaluator import mcnemar_exact_p, wilson_ci
from vincent.factory.orchestrator import TrainingReceipt
from vincent.factory.search import holm_bonferroni
from vincent.vri.verification import check_numerical_stability, paired_bootstrap_ci

from .contracts import ImmutableAcceptancePolicy, require, stable_digest


@dataclass(frozen=True)
class ConfirmationVerdict:
    """Tamper-evident independent qualification verdict on a fresh one-time confirmation panel."""

    candidate_id: str
    candidate_name: str
    policy_digest: str
    exploratory_panel_digest: str
    confirmation_panel_digest: str
    fresh_panel_enforced: bool
    qualified_for_review: bool
    rejection_reasons: Tuple[str, ...]
    seeds_evaluated: Tuple[int, ...]
    exploratory_mean_accuracy: float
    confirmation_mean_accuracy: float
    confirmation_std_accuracy: float
    confirmation_worst_seed_accuracy: float
    baseline_confirmation_accuracy: float
    strongest_control_name: str
    strongest_control_accuracy: float
    gain_vs_baseline: float
    excess_over_strong_control: float
    retention_mean_accuracy: float
    retention_delta: float
    wilson_ci_low: float
    wilson_ci_high: float
    bootstrap_delta_ci_low: float
    bootstrap_delta_ci_high: float
    bootstrap_vs_strong_control_ci_low: float
    bootstrap_vs_strong_control_ci_high: float
    mcnemar_raw_p_vs_baseline: float
    holm_adjusted_p_vs_baseline: float
    mcnemar_raw_p_vs_strong_control: float
    holm_adjusted_p_vs_strong_control: float
    ood_accuracy: float
    compositional_accuracy: float
    counterfactual_consistency: float
    numerical_stability_ok: bool
    reproducibility_verified: bool
    contamination_free: bool
    semantic_overlap_checked: bool
    wall_seconds: float
    tokens_processed: int
    peak_rss_bytes: int
    added_parameters: int
    auto_promoted: bool = False
    frontier_creativity_claimed: bool = False
    verdict_sha256: str = ""

    def __post_init__(self) -> None:
        require(self.auto_promoted is False, "Auto-promotion is forbidden")
        require(self.frontier_creativity_claimed is False, "Synthetic test != frontier creativity")
        require(self.fresh_panel_enforced is True, "Confirmation must use a fresh panel")
        if not self.verdict_sha256:
            body = {k: v for k, v in asdict(self).items() if k != "verdict_sha256"}
            object.__setattr__(self, "verdict_sha256", stable_digest(body))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class SealedVerificationAuthority:
    """Independent verification authority enforcing immutable acceptance criteria & fresh panels."""

    def __init__(
        self,
        *,
        policy: Optional[ImmutableAcceptancePolicy] = None,
        curriculum: Optional[CurriculumEngine] = None,
    ) -> None:
        self._policy: ImmutableAcceptancePolicy = policy or ImmutableAcceptancePolicy()
        self._policy_digest: str = self._policy.digest()
        self.curriculum = curriculum or CurriculumEngine()
        self.evaluator = UniversalEvaluator(self.curriculum)
        self._consumed_confirmation_panels: Set[str] = set()
        self._exploratory_panel_digests: Set[str] = set()
        self._confirmation_counter: int = 0

    @property
    def policy(self) -> ImmutableAcceptancePolicy:
        require(self._policy.digest() == self._policy_digest, "Policy integrity violation")
        return self._policy

    def attempt_policy_update(self, proposed_policy: ImmutableAcceptancePolicy) -> None:
        """Explicitly block any attempt by the research controller to weaken acceptance criteria."""
        proposed_policy.assert_not_weakened_relative_to(self._policy)
        raise PermissionError(
            "Autonomous research controllers cannot modify ImmutableAcceptancePolicy; "
            "independent human sign-off is required."
        )

    def create_exploratory_panel(
        self,
        *,
        name: str,
        domains: Sequence[str],
        per_domain: int = 6,
        seed: int = 261218,
    ) -> SealedEvaluationPanel:
        panel = self.evaluator.create_sealed_panel(
            f"exploratory_{name}",
            domains=domains,
            split="heldout",
            per_domain=per_domain,
            complexities=(1,),
            include_ood=True,
            seed=seed,
        )
        self._exploratory_panel_digests.add(panel.sealed_digest)
        return panel

    def mint_fresh_confirmation_panel(
        self,
        *,
        domains: Sequence[str],
        per_domain: int = 8,
        base_seed: int = 261218,
        independent_ood: bool = False,
    ) -> SealedEvaluationPanel:
        self._confirmation_counter += 1
        fresh_seed = int(base_seed) + self._confirmation_counter * 104_729
        panel = self.evaluator.create_sealed_panel(
            f"fresh_confirm_{self._confirmation_counter:03d}",
            domains=domains,
            split="heldout",
            per_domain=per_domain,
            complexities=(1,),
            include_ood=True,
            seed=fresh_seed, independent_ood=independent_ood,
        )
        require(
            panel.sealed_digest not in self._exploratory_panel_digests,
            "Confirmation panel collided with exploratory panel",
        )
        require(
            panel.sealed_digest not in self._consumed_confirmation_panels,
            "Confirmation panel already consumed",
        )
        return panel

    def create_retention_panel(
        self,
        *,
        domains: Sequence[str],
        per_domain: int = 8,
        seed: int = 261218,
    ) -> SealedEvaluationPanel:
        return self.evaluator.create_sealed_panel(
            "sealed_retention_guard",
            domains=domains,
            split="retention",
            per_domain=per_domain,
            complexities=(1,),
            include_ood=False,
            seed=seed,
        )

    def assert_train_tasks_uncontaminated(self, train_tasks: Sequence[Any]) -> None:
        """Enforce both exact prompt-hash and semantic-ID non-overlap against all sealed panels."""
        self.evaluator.assert_not_in_sealed_panels(train_tasks)

    def qualify_on_fresh_confirmation_panel(
        self,
        *,
        exploratory_panel: SealedEvaluationPanel,
        confirmation_panel: SealedEvaluationPanel,
        baseline_confirmation_report: EvaluationReport,
        strong_control_confirmation_scores: Dict[str, float],
        candidate_bundles: Sequence[Dict[str, Any]],
        strong_control_reports_by_name: Optional[Dict[str, Dict[int, EvaluationReport]]] = None,
    ) -> List[ConfirmationVerdict]:
        """Run final independent qualification on a fresh one-time confirmation panel."""
        policy = self.policy
        require(
            confirmation_panel.sealed_digest != exploratory_panel.sealed_digest,
            "Confirmation panel must be strictly distinct from exploratory panel",
        )
        require(
            confirmation_panel.sealed_digest not in self._consumed_confirmation_panels,
            "Refusing repeated optimization against an already-consumed confirmation panel",
        )
        self._consumed_confirmation_panels.add(confirmation_panel.sealed_digest)

        base_acc = float(baseline_confirmation_report.dimensions["generated_answer_accuracy"]["accuracy"])
        base_ret = float(baseline_confirmation_report.dimensions["catastrophic_forgetting"]["retention_accuracy"])

        require(len(strong_control_confirmation_scores) >= 1, "At least one strong control required")
        strongest_ctrl_name = max(sorted(strong_control_confirmation_scores), key=lambda k: strong_control_confirmation_scores[k])
        strongest_ctrl_acc = float(strong_control_confirmation_scores[strongest_ctrl_name])
        strongest_ctrl_reps = (strong_control_reports_by_name or {}).get(strongest_ctrl_name, {})

        prelim: List[Dict[str, Any]] = []
        raw_ps_base: List[float] = []
        raw_ps_ctrl: List[float] = []

        for bundle in candidate_bundles:
            cid = str(bundle["candidate_id"])
            cname = str(bundle["candidate_name"])
            exp_acc = float(bundle.get("exploratory_mean_accuracy", 0.0))
            conf_reports: Dict[int, EvaluationReport] = bundle["confirmation_reports_by_seed"]
            train_receipts: Dict[int, TrainingReceipt] = bundle.get("train_receipts_by_seed", {})
            models_by_seed: Dict[int, nn.Module] = bundle.get("models_by_seed", {})
            repro_ok = bool(bundle.get("reproducibility_verified", False))
            contam_free = bool(bundle.get("contamination_free", False))
            added_params = int(bundle.get("added_parameters", 0))
            pre_reasons = list(bundle.get("pre_rejection_reasons", []))

            seeds = tuple(sorted(conf_reports))
            if not seeds:
                raw_ps_base.append(1.0)
                raw_ps_ctrl.append(1.0)
                prelim.append(
                    {
                        "kwargs": {
                            "candidate_id": cid,
                            "candidate_name": cname,
                            "policy_digest": policy.digest(),
                            "exploratory_panel_digest": exploratory_panel.sealed_digest,
                            "confirmation_panel_digest": confirmation_panel.sealed_digest,
                            "fresh_panel_enforced": True,
                            "qualified_for_review": False,
                            "rejection_reasons": tuple(pre_reasons or ["no_confirmation_runs"]),
                            "seeds_evaluated": (),
                            "exploratory_mean_accuracy": round(exp_acc, 5),
                            "confirmation_mean_accuracy": 0.0,
                            "confirmation_std_accuracy": 0.0,
                            "confirmation_worst_seed_accuracy": 0.0,
                            "baseline_confirmation_accuracy": round(base_acc, 5),
                            "strongest_control_name": strongest_ctrl_name,
                            "strongest_control_accuracy": round(strongest_ctrl_acc, 5),
                            "gain_vs_baseline": round(-base_acc, 5),
                            "excess_over_strong_control": round(-strongest_ctrl_acc, 5),
                            "retention_mean_accuracy": 0.0,
                            "retention_delta": round(-base_ret, 5),
                            "wilson_ci_low": 0.0,
                            "wilson_ci_high": 0.0,
                            "bootstrap_delta_ci_low": 0.0,
                            "bootstrap_delta_ci_high": 0.0,
                            "bootstrap_vs_strong_control_ci_low": 0.0,
                            "bootstrap_vs_strong_control_ci_high": 0.0,
                            "mcnemar_raw_p_vs_baseline": 1.0,
                            "holm_adjusted_p_vs_baseline": 1.0,
                            "mcnemar_raw_p_vs_strong_control": 1.0,
                            "holm_adjusted_p_vs_strong_control": 1.0,
                            "ood_accuracy": 0.0,
                            "compositional_accuracy": 0.0,
                            "counterfactual_consistency": 0.0,
                            "numerical_stability_ok": False,
                            "reproducibility_verified": repro_ok,
                            "contamination_free": contam_free,
                            "semantic_overlap_checked": contam_free,
                            "wall_seconds": float(bundle.get("wall_seconds", 0.0)),
                            "tokens_processed": int(bundle.get("tokens_processed", 0)),
                            "peak_rss_bytes": int(bundle.get("peak_rss_bytes", 0)),
                            "added_parameters": added_params,
                        }
                    }
                )
                continue

            accs, rets, oods, comps, cfs = [], [], [], [], []
            pooled_base, pooled_cand, pooled_ctrl = [], [], []
            hits_tot, n_tot = 0, 0
            wall_s, toks_tot, peak_rss = 0.0, 0, 0
            stab_ok = True
            stab_reasons: List[str] = []

            for s in seeds:
                rep = conf_reports[s]
                accs.append(float(rep.dimensions["generated_answer_accuracy"]["accuracy"]))
                rets.append(float(rep.dimensions["catastrophic_forgetting"]["retention_accuracy"]))
                oods.append(float(rep.dimensions["unseen_problem_structures"]["accuracy"]))
                comps.append(float(rep.dimensions.get("compositional_generalization", {}).get("accuracy", 0.0)))
                cf_r = (rep.counterfactual_both_correct / rep.counterfactual_total) if rep.counterfactual_total > 0 else 0.0
                cfs.append(cf_r)
                hits_tot += int(rep.dimensions["generated_answer_accuracy"]["hits"])
                n_tot += int(rep.dimensions["generated_answer_accuracy"]["total"])
                pooled_base.extend(baseline_confirmation_report.per_item_correct)
                pooled_cand.extend(rep.per_item_correct)
                if s in strongest_ctrl_reps:
                    pooled_ctrl.extend(strongest_ctrl_reps[s].per_item_correct)
                trec = train_receipts.get(s)
                if trec is not None:
                    wall_s += float(trec.wall_seconds)
                    toks_tot += int(trec.tokens_processed)
                    peak_rss = max(peak_rss, int(trec.peak_rss_bytes))
                if s in models_by_seed:
                    ok_s, rs = check_numerical_stability(models_by_seed[s], trec)
                    if not ok_s:
                        stab_ok = False
                        stab_reasons.extend(rs)
            if wall_s == 0.0:
                wall_s = float(bundle.get("wall_seconds", 0.0))
            if toks_tot == 0:
                toks_tot = int(bundle.get("tokens_processed", 0))
            peak_rss = max(peak_rss, int(bundle.get("peak_rss_bytes", 0)))

            mean_acc = sum(accs) / len(accs)
            std_acc = math.sqrt(sum((a - mean_acc) ** 2 for a in accs) / len(accs))
            worst_acc = min(accs)
            mean_ret = sum(rets) / len(rets)
            mean_ood = sum(oods) / len(oods)
            mean_comp = sum(comps) / len(comps)
            mean_cf = sum(cfs) / len(cfs)

            gain_base = mean_acc - base_acc
            excess_ctrl = mean_acc - strongest_ctrl_acc
            ret_delta = mean_ret - base_ret
            _, w_lo, w_hi = wilson_ci(hits_tot, n_tot)
            mc_base = mcnemar_exact_p(pooled_base, pooled_cand)
            raw_p_base = float(mc_base["exact_two_sided_p"])
            b_lo, b_hi = paired_bootstrap_ci(pooled_base, pooled_cand)

            if pooled_ctrl and len(pooled_ctrl) == len(pooled_cand):
                mc_ctrl = mcnemar_exact_p(pooled_ctrl, pooled_cand)
                raw_p_ctrl = float(mc_ctrl["exact_two_sided_p"])
                c_lo, c_hi = paired_bootstrap_ci(pooled_ctrl, pooled_cand)
            else:
                raw_p_ctrl = 1.0
                c_lo, c_hi = 0.0, 0.0

            reasons: List[str] = list(pre_reasons) + list(stab_reasons)
            if len(seeds) < policy.min_confirmation_seeds:
                reasons.append(f"insufficient_seeds:{len(seeds)}<{policy.min_confirmation_seeds}")
            if not stab_ok:
                reasons.append("numerical_stability_failed")
            if not repro_ok:
                reasons.append("reproducibility_failed")
            if not contam_free:
                reasons.append("contamination_detected")
            if gain_base < policy.min_gain_vs_untrained_baseline:
                reasons.append(f"insufficient_baseline_gain:{gain_base:.4f}<{policy.min_gain_vs_untrained_baseline:.4f}")
            if excess_ctrl < policy.min_excess_over_strong_control:
                reasons.append(
                    f"did_not_beat_strong_control({strongest_ctrl_name}):{excess_ctrl:.4f}<{policy.min_excess_over_strong_control:.4f}"
                )
            if ret_delta < -policy.max_retention_drop:
                reasons.append(f"retention_drop_exceeded:{ret_delta:.4f}<-{policy.max_retention_drop:.4f}")

            raw_ps_base.append(raw_p_base)
            raw_ps_ctrl.append(raw_p_ctrl)
            prelim.append(
                {
                    "reasons_pre_holm": reasons,
                    "kwargs": {
                        "candidate_id": cid,
                        "candidate_name": cname,
                        "policy_digest": policy.digest(),
                        "exploratory_panel_digest": exploratory_panel.sealed_digest,
                        "confirmation_panel_digest": confirmation_panel.sealed_digest,
                        "fresh_panel_enforced": True,
                        "qualified_for_review": False,
                        "rejection_reasons": (),
                        "seeds_evaluated": seeds,
                        "exploratory_mean_accuracy": round(exp_acc, 5),
                        "confirmation_mean_accuracy": round(mean_acc, 5),
                        "confirmation_std_accuracy": round(std_acc, 5),
                        "confirmation_worst_seed_accuracy": round(worst_acc, 5),
                        "baseline_confirmation_accuracy": round(base_acc, 5),
                        "strongest_control_name": strongest_ctrl_name,
                        "strongest_control_accuracy": round(strongest_ctrl_acc, 5),
                        "gain_vs_baseline": round(gain_base, 5),
                        "excess_over_strong_control": round(excess_ctrl, 5),
                        "retention_mean_accuracy": round(mean_ret, 5),
                        "retention_delta": round(ret_delta, 5),
                        "wilson_ci_low": round(w_lo, 5),
                        "wilson_ci_high": round(w_hi, 5),
                        "bootstrap_delta_ci_low": b_lo,
                        "bootstrap_delta_ci_high": b_hi,
                        "bootstrap_vs_strong_control_ci_low": c_lo,
                        "bootstrap_vs_strong_control_ci_high": c_hi,
                        "mcnemar_raw_p_vs_baseline": round(raw_p_base, 6),
                        "holm_adjusted_p_vs_baseline": round(raw_p_base, 6),
                        "mcnemar_raw_p_vs_strong_control": round(raw_p_ctrl, 6),
                        "holm_adjusted_p_vs_strong_control": round(raw_p_ctrl, 6),
                        "ood_accuracy": round(mean_ood, 5),
                        "compositional_accuracy": round(mean_comp, 5),
                        "counterfactual_consistency": round(mean_cf, 5),
                        "numerical_stability_ok": stab_ok,
                        "reproducibility_verified": repro_ok,
                        "contamination_free": contam_free,
                        "semantic_overlap_checked": contam_free,
                        "wall_seconds": round(wall_s, 5),
                        "tokens_processed": toks_tot,
                        "peak_rss_bytes": peak_rss,
                        "added_parameters": added_params,
                    },
                }
            )

        adj_ps_base = holm_bonferroni(raw_ps_base)
        adj_ps_ctrl = holm_bonferroni(raw_ps_ctrl)
        verdicts: List[ConfirmationVerdict] = []
        for item, adj_pb, adj_pc in zip(prelim, adj_ps_base, adj_ps_ctrl):
            kw = item["kwargs"]
            kw["holm_adjusted_p_vs_baseline"] = round(float(adj_pb), 6)
            kw["holm_adjusted_p_vs_strong_control"] = round(float(adj_pc), 6)
            reasons = list(item.get("reasons_pre_holm", kw["rejection_reasons"]))
            if kw["seeds_evaluated"] and adj_pb > policy.max_holm_alpha:
                reasons.append(f"holm_p_exceeded:{adj_pb:.4f}>{policy.max_holm_alpha:.4f}")
            # Integrated branch public panels are exploratory evidence only.
            reasons.append("independent_private_acceptance_required")
            kw["rejection_reasons"] = tuple(reasons)
            kw["qualified_for_review"] = len(reasons) == 0
            verdicts.append(ConfirmationVerdict(**kw))
        return verdicts
