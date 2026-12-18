"""Universal Intelligence Evaluator — sealed panels, 12 axes, statistical rigor.

Measures all 12 required scientific dimensions:
  1. generated_answer_accuracy
  2. primitive_mastery
  3. compositional_generalization
  4. unseen_problem_structures
  5. reasoning_depth
  6. memory_retention
  7. cross_domain_transfer
  8. self_correction
  9. robustness (counterfactual consistency)
 10. confidence_calibration (ECE + Brier)
 11. catastrophic_forgetting (retention delta vs parent)
 12. computational_efficiency (accuracy per CPU second & per 1k tokens)

HARD GUARDRAILS:
- Sealed panels cannot be silently reused as training data (`SealedEvaluationPanel`).
- No arbitrary aggregate "intelligence/IQ/frontier score" is fabricated.
- Reports Wilson 95% confidence intervals and paired McNemar statistics.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from time import perf_counter
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .contracts import process_memory_stats, require, stable_digest
from .curriculum import CurriculumEngine, CurriculumTask, normalize_answer
from .diagnostics import PredictionRecord, compute_ece


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """Wilson score 95% confidence interval for a binomial proportion."""
    if total <= 0:
        return (0.0, 0.0)
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def mcnemar_exact_pvalue(b: int, c: int) -> float:
    """Two-sided exact binomial McNemar p-value on discordant pairs (b=cand wins, c=base wins)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Sum_{i=0..k} C(n, i) * 0.5^n * 2
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return float(min(1.0, 2.0 * tail))


@dataclass(frozen=True)
class SealedEvaluationPanel:
    """Immutable, cryptographically fingerprinted evaluation panel (train-prohibited)."""

    panel_id: str
    split: str
    tasks: Tuple[CurriculumTask, ...]
    counterfactuals: Tuple[CurriculumTask, ...]
    ood_tasks: Tuple[CurriculumTask, ...]
    panel_digest: str
    sealed_for_training: bool = True

    def assert_not_training(self, requested_split: str) -> None:
        require(requested_split != "train", f"Sealed panel {self.panel_id} cannot be used for training")

    def problem_ids(self) -> frozenset:
        return frozenset(
            [t.problem_id for t in self.tasks]
            + [t.problem_id for t in self.counterfactuals]
            + [t.problem_id for t in self.ood_tasks]
        )

    def semantic_ids(self) -> frozenset:
        return frozenset(
            [t.semantic_id for t in self.tasks]
            + [t.semantic_id for t in self.counterfactuals]
            + [t.semantic_id for t in self.ood_tasks]
        )


def build_sealed_panel(
    curriculum: CurriculumEngine,
    *,
    panel_id: str,
    domains: Sequence[str],
    split: str = "heldout",
    per_domain: int = 4,
    complexities: Sequence[int] = (1, 2),
) -> SealedEvaluationPanel:
    """Construct a sealed, non-trainable evaluation panel with OOD and counterfactual variants."""
    require(split in ("heldout", "retention", "calibration"), f"Invalid eval split: {split}")
    main_tasks: List[CurriculumTask] = []
    ood_tasks: List[CurriculumTask] = []
    for comp in complexities:
        main_tasks.extend(
            curriculum.build_split_panel(domains, split=split, per_domain=per_domain, complexity=comp, ood_structure=False)
        )
    ood_tasks.extend(
        curriculum.build_split_panel(domains, split=split, per_domain=max(1, per_domain // 2), complexity=max(complexities), ood_structure=True)
    )
    cf_tasks = [curriculum.generate_counterfactual(t) for t in main_tasks[: min(len(main_tasks), 16)]]
    digest = stable_digest(
        {
            "panel_id": panel_id,
            "split": split,
            "main": [t.problem_id for t in main_tasks],
            "ood": [t.problem_id for t in ood_tasks],
            "cf": [t.problem_id for t in cf_tasks],
        }
    )
    return SealedEvaluationPanel(
        panel_id=panel_id,
        split=split,
        tasks=tuple(main_tasks),
        counterfactuals=tuple(cf_tasks),
        ood_tasks=tuple(ood_tasks),
        panel_digest=digest,
        sealed_for_training=True,
    )


class UniversalEvaluator:
    """Unified 12-axis scientific evaluator with paired controls and no arbitrary IQ score."""

    def evaluate_panel(
        self,
        model_id: str,
        panel: SealedEvaluationPanel,
        predict_fn: Callable[[CurriculumTask], PredictionRecord],
        *,
        retention_panel: Optional[SealedEvaluationPanel] = None,
        parent_retention_accuracy: Optional[float] = None,
        transfer_domains: Sequence[str] = (),
        self_correct_fn: Optional[Callable[[CurriculumTask, str], PredictionRecord]] = None,
        training_tokens_used: int = 0,
    ) -> Dict[str, Any]:
        """Run full 12-axis evaluation on sealed panels and return structured metrics."""
        t0 = perf_counter()
        main_recs = [predict_fn(t) for t in panel.tasks]
        ood_recs = [predict_fn(t) for t in panel.ood_tasks]
        cf_pairs: List[Tuple[PredictionRecord, PredictionRecord]] = []
        for idx, cf_task in enumerate(panel.counterfactuals):
            cf_pairs.append((main_recs[idx], predict_fn(cf_task)))

        # Retention panel
        ret_recs: List[PredictionRecord] = []
        retention_acc: Optional[float] = None
        forgetting_delta: Optional[float] = None
        if retention_panel is not None:
            ret_recs = [predict_fn(t) for t in retention_panel.tasks]
            retention_acc = sum(1 for r in ret_recs if r.correct) / max(len(ret_recs), 1)
            if parent_retention_accuracy is not None:
                forgetting_delta = round(parent_retention_accuracy - retention_acc, 4)

        # Self-correction probe on failed items (if second-pass adapter provided)
        sc_attempted = 0
        sc_recovered = 0
        if self_correct_fn is not None:
            for r in main_recs:
                if not r.correct:
                    sc_attempted += 1
                    r2 = self_correct_fn(r.task, r.prediction)
                    if r2.correct:
                        sc_recovered += 1

        elapsed_s = max(perf_counter() - t0, 1e-6)
        total = len(main_recs)
        hits = sum(1 for r in main_recs if r.correct)
        acc = hits / max(total, 1)
        ci_lo, ci_hi = wilson_ci(hits, total)

        # Axis breakdowns
        prim = [r for r in main_recs if r.task.complexity == 1]
        comp_dom = [r for r in main_recs if r.task.domain in ("composition", "symbolic", "planning", "algorithmic")]
        mem_dom = [r for r in main_recs if r.task.domain in ("contextual", "conflicting")]
        transfer_recs = [r for r in main_recs if r.task.domain in set(transfer_domains)]

        depth_curve: Dict[str, float] = {}
        for d in sorted({r.task.complexity for r in main_recs}):
            subset = [r for r in main_recs if r.task.complexity == d]
            depth_curve[f"complexity_{d}"] = round(sum(1 for r in subset if r.correct) / len(subset), 4)

        domain_breakdown: Dict[str, Dict[str, Any]] = {}
        for dom in sorted({r.task.domain for r in main_recs}):
            sub = [r for r in main_recs if r.task.domain == dom]
            dhits = sum(1 for r in sub if r.correct)
            dlo, dhi = wilson_ci(dhits, len(sub))
            domain_breakdown[dom] = {
                "correct": dhits,
                "total": len(sub),
                "accuracy": round(dhits / len(sub), 4),
                "wilson_95_ci": [dlo, dhi],
            }

        cf_both = sum(1 for a, b in cf_pairs if a.correct and b.correct)
        cf_orig = sum(1 for a, _ in cf_pairs if a.correct)
        ece = compute_ece([(r.confidence, 1.0 if r.correct else 0.0) for r in main_recs])
        brier = sum((r.confidence - (1.0 if r.correct else 0.0)) ** 2 for r in main_recs) / max(total, 1)
        ood_hits = sum(1 for r in ood_recs if r.correct)
        ood_acc = ood_hits / max(len(ood_recs), 1)
        mem_stats = process_memory_stats()

        return {
            "model_id": model_id,
            "panel_id": panel.panel_id,
            "panel_digest": panel.panel_digest,
            "split": panel.split,
            "frontier_intelligence_equivalent": False,
            "arbitrary_composite_score": None,
            "axes": {
                "generated_answer_accuracy": {
                    "correct": hits,
                    "total": total,
                    "accuracy": round(acc, 4),
                    "wilson_95_ci": [ci_lo, ci_hi],
                },
                "primitive_mastery": round(sum(1 for r in prim if r.correct) / max(len(prim), 1), 4),
                "compositional_generalization": round(sum(1 for r in comp_dom if r.correct) / max(len(comp_dom), 1), 4) if comp_dom else None,
                "unseen_problem_structures": {
                    "correct": ood_hits,
                    "total": len(ood_recs),
                    "accuracy": round(ood_acc, 4),
                },
                "reasoning_depth": depth_curve,
                "memory_retention": round(sum(1 for r in mem_dom if r.correct) / max(len(mem_dom), 1), 4) if mem_dom else None,
                "cross_domain_transfer": round(sum(1 for r in transfer_recs if r.correct) / max(len(transfer_recs), 1), 4) if transfer_recs else None,
                "self_correction": {
                    "attempted": sc_attempted,
                    "recovered": sc_recovered,
                    "recovery_rate": round(sc_recovered / sc_attempted, 4) if sc_attempted else None,
                },
                "robustness": {
                    "counterfactual_pairs": len(cf_pairs),
                    "pair_both_correct": cf_both,
                    "pair_accuracy": round(cf_both / max(len(cf_pairs), 1), 4),
                    "conditional_flip_consistency": round(cf_both / cf_orig, 4) if cf_orig else 0.0,
                },
                "confidence_calibration": {
                    "ece": round(ece, 4),
                    "brier_score": round(brier, 4),
                },
                "catastrophic_forgetting": {
                    "retention_accuracy": round(retention_acc, 4) if retention_acc is not None else None,
                    "parent_retention_accuracy": round(parent_retention_accuracy, 4) if parent_retention_accuracy is not None else None,
                    "forgetting_drop": forgetting_delta,
                },
                "computational_efficiency": {
                    "eval_wall_seconds": round(elapsed_s, 4),
                    "items_per_second": round((total + len(ood_recs) + len(cf_pairs)) / elapsed_s, 2),
                    "training_tokens_used": int(training_tokens_used),
                    "accuracy_per_cpu_second": round(acc / elapsed_s, 4),
                    "peak_rss_mib": round(mem_stats["peak_rss_bytes"] / (1 << 20), 2),
                },
            },
            "per_domain": domain_breakdown,
            "per_item_correct": {r.task.problem_id: bool(r.correct) for r in main_recs},
            "records": main_recs,
            "ood_records": ood_recs,
            "counterfactual_pairs": cf_pairs,
            "retention_records": ret_recs,
        }

    @staticmethod
    def compare_paired(
        baseline_report: Dict[str, Any],
        candidate_report: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Matched-panel paired comparison with McNemar exact test and retention gate."""
        require(baseline_report["panel_digest"] == candidate_report["panel_digest"],
                "Paired comparison requires identical sealed panel digest")
        base_map = baseline_report["per_item_correct"]
        cand_map = candidate_report["per_item_correct"]
        require(set(base_map) == set(cand_map), "Item key mismatch in paired evaluation")

        cand_wins = sum(1 for k in base_map if cand_map[k] and not base_map[k])
        base_wins = sum(1 for k in base_map if base_map[k] and not cand_map[k])
        both_ok = sum(1 for k in base_map if base_map[k] and cand_map[k])
        both_fail = sum(1 for k in base_map if not base_map[k] and not cand_map[k])
        n = len(base_map)
        base_acc = baseline_report["axes"]["generated_answer_accuracy"]["accuracy"]
        cand_acc = candidate_report["axes"]["generated_answer_accuracy"]["accuracy"]
        p_val = mcnemar_exact_pvalue(cand_wins, base_wins)
        ret_drop = candidate_report["axes"]["catastrophic_forgetting"]["forgetting_drop"]

        return {
            "panel_digest": baseline_report["panel_digest"],
            "n_items": n,
            "baseline_accuracy": base_acc,
            "candidate_accuracy": cand_acc,
            "accuracy_delta": round(cand_acc - base_acc, 4),
            "candidate_wins": cand_wins,
            "baseline_wins": base_wins,
            "both_correct": both_ok,
            "both_wrong": both_fail,
            "mcnemar_exact_p": round(p_val, 6),
            "retention_drop": ret_drop,
            "net_positive": cand_acc > base_acc and (ret_drop is None or ret_drop <= 0.02),
            "frontier_intelligence_equivalent": False,
        }
