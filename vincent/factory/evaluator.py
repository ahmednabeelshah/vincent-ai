"""Universal Intelligence Evaluator — sealed panels, matched controls, statistical intervals.

Measures all 12 required scientific dimensions:
  1. generated_answer_accuracy
  2. primitive_mastery
  3. compositional_generalization
  4. unseen_problem_structures (OOD)
  5. reasoning_depth
  6. memory_retention
  7. cross_domain_transfer
  8. self_correction
  9. robustness (perturbation / distractor stability)
 10. confidence_calibration (ECE + Brier)
 11. catastrophic_forgetting (retention delta vs parent)
 12. computational_efficiency (accuracy / wall-sec & tokens/sec)

ANTI-ARBITRARY-SCORE GUARD: Never emits a synthetic "frontier intelligence score"
or equates synthetic accuracy with frontier-model intelligence. All dimensions
are reported separately with Wilson 95% confidence intervals and exact paired
McNemar p-values against competitive baselines.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .contracts import process_memory_stats, require, stable_digest
from .curriculum import CurriculumEngine, CurriculumTask, DOMAINS
from .diagnostics import compute_ece

PredictFn = Callable[[str], Tuple[str, float, int]]


def wilson_ci(hits: int, total: int, z: float = 1.959963984540054) -> Tuple[float, float, float]:
    """Wilson score interval for binomial proportion (mean, lower, upper)."""
    require(total >= 0 and 0 <= hits <= total, "Invalid binomial counts")
    if total == 0:
        return 0.0, 0.0, 0.0
    p = hits / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return float(p), float(max(0.0, center - margin)), float(min(1.0, center + margin))


def mcnemar_exact_p(baseline_hits: Sequence[bool], candidate_hits: Sequence[bool]) -> Dict[str, Any]:
    """Two-sided exact McNemar test on paired item-level binary outcomes."""
    require(len(baseline_hits) == len(candidate_hits), "Paired outcomes length mismatch")
    wins = sum(1 for b, c in zip(baseline_hits, candidate_hits) if (not b) and c)
    losses = sum(1 for b, c in zip(baseline_hits, candidate_hits) if b and (not c))
    n = wins + losses
    if n == 0:
        p_val = 1.0
    else:
        k = min(wins, losses)
        tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0 ** n)
        p_val = min(1.0, 2.0 * tail)
    return {
        "paired_n": len(baseline_hits),
        "candidate_wins": wins,
        "candidate_losses": losses,
        "net_gain": wins - losses,
        "exact_two_sided_p": float(p_val),
    }


@dataclass(frozen=True)
class SealedEvaluationPanel:
    """Immutable, cryptographically sealed panel blocked from training ingestion."""

    panel_name: str
    split: str
    seed: int
    tasks: Tuple[CurriculumTask, ...]
    sealed_digest: str
    training_reuse_prohibited: bool = True

    def __post_init__(self) -> None:
        require(self.split in ("heldout", "retention"), "Sealed panels must use heldout or retention split")
        require(self.training_reuse_prohibited is True, "Sealed panels cannot permit training reuse")

    def problem_ids(self) -> frozenset[str]:
        return frozenset(t.problem_id for t in self.tasks)

    def semantic_ids(self) -> frozenset[str]:
        return frozenset(t.semantic_id for t in self.tasks)


@dataclass
class EvaluationReport:
    """Complete multi-axis scientific evaluation receipt (no arbitrary composite IQ)."""

    model_label: str
    panel_digest: str
    seed: int
    dimensions: Dict[str, Dict[str, Any]]
    per_domain: Dict[str, Dict[str, Any]]
    per_item_correct: List[bool]
    counterfactual_both_correct: int
    counterfactual_total: int
    wall_seconds: float
    tokens_generated: int
    peak_rss_bytes: int
    frontier_intelligence_claimed: bool = False
    arbitrary_composite_score_emitted: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class UniversalEvaluator:
    """Builds sealed panels and executes reproducible 12-axis evaluations."""

    def __init__(self, curriculum: Optional[CurriculumEngine] = None) -> None:
        self.curriculum = curriculum or CurriculumEngine()
        self._sealed_panels: Dict[str, SealedEvaluationPanel] = {}

    def create_sealed_panel(
        self,
        panel_name: str,
        domains: Sequence[str],
        *,
        split: str = "heldout",
        per_domain: int = 4,
        complexities: Sequence[int] = (1, 2),
        include_ood: bool = True,
        seed: int = 261218,
        independent_ood: bool = False,
    ) -> SealedEvaluationPanel:
        require(split in ("heldout", "retention"), f"Sealed panel split must be heldout/retention, got {split}")
        eng = CurriculumEngine(master_seed=seed)
        tasks: List[CurriculumTask] = []
        for comp in complexities:
            tasks.extend(eng.build_split_panel(domains, split=split, per_domain=per_domain, complexity=comp, ood_structure=False))
        if include_ood:
            # Otherwise ID and OOD rows at index i reuse their underlying random draw.
            ood = CurriculumEngine(master_seed=seed + 15485863) if independent_ood else eng
            tasks.extend(ood.build_split_panel(domains, split=split, per_domain=max(1, per_domain // 2), complexity=max(complexities), ood_structure=True))
        for t in tasks:
            self.curriculum.firewall.register(t)
        digest = stable_digest([panel_name, split, seed, [t.problem_id for t in tasks]])
        panel = SealedEvaluationPanel(
            panel_name=panel_name,
            split=split,
            seed=seed,
            tasks=tuple(tasks),
            sealed_digest=digest,
        )
        self._sealed_panels[panel_name] = panel
        return panel

    def assert_not_in_sealed_panels(self, training_tasks: Sequence[CurriculumTask]) -> None:
        """Fail closed if ANY training task overlaps a sealed evaluation panel."""
        sealed_pids = set()
        sealed_sids = set()
        for panel in self._sealed_panels.values():
            sealed_pids.update(panel.problem_ids())
            sealed_sids.update(panel.semantic_ids())
        for t in training_tasks:
            require(t.problem_id not in sealed_pids, f"Sealed panel leakage (problem_id): {t.problem_id}")
            require(t.semantic_id not in sealed_sids, f"Sealed panel leakage (semantic_id): {t.semantic_id}")

    def evaluate(
        self,
        model_label: str,
        predict_fn: PredictFn,
        panel: SealedEvaluationPanel,
        *,
        retention_panel: Optional[SealedEvaluationPanel] = None,
        parent_retention_accuracy: Optional[float] = None,
        trained_domains: Optional[Sequence[str]] = None,
        evaluate_counterfactuals: bool = True,
        evaluate_robustness: bool = True,
        evaluate_self_correction: bool = True,
    ) -> EvaluationReport:
        t0 = time.perf_counter()
        per_item_correct: List[bool] = []
        confidences: List[float] = []
        total_tokens = 0

        dom_hits: Dict[str, int] = {}
        dom_tot: Dict[str, int] = {}
        prim_hits = prim_tot = 0
        comp_hits = comp_tot = 0
        ood_hits = ood_tot = 0
        depth_hits = depth_tot = 0
        mem_hits = mem_tot = 0
        xfer_hits = xfer_tot = 0
        rob_hits = rob_tot = 0
        sc_fixed = sc_tried = 0
        cf_both = cf_tot = 0
        brier_sum = 0.0

        trained_set = set(trained_domains or ())

        for task in panel.tasks:
            pred, conf, toks = predict_fn(task.prompt)
            ok = task.verify(pred)
            conf = float(max(0.0, min(1.0, conf)))
            per_item_correct.append(ok)
            confidences.append(conf)
            total_tokens += int(toks)
            brier_sum += (conf - (1.0 if ok else 0.0)) ** 2

            dom_tot[task.domain] = dom_tot.get(task.domain, 0) + 1
            dom_hits[task.domain] = dom_hits.get(task.domain, 0) + int(ok)

            if task.complexity == 1 and not task.is_ood_structure:
                prim_tot += 1
                prim_hits += int(ok)
            if task.domain in ("composition", "relational", "symbolic") or task.complexity >= 2:
                comp_tot += 1
                comp_hits += int(ok)
            if task.is_ood_structure:
                ood_tot += 1
                ood_hits += int(ok)
            if task.complexity >= 2:
                depth_tot += 1
                depth_hits += int(ok)
            if task.domain in ("contextual", "conflicting"):
                mem_tot += 1
                mem_hits += int(ok)
            if trained_set and task.domain not in trained_set:
                xfer_tot += 1
                xfer_hits += int(ok)

            if evaluate_counterfactuals:
                cf = self.curriculum.generate_counterfactual(task)
                cf_pred, _, cf_toks = predict_fn(cf.prompt)
                total_tokens += int(cf_toks)
                cf_tot += 1
                if ok and cf.verify(cf_pred):
                    cf_both += 1

            if evaluate_robustness:
                noisy_prompt = f"NOTE[pad=0] {task.prompt}"
                r_pred, _, r_toks = predict_fn(noisy_prompt)
                total_tokens += int(r_toks)
                rob_tot += 1
                rob_hits += int(task.verify(r_pred))

            if evaluate_self_correction and not ok:
                sc_tried += 1
                retry_prompt = f"{task.prompt} (recheck carefully)"
                s_pred, _, s_toks = predict_fn(retry_prompt)
                total_tokens += int(s_toks)
                if task.verify(s_pred):
                    sc_fixed += 1

        ret_hits = ret_tot = 0
        if retention_panel is not None:
            for rtask in retention_panel.tasks:
                rpred, _, rtoks = predict_fn(rtask.prompt)
                total_tokens += int(rtoks)
                ret_tot += 1
                ret_hits += int(rtask.verify(rpred))

        wall_s = max(time.perf_counter() - t0, 1e-6)
        total_n = len(panel.tasks)
        total_hits = sum(per_item_correct)

        def _pack(h: int, n: int) -> Dict[str, Any]:
            m, lo, hi = wilson_ci(h, n)
            return {"hits": h, "total": n, "accuracy": round(m, 5), "ci95_low": round(lo, 5), "ci95_high": round(hi, 5)}

        ret_acc = (ret_hits / ret_tot) if ret_tot else (total_hits / max(total_n, 1))
        forgetting_delta = (ret_acc - parent_retention_accuracy) if parent_retention_accuracy is not None else 0.0
        ece = compute_ece(confidences, per_item_correct)
        brier = brier_sum / max(total_n, 1)

        dimensions = {
            "generated_answer_accuracy": _pack(total_hits, total_n),
            "primitive_mastery": _pack(prim_hits, prim_tot),
            "compositional_generalization": _pack(comp_hits, comp_tot),
            "unseen_problem_structures": _pack(ood_hits, ood_tot),
            "reasoning_depth": _pack(depth_hits, depth_tot),
            "memory_retention": _pack(mem_hits, mem_tot),
            "cross_domain_transfer": _pack(xfer_hits, xfer_tot),
            "self_correction": _pack(sc_fixed, sc_tried),
            "robustness": _pack(rob_hits, rob_tot),
            "confidence_calibration": {"ece": round(ece, 5), "brier": round(brier, 5)},
            "catastrophic_forgetting": {
                "retention_hits": ret_hits,
                "retention_total": ret_tot,
                "retention_accuracy": round(ret_acc, 5),
                "delta_vs_parent": round(forgetting_delta, 5),
            },
            "computational_efficiency": {
                "wall_seconds": round(wall_s, 5),
                "tokens_generated": total_tokens,
                "tokens_per_second": round(total_tokens / wall_s, 3),
                "accuracy_per_second": round((total_hits / max(total_n, 1)) / wall_s, 5),
            },
        }
        per_domain = {d: _pack(dom_hits[d], dom_tot[d]) for d in sorted(dom_tot)}
        mem = process_memory_stats()
        return EvaluationReport(
            model_label=model_label,
            panel_digest=panel.sealed_digest,
            seed=panel.seed,
            dimensions=dimensions,
            per_domain=per_domain,
            per_item_correct=per_item_correct,
            counterfactual_both_correct=cf_both,
            counterfactual_total=cf_tot,
            wall_seconds=round(wall_s, 5),
            tokens_generated=total_tokens,
            peak_rss_bytes=mem["peak_rss_bytes"],
            frontier_intelligence_claimed=False,
            arbitrary_composite_score_emitted=False,
        )

    @staticmethod
    def compare_reports(baseline: EvaluationReport, candidate: EvaluationReport) -> Dict[str, Any]:
        """Matched paired statistical comparison between baseline and candidate."""
        require(baseline.panel_digest == candidate.panel_digest, "Panel mismatch in paired comparison")
        paired = mcnemar_exact_p(baseline.per_item_correct, candidate.per_item_correct)
        base_acc = baseline.dimensions["generated_answer_accuracy"]["accuracy"]
        cand_acc = candidate.dimensions["generated_answer_accuracy"]["accuracy"]
        return {
            "baseline_label": baseline.model_label,
            "candidate_label": candidate.model_label,
            "panel_digest": baseline.panel_digest,
            "baseline_accuracy": base_acc,
            "candidate_accuracy": cand_acc,
            "accuracy_delta": round(cand_acc - base_acc, 5),
            "counterfactual_delta": candidate.counterfactual_both_correct - baseline.counterfactual_both_correct,
            "mcnemar": paired,
            "frontier_intelligence_claimed": False,
        }
