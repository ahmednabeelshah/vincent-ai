"""G. Independent Scientific Verification Engine for Vincent Research Intelligence (VRI).

Enforces rigorous empirical verification before any invented mechanism can be
registered for independent human review:
  - Matched baseline comparisons (unexpanded, parameter-matched residual, random search, fixed search)
  - Independent held-out evaluation on cryptographically sealed panels
  - Multiple-seed validation (mean, std, worst-seed)
  - OOD generalization & counterfactual consistency testing
  - Retention preservation testing (hard catastrophic-forgetting guard)
  - Numerical stability audit (parameters, loss history, grad norms, logits)
  - Resource efficiency measurement (CPU wall time, peak RSS, tokens, added params)
  - Statistical uncertainty (Wilson 95% CIs, paired bootstrap 95% CI, McNemar exact p-values)
    and Holm-Bonferroni multiple-comparison correction
  - Reproducibility replay check & sealed-panel contamination audit
"""
from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn

from vincent.factory.evaluator import EvaluationReport, SealedEvaluationPanel, mcnemar_exact_p, wilson_ci
from vincent.factory.orchestrator import TrainingReceipt
from vincent.factory.search import holm_bonferroni

from .contracts import VerificationVerdict, model_state_digest, require


def paired_bootstrap_ci(
    baseline_hits: Sequence[bool],
    candidate_hits: Sequence[bool],
    *,
    n_resamples: int = 400,
    seed: int = 261218,
) -> Tuple[float, float]:
    """Non-parametric paired bootstrap 95% confidence interval for accuracy delta."""
    require(len(baseline_hits) == len(candidate_hits), "Paired length mismatch")
    n = len(baseline_hits)
    if n == 0:
        return 0.0, 0.0
    rng = random.Random(seed)
    diffs = [(1.0 if c else 0.0) - (1.0 if b else 0.0) for b, c in zip(baseline_hits, candidate_hits)]
    samples: List[float] = []
    for _ in range(n_resamples):
        acc = 0.0
        for _j in range(n):
            acc += diffs[rng.randrange(n)]
        samples.append(acc / n)
    samples.sort()
    lo_idx = max(0, int(0.025 * len(samples)))
    hi_idx = min(len(samples) - 1, int(0.975 * len(samples)))
    return round(samples[lo_idx], 5), round(samples[hi_idx], 5)


def check_numerical_stability(
    model: nn.Module,
    receipt: Optional[TrainingReceipt] = None,
) -> Tuple[bool, List[str]]:
    """Audit parameter finiteness, gradient norm finiteness, and bounded loss trajectory."""
    reasons: List[str] = []
    for name, p in model.named_parameters():
        if not bool(torch.isfinite(p).all().item()):
            reasons.append(f"nonfinite_parameter:{name}")
            break
    if receipt is not None:
        if any(not math.isfinite(v) for v in receipt.loss_history):
            reasons.append("nonfinite_loss_history")
        if any(not math.isfinite(v) for v in receipt.grad_norm_history):
            reasons.append("nonfinite_grad_norm_history")
        if len(receipt.loss_history) >= 2 and receipt.loss_history[-1] > receipt.loss_history[0] * 2.0 + 2.0:
            reasons.append("divergent_loss_trajectory")
    return len(reasons) == 0, reasons


class IndependentVerificationEngine:
    """Evaluates multi-seed candidate bundles against all controls and statistical gates."""

    def verify_arm_suite(
        self,
        *,
        baseline_reports_by_seed: Dict[int, EvaluationReport],
        candidate_runs: Sequence[Dict[str, Any]],
        matched_control_mean_acc: float,
        random_control_mean_acc: float,
        fixed_control_mean_acc: float,
        min_gain_vs_baseline: float = 0.05,
        max_retention_drop: float = 0.08,
        require_beat_fixed_or_random: bool = False,
    ) -> List[VerificationVerdict]:
        """Compute full statistical, retention, stability, and efficiency verdicts with Holm-Bonferroni."""
        require(len(baseline_reports_by_seed) >= 1, "At least one baseline seed report required")
        seeds_sorted = sorted(baseline_reports_by_seed)
        base_accs = [
            baseline_reports_by_seed[s].dimensions["generated_answer_accuracy"]["accuracy"]
            for s in seeds_sorted
        ]
        base_rets = [
            baseline_reports_by_seed[s].dimensions["catastrophic_forgetting"]["retention_accuracy"]
            for s in seeds_sorted
        ]
        base_mean_acc = sum(base_accs) / len(base_accs)
        base_mean_ret = sum(base_rets) / len(base_rets)

        prelim: List[Dict[str, Any]] = []
        raw_ps: List[float] = []

        for run in candidate_runs:
            inv_id = str(run["invention_id"])
            inv_name = str(run["invention_name"])
            seed_reports: Dict[int, EvaluationReport] = run["eval_reports_by_seed"]
            seed_receipts: Dict[int, TrainingReceipt] = run["train_receipts_by_seed"]
            seed_models: Dict[int, nn.Module] = run.get("models_by_seed", {})
            added_params = int(run.get("added_parameters", 0))
            repro_ok = bool(run.get("reproducibility_verified", False))
            contam_free = bool(run.get("contamination_free", False))
            pre_reject = list(run.get("pre_rejection_reasons", []))

            run_seeds = sorted(seed_reports)
            if not run_seeds:
                prelim.append(
                    {
                        "run": run,
                        "raw_p": 1.0,
                        "verdict_kwargs": {
                            "invention_id": inv_id,
                            "invention_name": inv_name,
                            "qualified_for_review": False,
                            "rejection_reasons": pre_reject or ["no_seed_evaluations_completed"],
                            "seeds_evaluated": [],
                            "mean_heldout_accuracy": 0.0,
                            "std_heldout_accuracy": 0.0,
                            "worst_seed_accuracy": 0.0,
                            "baseline_mean_accuracy": round(base_mean_acc, 5),
                            "accuracy_gain_vs_baseline": round(-base_mean_acc, 5),
                            "accuracy_gain_vs_matched_control": round(-matched_control_mean_acc, 5),
                            "accuracy_gain_vs_random_control": round(-random_control_mean_acc, 5),
                            "accuracy_gain_vs_fixed_control": round(-fixed_control_mean_acc, 5),
                            "wilson_ci_low": 0.0,
                            "wilson_ci_high": 0.0,
                            "bootstrap_delta_ci_low": 0.0,
                            "bootstrap_delta_ci_high": 0.0,
                            "mcnemar_raw_p": 1.0,
                            "holm_adjusted_p": 1.0,
                            "ood_accuracy": 0.0,
                            "counterfactual_consistency": 0.0,
                            "retention_mean_accuracy": 0.0,
                            "retention_delta": round(-base_mean_ret, 5),
                            "numerical_stability_ok": False,
                            "reproducibility_verified": repro_ok,
                            "contamination_free": contam_free,
                            "wall_seconds": float(run.get("wall_seconds", 0.0)),
                            "peak_rss_bytes": int(run.get("peak_rss_bytes", 0)),
                            "tokens_processed": int(run.get("tokens_processed", 0)),
                            "added_parameters": added_params,
                            "gain_per_cpu_second": 0.0,
                            "gain_per_1k_tokens": 0.0,
                        },
                    }
                )
                raw_ps.append(1.0)
                continue

            accs: List[float] = []
            rets: List[float] = []
            oods: List[float] = []
            cfs: List[float] = []
            pooled_base_hits: List[bool] = []
            pooled_cand_hits: List[bool] = []
            total_hits = 0
            total_n = 0
            total_wall = 0.0
            total_toks = 0
            max_rss = 0
            stab_ok = True
            stab_reasons: List[str] = []

            for s in run_seeds:
                rep = seed_reports[s]
                trec = seed_receipts.get(s)
                accs.append(rep.dimensions["generated_answer_accuracy"]["accuracy"])
                rets.append(rep.dimensions["catastrophic_forgetting"]["retention_accuracy"])
                oods.append(rep.dimensions["unseen_problem_structures"]["accuracy"])
                cf_rate = (rep.counterfactual_both_correct / rep.counterfactual_total) if rep.counterfactual_total > 0 else 0.0
                cfs.append(cf_rate)
                total_hits += int(rep.dimensions["generated_answer_accuracy"]["hits"])
                total_n += int(rep.dimensions["generated_answer_accuracy"]["total"])
                if s in baseline_reports_by_seed:
                    pooled_base_hits.extend(baseline_reports_by_seed[s].per_item_correct)
                    pooled_cand_hits.extend(rep.per_item_correct)
                if trec is not None:
                    total_wall += float(trec.wall_seconds)
                    total_toks += int(trec.tokens_processed)
                    max_rss = max(max_rss, int(trec.peak_rss_bytes))
                if s in seed_models:
                    s_ok, s_rs = check_numerical_stability(seed_models[s], trec)
                    if not s_ok:
                        stab_ok = False
                        stab_reasons.extend(s_rs)

            mean_acc = sum(accs) / len(accs)
            std_acc = math.sqrt(sum((a - mean_acc) ** 2 for a in accs) / len(accs))
            worst_acc = min(accs)
            mean_ret = sum(rets) / len(rets)
            mean_ood = sum(oods) / len(oods)
            mean_cf = sum(cfs) / len(cfs)

            gain_base = mean_acc - base_mean_acc
            ret_delta = mean_ret - base_mean_ret
            _, w_lo, w_hi = wilson_ci(total_hits, total_n)

            if pooled_base_hits and len(pooled_base_hits) == len(pooled_cand_hits):
                mc = mcnemar_exact_p(pooled_base_hits, pooled_cand_hits)
                raw_p = float(mc["exact_two_sided_p"])
                b_lo, b_hi = paired_bootstrap_ci(pooled_base_hits, pooled_cand_hits)
            else:
                raw_p = 1.0
                b_lo, b_hi = 0.0, 0.0

            reasons: List[str] = list(pre_reject) + list(stab_reasons)
            if not stab_ok:
                reasons.append("numerical_stability_failed")
            if not repro_ok:
                reasons.append("reproducibility_check_failed")
            if not contam_free:
                reasons.append("contamination_detected")
            if gain_base < min_gain_vs_baseline:
                reasons.append(f"insufficient_gain:{gain_base:.4f}<{min_gain_vs_baseline:.4f}")
            if ret_delta < -max_retention_drop:
                reasons.append(f"retention_drop_exceeded:{ret_delta:.4f}<-{max_retention_drop:.4f}")
            if mean_acc < max(fixed_control_mean_acc, random_control_mean_acc, matched_control_mean_acc):
                reasons.append("below_trained_controls")
            if set(run_seeds) != set(seeds_sorted) or set(seed_receipts) != set(seeds_sorted):
                reasons.append("missing_paired_seed_or_training_receipts")
            if len(run_seeds) < 8:
                reasons.append("insufficient_independent_seeds")
            if any(seed_reports[k].panel_digest != baseline_reports_by_seed[k].panel_digest for k in set(run_seeds) & set(seeds_sorted)):
                reasons.append("panel_mismatch")
            if b_lo <= 0:
                reasons.append("nonpositive_paired_lower_bound")
            if any(rets[i] < base_rets[seeds_sorted.index(k)] for i, k in enumerate(run_seeds) if k in seeds_sorted):
                reasons.append("seed_retention_regression")
            # These panels are exposed to development; even a strong result is exploratory only.
            reasons.append("independent_sealed_confirmation_required")

            qualifies = len(reasons) == 0
            eff_wall = max(total_wall, 1e-6)
            eff_toks_k = max(total_toks / 1000.0, 1e-6)

            prelim.append(
                {
                    "run": run,
                    "raw_p": raw_p,
                    "verdict_kwargs": {
                        "invention_id": inv_id,
                        "invention_name": inv_name,
                        "qualified_for_review": qualifies,
                        "rejection_reasons": reasons,
                        "seeds_evaluated": run_seeds,
                        "mean_heldout_accuracy": round(mean_acc, 5),
                        "std_heldout_accuracy": round(std_acc, 5),
                        "worst_seed_accuracy": round(worst_acc, 5),
                        "baseline_mean_accuracy": round(base_mean_acc, 5),
                        "accuracy_gain_vs_baseline": round(gain_base, 5),
                        "accuracy_gain_vs_matched_control": round(mean_acc - matched_control_mean_acc, 5),
                        "accuracy_gain_vs_random_control": round(mean_acc - random_control_mean_acc, 5),
                        "accuracy_gain_vs_fixed_control": round(mean_acc - fixed_control_mean_acc, 5),
                        "wilson_ci_low": round(w_lo, 5),
                        "wilson_ci_high": round(w_hi, 5),
                        "bootstrap_delta_ci_low": b_lo,
                        "bootstrap_delta_ci_high": b_hi,
                        "mcnemar_raw_p": round(raw_p, 6),
                        "holm_adjusted_p": round(raw_p, 6),
                        "ood_accuracy": round(mean_ood, 5),
                        "counterfactual_consistency": round(mean_cf, 5),
                        "retention_mean_accuracy": round(mean_ret, 5),
                        "retention_delta": round(ret_delta, 5),
                        "numerical_stability_ok": stab_ok,
                        "reproducibility_verified": repro_ok,
                        "contamination_free": contam_free,
                        "wall_seconds": round(total_wall, 5),
                        "peak_rss_bytes": max_rss,
                        "tokens_processed": total_toks,
                        "added_parameters": added_params,
                        "gain_per_cpu_second": round(gain_base / eff_wall, 5),
                        "gain_per_1k_tokens": round(gain_base / eff_toks_k, 5),
                    },
                }
            )
            raw_ps.append(raw_p)

        adj_ps = holm_bonferroni(raw_ps)
        verdicts: List[VerificationVerdict] = []
        for item, adj_p in zip(prelim, adj_ps):
            kw = item["verdict_kwargs"]
            kw["holm_adjusted_p"] = round(float(adj_p), 6)
            if adj_p > 0.05:
                kw["rejection_reasons"].append("holm_significance_failed")
                kw["qualified_for_review"] = False
            verdicts.append(VerificationVerdict(**kw))
        return verdicts
