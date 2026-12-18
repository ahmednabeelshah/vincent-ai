"""Programme A — Trading-First & Multi-Domain 3-Seed Generalization Laboratory (`TradingGeneralizationLab`).

Tests whether the Run 50249378699 qualified breakthrough (`antithetic_two_phase_consolidate`:
`0.54167`, `+6.25%` over strongest control, `0.0` retention drop on `causal`/`logic`) generalizes
across:
  - Target specialization domains: `trading` (Vincent's trading-first mandate) + `causal`
  - Multi-domain sealed retention: `logic` + `arithmetic`
  - 3 independent seeds `(261218, 261235, 261257)` for stronger statistical power
  - Identical steps, exact matched tokens, fresh one-time confirmation panel, and UNCHANGED
    `ImmutableAcceptancePolicy` (`min_excess_over_strong_control >= 0.02`, `retention_delta >= -0.02`,
    `holm_p <= 0.10`, `min_confirmation_seeds >= 2`).

Compares 4 strictly matched arms (never repeating the archived 7-arm `causal`-only sweep):
  1. `first_divergence_credit`            — Unconstrained decision-credit control
  2. `dual_rate_anchor_baseline`          — Verified zero-forgetting dual-rate control
  3. `matched_residual_two_phase`         — Parameter-matched featureless antithetic residual + identical two-phase recipe
  4. `antithetic_two_phase_consolidate`   — Invented architecture + `AntitheticZeroInitModule` + two-phase consolidation
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Dict, List, Sequence, Tuple

from torch import nn

from vincent.factory import SealedEvaluationPanel, VincentFactoryLM, model_state_digest
from vincent.factory.cognitive import MatchedResidualControl
from vincent.factory.evaluator import mcnemar_exact_p, wilson_ci
from vincent.factory.orchestrator import AsciiCodec
from vincent.factory.search import holm_bonferroni
from vincent.vri.verification import paired_bootstrap_ci

from .contracts import ImmutableAcceptancePolicy, require
from .dual_rate_research import AntitheticZeroInitModule
from .retention_frontier import train_retention_frontier_arm
from .verification import SealedVerificationAuthority

TRADING_GENERALIZATION_ARMS: Tuple[str, ...] = (
    "first_divergence_credit",
    "dual_rate_anchor_baseline",
    "matched_residual_two_phase",
    "antithetic_two_phase_consolidate",
)


@dataclass(frozen=True)
class TradingGeneralizationVerdict:
    arm: str
    arm_role: str
    seeds: Tuple[int, ...]
    steps_per_seed: int
    tokens_processed: int
    trainable_parameters: int
    frozen_parameters: int
    exploratory_mean_accuracy: float
    confirmation_mean_accuracy: float
    confirmation_std_accuracy: float
    confirmation_worst_seed_accuracy: float
    per_domain_confirmation_accuracy: Dict[str, float]
    baseline_confirmation_accuracy: float
    gain_vs_baseline: float
    strongest_control_name: str
    strongest_control_accuracy: float
    excess_over_strong_control: float
    baseline_retention_accuracy: float
    retention_mean_accuracy: float
    retention_delta: float
    ood_accuracy: float
    counterfactual_consistency: float
    wilson_ci_low: float
    wilson_ci_high: float
    bootstrap_delta_vs_baseline_ci: Tuple[float, float]
    bootstrap_delta_vs_strong_control_ci: Tuple[float, float]
    mcnemar_p_vs_baseline: float
    holm_p_vs_baseline: float
    mcnemar_p_vs_strong_control: float
    holm_p_vs_strong_control: float
    preserves_retention_strict: bool
    beats_strongest_control: bool
    qualified_under_immutable_policy: bool
    rejection_reasons: Tuple[str, ...]
    reproducibility_verified: bool
    parent_immutable_verified: bool
    wall_seconds: float
    peak_rss_bytes: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class TradingGeneralizationLab:
    """3-seed trading-first + multi-domain retention generalization verification lab."""

    CONTROL_ARMS = frozenset({"first_divergence_credit", "dual_rate_anchor_baseline", "matched_residual_two_phase"})

    def __init__(self, *, authority: SealedVerificationAuthority) -> None:
        self.authority = authority
        self.codec = AsciiCodec()

    def run_study(
        self,
        *,
        parent_model: VincentFactoryLM,
        train_tasks: Sequence[Any],
        replay_tasks: Sequence[Any],
        exploratory_panel: SealedEvaluationPanel,
        confirmation_panel: SealedEvaluationPanel,
        retention_panel: SealedEvaluationPanel,
        extension_module: nn.Module,
        arms: Sequence[str] = TRADING_GENERALIZATION_ARMS,
        seeds: Sequence[int] = (261218, 261235, 261257),
        steps: int = 32,
        lr: float = 4.5e-3,
    ) -> Dict[str, Any]:
        policy: ImmutableAcceptancePolicy = self.authority.policy
        parent_sha = model_state_digest(parent_model)
        self.authority.assert_train_tasks_uncontaminated(list(train_tasks) + list(replay_tasks))
        require(confirmation_panel.sealed_digest != exploratory_panel.sealed_digest, "Confirmation must differ from exploratory")

        anti_probe = AntitheticZeroInitModule(extension_module, d_model=int(parent_model.d_model), seed=seeds[0])
        anti_verify = anti_probe.verify_step0_and_grad_flow()
        require(anti_verify["exact_step0_preserved"], "AntitheticZeroInitModule violated step-0 preservation")
        require(anti_verify["inner_grad_flow_active_at_step0"], "AntitheticZeroInitModule lacked step-0 inner gradients")

        base_conf = self.authority.evaluator.evaluate(
            "trading_gen_baseline",
            self.codec.make_predict_fn(parent_model),
            confirmation_panel,
            retention_panel=retention_panel,
            evaluate_counterfactuals=True,
            evaluate_robustness=False,
            evaluate_self_correction=False,
        )
        base_acc = float(base_conf.dimensions["generated_answer_accuracy"]["accuracy"])
        base_ret = float(base_conf.dimensions["catastrophic_forgetting"]["retention_accuracy"])
        base_per_dom = {d: round(float(v["accuracy"]), 5) for d, v in base_conf.per_domain.items()}

        ext_params = int(sum(p.numel() for p in extension_module.parameters()))
        matched_rank = max(4, int(round(ext_params / max(2 * int(parent_model.d_model), 1))))
        matched_ctrl_mod = MatchedResidualControl(d_model=int(parent_model.d_model), rank=matched_rank)

        raw_runs: Dict[str, Dict[str, Any]] = {}
        for arm in arms:
            mod_arm = matched_ctrl_mod if arm == "matched_residual_two_phase" else extension_module
            exp_accs, conf_reps = [], {}
            toks_tot, wall_tot, peak_rss = 0, 0.0, 0
            n_tr, n_fr = 0, 0
            repro_ok = False

            for idx, s in enumerate(seeds):
                trained, info = train_retention_frontier_arm(
                    parent_model,
                    arm=arm,
                    train_tasks=train_tasks,
                    replay_tasks=replay_tasks,
                    extension_module=mod_arm,
                    extension_name=f"tg_{arm[:10]}",
                    steps=steps,
                    lr=lr,
                    seed=int(s),
                )
                if idx == 0:
                    _, ra = train_retention_frontier_arm(
                        parent_model, arm=arm, train_tasks=train_tasks, replay_tasks=replay_tasks,
                        extension_module=mod_arm, extension_name=f"tg_{arm[:10]}", steps=min(2, steps), lr=lr, seed=int(s),
                    )
                    _, rb = train_retention_frontier_arm(
                        parent_model, arm=arm, train_tasks=train_tasks, replay_tasks=replay_tasks,
                        extension_module=mod_arm, extension_name=f"tg_{arm[:10]}", steps=min(2, steps), lr=lr, seed=int(s),
                    )
                    repro_ok = ra["final_state_digest"] == rb["final_state_digest"]

                exp_rep = self.authority.evaluator.evaluate(
                    f"tg_exp_{arm}_s{s}",
                    self.codec.make_predict_fn(trained),
                    exploratory_panel,
                    evaluate_counterfactuals=False,
                    evaluate_robustness=False,
                    evaluate_self_correction=False,
                )
                conf_rep = self.authority.evaluator.evaluate(
                    f"tg_conf_{arm}_s{s}",
                    self.codec.make_predict_fn(trained),
                    confirmation_panel,
                    retention_panel=retention_panel,
                    parent_retention_accuracy=base_ret,
                    evaluate_counterfactuals=True,
                    evaluate_robustness=False,
                    evaluate_self_correction=False,
                )
                exp_accs.append(float(exp_rep.dimensions["generated_answer_accuracy"]["accuracy"]))
                conf_reps[int(s)] = conf_rep
                toks_tot += int(info["tokens_processed"])
                wall_tot += float(info["wall_seconds"])
                peak_rss = max(peak_rss, int(info["peak_rss_bytes"]))
                n_tr, n_fr = int(info["trainable_parameters"]), int(info["frozen_parameters"])

            mean_conf = sum(r.dimensions["generated_answer_accuracy"]["accuracy"] for r in conf_reps.values()) / max(len(conf_reps), 1)
            raw_runs[arm] = {
                "arm_role": "control" if arm in self.CONTROL_ARMS else "qualified_candidate",
                "exp_mean": sum(exp_accs) / max(len(exp_accs), 1),
                "conf_mean": mean_conf,
                "conf_reps": conf_reps,
                "tokens": toks_tot,
                "wall": wall_tot,
                "rss": peak_rss,
                "n_tr": n_tr,
                "n_fr": n_fr,
                "repro_ok": repro_ok,
            }

        ctrl_names = [a for a in arms if a in self.CONTROL_ARMS]
        strongest_ctrl = max(sorted(ctrl_names), key=lambda a: raw_runs[a]["conf_mean"])
        strongest_ctrl_acc = float(raw_runs[strongest_ctrl]["conf_mean"])
        strongest_ctrl_reps = raw_runs[strongest_ctrl]["conf_reps"]

        prelim: List[Dict[str, Any]] = []
        raw_ps_base: List[float] = []
        raw_ps_ctrl: List[float] = []

        for arm in arms:
            r = raw_runs[arm]
            conf_reps = r["conf_reps"]
            accs, rets, oods, cfs = [], [], [], []
            dom_totals: Dict[str, List[float]] = {}
            pooled_base, pooled_cand, pooled_ctrl = [], [], []
            hits_tot, n_tot = 0, 0
            for s in sorted(conf_reps):
                rep = conf_reps[s]
                accs.append(float(rep.dimensions["generated_answer_accuracy"]["accuracy"]))
                rets.append(float(rep.dimensions["catastrophic_forgetting"]["retention_accuracy"]))
                oods.append(float(rep.dimensions["unseen_problem_structures"]["accuracy"]))
                cfs.append((rep.counterfactual_both_correct / rep.counterfactual_total) if rep.counterfactual_total > 0 else 0.0)
                for d, dv in rep.per_domain.items():
                    dom_totals.setdefault(d, []).append(float(dv["accuracy"]))
                hits_tot += int(rep.dimensions["generated_answer_accuracy"]["hits"])
                n_tot += int(rep.dimensions["generated_answer_accuracy"]["total"])
                pooled_base.extend(base_conf.per_item_correct)
                pooled_cand.extend(rep.per_item_correct)
                if s in strongest_ctrl_reps:
                    pooled_ctrl.extend(strongest_ctrl_reps[s].per_item_correct)

            mean_acc = sum(accs) / len(accs)
            std_acc = math.sqrt(sum((a - mean_acc) ** 2 for a in accs) / len(accs))
            worst_acc = min(accs)
            mean_ret = sum(rets) / len(rets)
            ret_delta = mean_ret - base_ret
            gain_base = mean_acc - base_acc
            excess_ctrl = mean_acc - strongest_ctrl_acc
            per_dom_mean = {d: round(sum(vs) / len(vs), 5) for d, vs in sorted(dom_totals.items())}

            _, w_lo, w_hi = wilson_ci(hits_tot, n_tot)
            p_base = float(mcnemar_exact_p(pooled_base, pooled_cand)["exact_two_sided_p"])
            p_ctrl = float(mcnemar_exact_p(pooled_ctrl, pooled_cand)["exact_two_sided_p"]) if pooled_ctrl else 1.0
            ci_base = paired_bootstrap_ci(pooled_base, pooled_cand)
            ci_ctrl = paired_bootstrap_ci(pooled_ctrl, pooled_cand) if pooled_ctrl else (0.0, 0.0)

            reasons: List[str] = []
            if not r["repro_ok"]:
                reasons.append("reproducibility_failed")
            if len(seeds) < policy.min_confirmation_seeds:
                reasons.append("insufficient_seeds")
            if gain_base < policy.min_gain_vs_untrained_baseline:
                reasons.append(f"insufficient_baseline_gain:{gain_base:.4f}<{policy.min_gain_vs_untrained_baseline:.4f}")
            if excess_ctrl < policy.min_excess_over_strong_control:
                reasons.append(f"did_not_beat_strong_control({strongest_ctrl}):{excess_ctrl:.4f}<{policy.min_excess_over_strong_control:.4f}")
            if ret_delta < -policy.max_retention_drop:
                reasons.append(f"retention_drop_exceeded:{ret_delta:.4f}<-{policy.max_retention_drop:.4f}")

            raw_ps_base.append(p_base)
            raw_ps_ctrl.append(p_ctrl)
            prelim.append(
                {
                    "reasons_pre_holm": reasons,
                    "kw": {
                        "arm": arm,
                        "arm_role": r["arm_role"],
                        "seeds": tuple(int(s) for s in seeds),
                        "steps_per_seed": steps,
                        "tokens_processed": r["tokens"],
                        "trainable_parameters": r["n_tr"],
                        "frozen_parameters": r["n_fr"],
                        "exploratory_mean_accuracy": round(r["exp_mean"], 5),
                        "confirmation_mean_accuracy": round(mean_acc, 5),
                        "confirmation_std_accuracy": round(std_acc, 5),
                        "confirmation_worst_seed_accuracy": round(worst_acc, 5),
                        "per_domain_confirmation_accuracy": per_dom_mean,
                        "baseline_confirmation_accuracy": round(base_acc, 5),
                        "gain_vs_baseline": round(gain_base, 5),
                        "strongest_control_name": strongest_ctrl,
                        "strongest_control_accuracy": round(strongest_ctrl_acc, 5),
                        "excess_over_strong_control": round(excess_ctrl, 5),
                        "baseline_retention_accuracy": round(base_ret, 5),
                        "retention_mean_accuracy": round(mean_ret, 5),
                        "retention_delta": round(ret_delta, 5),
                        "ood_accuracy": round(sum(oods) / len(oods), 5),
                        "counterfactual_consistency": round(sum(cfs) / len(cfs), 5),
                        "wilson_ci_low": round(w_lo, 5),
                        "wilson_ci_high": round(w_hi, 5),
                        "bootstrap_delta_vs_baseline_ci": ci_base,
                        "bootstrap_delta_vs_strong_control_ci": ci_ctrl,
                        "mcnemar_p_vs_baseline": round(p_base, 6),
                        "holm_p_vs_baseline": round(p_base, 6),
                        "mcnemar_p_vs_strong_control": round(p_ctrl, 6),
                        "holm_p_vs_strong_control": round(p_ctrl, 6),
                        "preserves_retention_strict": ret_delta >= -policy.max_retention_drop,
                        "beats_strongest_control": excess_ctrl >= policy.min_excess_over_strong_control,
                        "qualified_under_immutable_policy": False,
                        "rejection_reasons": (),
                        "reproducibility_verified": r["repro_ok"],
                        "parent_immutable_verified": model_state_digest(parent_model) == parent_sha,
                        "wall_seconds": round(r["wall"], 5),
                        "peak_rss_bytes": r["rss"],
                    },
                }
            )

        adj_b = holm_bonferroni(raw_ps_base)
        adj_c = holm_bonferroni(raw_ps_ctrl)
        verdicts: List[TradingGeneralizationVerdict] = []
        for item, pb, pc in zip(prelim, adj_b, adj_c):
            kw = item["kw"]
            kw["holm_p_vs_baseline"] = round(float(pb), 6)
            kw["holm_p_vs_strong_control"] = round(float(pc), 6)
            reasons = list(item["reasons_pre_holm"])
            if pb > policy.max_holm_alpha:
                reasons.append(f"holm_p_exceeded:{pb:.4f}>{policy.max_holm_alpha:.4f}")
            kw["rejection_reasons"] = tuple(reasons)
            kw["qualified_under_immutable_policy"] = len(reasons) == 0
            verdicts.append(TradingGeneralizationVerdict(**kw))

        token_counts = {v.tokens_processed for v in verdicts}
        return {
            "policy_digest": policy.digest(),
            "antithetic_step0_verification": anti_verify,
            "exploratory_panel_digest": exploratory_panel.sealed_digest,
            "confirmation_panel_digest": confirmation_panel.sealed_digest,
            "retention_panel_digest": retention_panel.sealed_digest,
            "baseline_confirmation_accuracy": round(base_acc, 5),
            "baseline_per_domain_accuracy": base_per_dom,
            "baseline_retention_accuracy": round(base_ret, 5),
            "matched_steps_per_seed": steps,
            "matched_seeds": list(seeds),
            "matched_tokens_exact": len(token_counts) == 1,
            "strongest_control_name": strongest_ctrl,
            "strongest_control_accuracy": round(strongest_ctrl_acc, 5),
            "arms_preserving_retention_strict": [v.arm for v in verdicts if v.preserves_retention_strict],
            "arms_beating_strongest_control": [v.arm for v in verdicts if v.beats_strongest_control],
            "arms_qualified_under_immutable_policy": [v.arm for v in verdicts if v.qualified_under_immutable_policy],
            "verdicts": [v.to_dict() for v in verdicts],
        }
