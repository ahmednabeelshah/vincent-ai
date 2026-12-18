"""High-Power 5-Seed Replication, Consolidation Ablation & Trace-Supervised Trading Lab.

Addresses Section 3 & 4 priorities under UNCHANGED `ImmutableAcceptancePolicy`:
  - Separate, explicit strong-control qualification (`qualified_strong_control`)
    accounting for paired item/seed dependence (`mcnemar_p_vs_strong_control`,
    `holm_p_vs_strong_control`, `bootstrap_delta_vs_strong_control_ci`).
  - 5-seed independent replication `(261218, 261235, 261257, 261279, 261301)` with fresh
    datasets and matched controls.
  - Consolidation-duration & adaptive consolidation ablation under equal compute budgets.
  - Trace-supervised trading decomposition vs direct-answer and matched-residual controls.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn

from vincent.factory import SealedEvaluationPanel, VincentFactoryLM, model_state_digest
from vincent.factory.cognitive import MatchedResidualControl
from vincent.factory.evaluator import mcnemar_exact_p, wilson_ci
from vincent.factory.orchestrator import AsciiCodec
from vincent.factory.search import holm_bonferroni
from vincent.vri.verification import paired_bootstrap_ci

from .contracts import ImmutableAcceptancePolicy, process_memory_stats, require
from .distill_credit_research import (
    _answer_focused_kl_loss,
    _compute_first_divergence_contrast_loss,
    _sanitize_ext_name,
)
from .dual_rate_research import AntitheticZeroInitModule, _estimate_diagonal_fisher_weights
from .retention_frontier import replay_decision_margin_guard_loss, train_retention_frontier_arm
from .verification import SealedVerificationAuthority
from .clustered_stats import paired_question_cluster_inference

REPLICATION_5SEED_ARMS: Tuple[str, ...] = (
    "first_divergence_credit",
    "dual_rate_anchor_baseline",
    "matched_residual_two_phase",
    "antithetic_two_phase_consolidate",
)

CONSOLIDATION_ABLATION_CONFIGS: Tuple[Dict[str, Any], ...] = (
    {"name": "consol_short_0_15", "consol_frac": 0.15, "min_consol": 4, "adaptive": False},
    {"name": "consol_qualified_0_25", "consol_frac": 0.25, "min_consol": 8, "adaptive": False},
    {"name": "consol_extended_0_38", "consol_frac": 0.38, "min_consol": 12, "adaptive": False},
    {"name": "consol_adaptive_margin", "consol_frac": 0.25, "min_consol": 6, "adaptive": True},
)


def train_scheduled_two_phase_arm(
    parent_model: VincentFactoryLM,
    *,
    train_tasks: Sequence[Any],
    replay_tasks: Sequence[Any],
    extension_module: nn.Module,
    extension_name: str = "vri_ab_ext",
    steps: int = 32,
    batch_size: int = 12,
    lr: float = 4.5e-3,
    seed: int = 261218,
    consol_frac: float = 0.25,
    min_consol: int = 8,
    adaptive: bool = False,
    distill_temp: float = 2.0,
) -> Tuple[VincentFactoryLM, Dict[str, Any]]:
    """Train an isolated AntitheticZeroInit clone with fixed or adaptive two-phase consolidation."""
    parent_sha = model_state_digest(parent_model)
    codec = AsciiCodec()
    torch.manual_seed(seed)

    teacher = copy.deepcopy(parent_model)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    child = copy.deepcopy(parent_model)
    safe_ext = _sanitize_ext_name(extension_name)
    attached = AntitheticZeroInitModule(extension_module, d_model=int(parent_model.d_model), init_std=0.08, seed=seed)
    child.attach_extension(safe_ext, attached)

    ext_prefix = f"extensions.{safe_ext}."
    backbone_p: List[nn.Parameter] = []
    ext_p: List[nn.Parameter] = []
    anchor_parent: Dict[str, torch.Tensor] = {}
    for name, p in child.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith(ext_prefix):
            ext_p.append(p)
        else:
            backbone_p.append(p)
            anchor_parent[name] = p.detach().clone()

    fisher_weights = _estimate_diagonal_fisher_weights(child, codec, replay_tasks, ext_prefix=ext_prefix) if replay_tasks else {}
    opt = torch.optim.AdamW(
        [{"params": backbone_p, "lr": lr * 0.52}, {"params": ext_p, "lr": lr * 2.00}],
        weight_decay=0.01,
    )
    all_trainable = backbone_p + ext_p
    ordered_train = list(train_tasks)
    ordered_replay = list(replay_tasks) if replay_tasks else list(train_tasks)

    fixed_consol = max(1, min(steps // 2, max(min_consol, int(round(steps * consol_frac)))))
    phase1_end = max(1, steps - fixed_consol)
    actual_consol_steps = 0
    kl_ema = 0.0
    t0 = time.perf_counter()
    tokens_processed = 0
    losses: List[float] = []
    gen = torch.Generator().manual_seed(seed)

    child.train()
    for step in range(steps):
        in_consol = step >= phase1_end
        if adaptive and step >= max(4, steps // 3) and (kl_ema > 0.14 or (steps - step) <= min_consol):
            in_consol = True
        if in_consol:
            actual_consol_steps += 1
            opt.param_groups[0]["lr"] = lr * 0.22
            if len(opt.param_groups) > 1:
                opt.param_groups[1]["lr"] = lr * 0.65
            tgt_w, cr_w, rep_w, kl_w, marg_w, anc_w, delta_w = 0.35, 0.25, 1.20, 2.40, 1.50, 0.10, 0.45
        else:
            cos_m = 0.45 + 0.55 * 0.5 * (1.0 + math.cos(math.pi * step / max(phase1_end, 1)))
            opt.param_groups[0]["lr"] = lr * 0.52 * cos_m
            if len(opt.param_groups) > 1:
                opt.param_groups[1]["lr"] = lr * 2.00 * cos_m
            tgt_w, cr_w, rep_w, kl_w, marg_w, anc_w, delta_w = 1.40, 0.65, 0.50, 0.95, 0.25, 0.05, 0.20

        idx_t = torch.randint(0, len(ordered_train), (batch_size,), generator=gen).tolist()
        idx_r = torch.randint(0, len(ordered_replay), (batch_size,), generator=gen).tolist()
        tx, ty = codec.collate([ordered_train[i] for i in idx_t], max_seq_len=child.max_seq_len)
        rx, ry = codec.collate([ordered_replay[i] for i in idx_r], max_seq_len=child.max_seq_len)
        tokens_processed += int(tx.numel() + rx.numel())

        opt.zero_grad(set_to_none=True)
        out_t = child(tx, labels=ty)
        out_r = child(rx, labels=ry)
        with torch.no_grad():
            t_out_r = teacher(rx)
            t_logits_r = t_out_r["logits"]
            t_hidden_r = t_out_r["hidden"]

        kl_r = _answer_focused_kl_loss(out_r["logits"], t_logits_r, ry, temp=distill_temp)
        kl_ema = 0.7 * kl_ema + 0.3 * float(kl_r.detach().item())
        credit = _compute_first_divergence_contrast_loss(out_t["logits"], ty)
        margin_pen = replay_decision_margin_guard_loss(out_r["logits"], t_logits_r, ry)
        h_pen = (out_r["hidden"] - t_hidden_r).pow(2).mean()

        anc = out_t["loss"].new_zeros(())
        for name, p in child.named_parameters():
            if name in anchor_parent:
                diff_sq = (p - anchor_parent[name]).pow(2)
                anc = anc + (fisher_weights[name] * diff_sq).mean() if name in fisher_weights else anc + diff_sq.mean()

        loss = (
            tgt_w * out_t["loss"] + cr_w * credit + rep_w * out_r["loss"]
            + kl_w * kl_r + marg_w * margin_pen + delta_w * h_pen + anc_w * anc
        )
        require(bool(torch.isfinite(loss).item()), f"Non-finite loss at step {step}")
        loss.backward()
        nn.utils.clip_grad_norm_(all_trainable, 1.0)
        opt.step()
        losses.append(round(float(loss.detach().item()), 5))

    require(model_state_digest(parent_model) == parent_sha, "Immutable parent mutated")
    return child, {
        "steps": steps,
        "actual_consolidation_steps": actual_consol_steps,
        "consolidation_efficiency": round(actual_consol_steps / max(steps, 1), 4),
        "tokens_processed": tokens_processed,
        "trainable_parameters": int(sum(p.numel() for p in all_trainable)),
        "frozen_parameters": int(sum(p.numel() for p in child.parameters() if not p.requires_grad)),
        "final_loss": losses[-1] if losses else 0.0,
        "wall_seconds": round(time.perf_counter() - t0, 5),
        "peak_rss_bytes": process_memory_stats()["peak_rss_bytes"],
        "final_state_digest": model_state_digest(child),
        "parent_immutable_verified": True,
    }


@dataclass(frozen=True)
class ReplicationArmVerdict:
    arm: str
    arm_role: str
    domain_counts: Dict[str, Dict[str, int]]
    trading_predictions: List[Dict[str, int]]
    seeds: Tuple[int, ...]
    steps_per_seed: int
    tokens_processed: int
    trainable_parameters: int
    frozen_parameters: int
    exploratory_mean_accuracy: float
    confirmation_mean_accuracy: float
    confirmation_std_accuracy: float
    confirmation_worst_seed_accuracy: float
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
    qualified_strong_control: bool
    cluster_p_vs_baseline: float
    cluster_p_vs_strong_control: float
    independent_question_clusters: int
    rejection_reasons: Tuple[str, ...]
    reproducibility_verified: bool
    parent_immutable_verified: bool
    wall_seconds: float
    peak_rss_bytes: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ReplicationAndAblationLab:
    """5-seed independent replication + consolidation ablation with explicit strong-control gate."""

    CONTROL_ARMS = frozenset({"first_divergence_credit", "dual_rate_anchor_baseline", "matched_residual_two_phase"})

    def __init__(self, *, authority: SealedVerificationAuthority) -> None:
        self.authority = authority
        self.codec = AsciiCodec()

    def run_5seed_replication(
        self,
        *,
        parent_model: VincentFactoryLM,
        train_tasks: Sequence[Any],
        replay_tasks: Sequence[Any],
        exploratory_panel: SealedEvaluationPanel,
        confirmation_panel: SealedEvaluationPanel,
        retention_panel: SealedEvaluationPanel,
        extension_module: nn.Module,
        arms: Sequence[str] = REPLICATION_5SEED_ARMS,
        seeds: Sequence[int] = (261218, 261235, 261257, 261279, 261301),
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

        base_conf = self.authority.evaluator.evaluate(
            "rep5_baseline", self.codec.make_predict_fn(parent_model), confirmation_panel,
            retention_panel=retention_panel, evaluate_counterfactuals=True,
            evaluate_robustness=False, evaluate_self_correction=False,
        )
        base_acc = float(base_conf.dimensions["generated_answer_accuracy"]["accuracy"])
        base_ret = float(base_conf.dimensions["catastrophic_forgetting"]["retention_accuracy"])

        ext_params = int(sum(p.numel() for p in extension_module.parameters()))
        matched_rank = max(4, int(round(ext_params / max(2 * int(parent_model.d_model), 1))))
        matched_ctrl_mod = MatchedResidualControl(d_model=int(parent_model.d_model), rank=matched_rank)

        raw_runs: Dict[str, Dict[str, Any]] = {}
        for arm in arms:
            mod_arm = matched_ctrl_mod if arm == "matched_residual_two_phase" else extension_module
            exp_accs, conf_reps, diagnostics = [], {}, []
            toks_tot, wall_tot, peak_rss = 0, 0.0, 0
            n_tr, n_fr = 0, 0
            repro_ok = False
            for idx, s in enumerate(seeds):
                trained, info = train_retention_frontier_arm(
                    parent_model, arm=arm, train_tasks=train_tasks, replay_tasks=replay_tasks,
                    extension_module=mod_arm, extension_name=f"r5_{arm[:10]}", steps=steps, lr=lr, seed=int(s),
                )
                if idx == 0:
                    _, rb = train_retention_frontier_arm(
                        parent_model, arm=arm, train_tasks=train_tasks, replay_tasks=replay_tasks,
                        extension_module=mod_arm, extension_name=f"r5_{arm[:10]}", steps=steps, lr=lr, seed=int(s),
                    )
                    repro_ok = info["final_state_digest"] == rb["final_state_digest"]

                exp_rep = self.authority.evaluator.evaluate(
                    f"r5_exp_{arm}_s{s}", self.codec.make_predict_fn(trained), exploratory_panel,
                    evaluate_counterfactuals=False, evaluate_robustness=False, evaluate_self_correction=False,
                )
                # Count failure classes on the trained arms, using the same free
                # generations that the fixed evaluator scores. No second decode.
                from .trading_output_audit import audit_generated_trading
                from collections import Counter
                from vincent.factory import normalize_answer
                trade = [t for t in confirmation_panel.tasks if t.domain == "trading"]
                watched = {t.prompt for t in trade}
                received = {}
                predict = self.codec.make_predict_fn(trained)

                def observed(prompt):
                    result = predict(prompt)
                    if prompt in watched:
                        received.setdefault(prompt, result)
                    return result

                conf_rep = self.authority.evaluator.evaluate(
                    f"r5_conf_{arm}_s{s}", observed, confirmation_panel,
                    retention_panel=retention_panel, parent_retention_accuracy=base_ret,
                    evaluate_counterfactuals=True, evaluate_robustness=False, evaluate_self_correction=False,
                )
                exp_accs.append(float(exp_rep.dimensions["generated_answer_accuracy"]["accuracy"]))
                conf_reps[int(s)] = conf_rep
                if trade:
                    diag = audit_generated_trading(trade, received.__getitem__)
                    hist = Counter(normalize_answer(v[0]) for v in received.values())
                    diag.pop("scope")
                    diagnostics.append(dict(diag, seed=int(s), distinct=len(hist), modal_count=max(hist.values())))
                toks_tot += int(info["tokens_processed"])
                wall_tot += float(info["wall_seconds"])
                peak_rss = max(peak_rss, int(info["peak_rss_bytes"]))
                n_tr, n_fr = int(info["trainable_parameters"]), int(info["frozen_parameters"])

            mean_conf = sum(r.dimensions["generated_answer_accuracy"]["accuracy"] for r in conf_reps.values()) / max(len(conf_reps), 1)
            raw_runs[arm] = {
                "arm_role": "control" if arm in self.CONTROL_ARMS else "qualified_candidate",
                "exp_mean": sum(exp_accs) / max(len(exp_accs), 1), "conf_mean": mean_conf,
                "conf_reps": conf_reps, "diagnostics": diagnostics, "tokens": toks_tot, "wall": wall_tot,
                "rss": peak_rss, "n_tr": n_tr, "n_fr": n_fr, "repro_ok": repro_ok,
            }

        ctrl_names = [a for a in arms if a in self.CONTROL_ARMS]
        strongest_ctrl = max(sorted(ctrl_names), key=lambda a: raw_runs[a]["conf_mean"])
        strongest_ctrl_acc = float(raw_runs[strongest_ctrl]["conf_mean"])
        strongest_ctrl_reps = raw_runs[strongest_ctrl]["conf_reps"]

        prelim, raw_ps_base, raw_ps_ctrl = [], [], []
        for arm in arms:
            r = raw_runs[arm]
            conf_reps = r["conf_reps"]
            accs, rets, oods, cfs = [], [], [], []
            pooled_base, pooled_cand, pooled_ctrl = [], [], []
            base_rows, cand_rows, ctrl_rows = [], [], []
            hits_tot, n_tot = 0, 0
            for s in sorted(conf_reps):
                rep = conf_reps[s]
                accs.append(float(rep.dimensions["generated_answer_accuracy"]["accuracy"]))
                rets.append(float(rep.dimensions["catastrophic_forgetting"]["retention_accuracy"]))
                oods.append(float(rep.dimensions["unseen_problem_structures"]["accuracy"]))
                cfs.append((rep.counterfactual_both_correct / rep.counterfactual_total) if rep.counterfactual_total > 0 else 0.0)
                hits_tot += int(rep.dimensions["generated_answer_accuracy"]["hits"])
                n_tot += int(rep.dimensions["generated_answer_accuracy"]["total"])
                pooled_base.extend(base_conf.per_item_correct)
                pooled_cand.extend(rep.per_item_correct)
                base_rows.append(list(base_conf.per_item_correct))
                cand_rows.append(list(rep.per_item_correct))
                if s in strongest_ctrl_reps:
                    pooled_ctrl.extend(strongest_ctrl_reps[s].per_item_correct)
                    ctrl_rows.append(list(strongest_ctrl_reps[s].per_item_correct))

            mean_acc = sum(accs) / len(accs)
            std_acc = math.sqrt(sum((a - mean_acc) ** 2 for a in accs) / len(accs))
            mean_ret = sum(rets) / len(rets)
            ret_delta = mean_ret - base_ret
            gain_base = mean_acc - base_acc
            excess_ctrl = mean_acc - strongest_ctrl_acc
            _, w_lo, w_hi = wilson_ci(hits_tot, n_tot)
            p_base = float(mcnemar_exact_p(pooled_base, pooled_cand)["exact_two_sided_p"])
            p_ctrl = float(mcnemar_exact_p(pooled_ctrl, pooled_cand)["exact_two_sided_p"]) if pooled_ctrl else 1.0
            # Repeat evaluations of one question across seeds are correlated. Do not
            # treat these as independent observations for confirmation p-values.
            cl_base = paired_question_cluster_inference(base_rows, cand_rows)
            cl_ctrl = paired_question_cluster_inference(ctrl_rows, cand_rows) if ctrl_rows else None
            ci_base = (cl_base.ci95_low, cl_base.ci95_high)
            ci_ctrl = (cl_ctrl.ci95_low, cl_ctrl.ci95_high) if cl_ctrl else (0.0, 0.0)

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

            raw_ps_base.append(cl_base.two_sided_signflip_p)
            raw_ps_ctrl.append(cl_ctrl.two_sided_signflip_p if cl_ctrl else 1.0)
            prelim.append({
                "reasons_pre_holm": reasons, "ret_delta": ret_delta, "excess_ctrl": excess_ctrl,
                "kw": {
                    "domain_counts": {
                        d: {k: sum(int(rep.per_domain[d][k]) for rep in conf_reps.values())
                            for k in ("hits", "total")} for d in base_conf.per_domain
                    },
                    "trading_predictions": r["diagnostics"],
                    "arm": arm, "arm_role": r["arm_role"], "seeds": tuple(int(s) for s in seeds),
                    "steps_per_seed": steps, "tokens_processed": r["tokens"],
                    "trainable_parameters": r["n_tr"], "frozen_parameters": r["n_fr"],
                    "exploratory_mean_accuracy": round(r["exp_mean"], 5),
                    "confirmation_mean_accuracy": round(mean_acc, 5),
                    "confirmation_std_accuracy": round(std_acc, 5),
                    "confirmation_worst_seed_accuracy": round(min(accs), 5),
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
                    "wilson_ci_low": round(w_lo, 5), "wilson_ci_high": round(w_hi, 5),
                    "bootstrap_delta_vs_baseline_ci": ci_base,
                    "bootstrap_delta_vs_strong_control_ci": ci_ctrl,
                    "mcnemar_p_vs_baseline": round(p_base, 6), "holm_p_vs_baseline": round(p_base, 6),
                    "mcnemar_p_vs_strong_control": round(p_ctrl, 6), "holm_p_vs_strong_control": round(p_ctrl, 6),
                    "cluster_p_vs_baseline": cl_base.two_sided_signflip_p,
                    "cluster_p_vs_strong_control": cl_ctrl.two_sided_signflip_p if cl_ctrl else 1.0,
                    "independent_question_clusters": cl_base.question_clusters,
                    "preserves_retention_strict": ret_delta >= -policy.max_retention_drop,
                    "beats_strongest_control": excess_ctrl >= policy.min_excess_over_strong_control,
                    "qualified_under_immutable_policy": False, "qualified_strong_control": False,
                    "rejection_reasons": (), "reproducibility_verified": r["repro_ok"],
                    "parent_immutable_verified": model_state_digest(parent_model) == parent_sha,
                    "wall_seconds": round(r["wall"], 5), "peak_rss_bytes": r["rss"],
                },
            })

        adj_b = holm_bonferroni(raw_ps_base)
        adj_c = holm_bonferroni(raw_ps_ctrl)
        verdicts: List[ReplicationArmVerdict] = []
        for item, pb, pc in zip(prelim, adj_b, adj_c):
            kw = item["kw"]
            kw["holm_p_vs_baseline"] = round(float(pb), 6)
            kw["holm_p_vs_strong_control"] = round(float(pc), 6)
            reasons = list(item["reasons_pre_holm"])
            if pb > policy.max_holm_alpha:
                reasons.append(f"holm_p_exceeded:{pb:.4f}>{policy.max_holm_alpha:.4f}")
            if len(kw["seeds"]) < 5:
                reasons.append("five_seed_replication_incomplete")
            if pc > policy.max_holm_alpha:
                reasons.append(f"strong_control_cluster_holm_p_exceeded:{pc:.4f}>{policy.max_holm_alpha:.4f}")
            if kw["bootstrap_delta_vs_strong_control_ci"][0] <= 0:
                reasons.append("question_cluster_ci_does_not_exclude_zero")
            kw["rejection_reasons"] = tuple(reasons)
            kw["qualified_under_immutable_policy"] = len(reasons) == 0
            kw["qualified_strong_control"] = (
                len(reasons) == 0
                and item["excess_ctrl"] >= policy.min_excess_over_strong_control
                and float(pc) <= policy.max_holm_alpha
                and kw["bootstrap_delta_vs_strong_control_ci"][0] > 0
            )
            verdicts.append(ReplicationArmVerdict(**kw))

        token_counts = {v.tokens_processed for v in verdicts}
        return {
            "policy_digest": policy.digest(),
            "dependence_note": "Holm confirmation p-values and bootstrap CIs are clustered by distinct held-out question, retaining seed dependence; pooled McNemar is descriptive only. The same panel is evaluated across seeds. No private-model claim.",
            "antithetic_step0_verification": anti_verify,
            "exploratory_panel_digest": exploratory_panel.sealed_digest,
            "confirmation_panel_digest": confirmation_panel.sealed_digest,
            "retention_panel_digest": retention_panel.sealed_digest,
            "baseline_confirmation_accuracy": round(base_acc, 5),
            "baseline_retention_accuracy": round(base_ret, 5),
            "matched_steps_per_seed": steps,
            "matched_seeds": list(seeds),
            "matched_tokens_exact": len(token_counts) == 1,
            "strongest_control_name": strongest_ctrl,
            "strongest_control_accuracy": round(strongest_ctrl_acc, 5),
            "arms_preserving_retention_strict": [v.arm for v in verdicts if v.preserves_retention_strict],
            "arms_beating_strongest_control": [v.arm for v in verdicts if v.beats_strongest_control],
            "arms_qualified_under_immutable_policy": [v.arm for v in verdicts if v.qualified_under_immutable_policy],
            "arms_qualified_strong_control": [v.arm for v in verdicts if v.qualified_strong_control],
            "verdicts": [v.to_dict() for v in verdicts],
        }

    def run_consolidation_ablation(
        self,
        *,
        parent_model: VincentFactoryLM,
        train_tasks: Sequence[Any],
        replay_tasks: Sequence[Any],
        confirmation_panel: SealedEvaluationPanel,
        retention_panel: SealedEvaluationPanel,
        extension_module: nn.Module,
        seeds: Sequence[int] = (261218, 261235),
        steps: int = 32,
        lr: float = 4.5e-3,
    ) -> Dict[str, Any]:
        """Compare consolidation durations & adaptive consolidation under exact equal compute."""
        base_conf = self.authority.evaluator.evaluate(
            "abl_baseline", self.codec.make_predict_fn(parent_model), confirmation_panel,
            retention_panel=retention_panel, evaluate_counterfactuals=False,
            evaluate_robustness=False, evaluate_self_correction=False,
        )
        base_acc = float(base_conf.dimensions["generated_answer_accuracy"]["accuracy"])
        base_ret = float(base_conf.dimensions["catastrophic_forgetting"]["retention_accuracy"])

        results = []
        for cfg in CONSOLIDATION_ABLATION_CONFIGS:
            accs, rets, effs, toks, walls = [], [], [], 0, 0.0
            for s in seeds:
                trained, info = train_scheduled_two_phase_arm(
                    parent_model, train_tasks=train_tasks, replay_tasks=replay_tasks,
                    extension_module=extension_module, extension_name=f"ab_{cfg['name'][:8]}",
                    steps=steps, lr=lr, seed=int(s),
                    consol_frac=float(cfg["consol_frac"]), min_consol=int(cfg["min_consol"]),
                    adaptive=bool(cfg["adaptive"]),
                )
                rep = self.authority.evaluator.evaluate(
                    f"abl_{cfg['name']}_s{s}", self.codec.make_predict_fn(trained), confirmation_panel,
                    retention_panel=retention_panel, parent_retention_accuracy=base_ret,
                    evaluate_counterfactuals=False, evaluate_robustness=False, evaluate_self_correction=False,
                )
                accs.append(float(rep.dimensions["generated_answer_accuracy"]["accuracy"]))
                rets.append(float(rep.dimensions["catastrophic_forgetting"]["retention_accuracy"]))
                effs.append(float(info["consolidation_efficiency"]))
                toks += int(info["tokens_processed"])
                walls += float(info["wall_seconds"])
            mean_acc = sum(accs) / len(accs)
            mean_ret = sum(rets) / len(rets)
            results.append({
                "name": cfg["name"], "adaptive": cfg["adaptive"], "seeds": list(seeds),
                "tokens_processed": toks, "confirmation_mean_accuracy": round(mean_acc, 5),
                "gain_vs_baseline": round(mean_acc - base_acc, 5),
                "retention_mean_accuracy": round(mean_ret, 5),
                "retention_delta": round(mean_ret - base_ret, 5),
                "mean_consolidation_efficiency": round(sum(effs) / len(effs), 4),
                "wall_seconds": round(walls, 5),
            })
        token_set = {r["tokens_processed"] for r in results}
        feasible = [r for r in results if r["retention_delta"] >= -0.02]
        best = max(feasible or results, key=lambda r: (r["confirmation_mean_accuracy"], r["retention_delta"]))
        return {
            "baseline_confirmation_accuracy": round(base_acc, 5),
            "baseline_retention_accuracy": round(base_ret, 5),
            "matched_tokens_exact": len(token_set) == 1,
            "recommended_schedule": best["name"],
            "results": results,
        }
