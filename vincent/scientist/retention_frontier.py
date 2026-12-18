"""Retention-Plasticity Frontier Research Laboratory (`RetentionFrontierLab`).

Follows directly from archived Run 50244771731 (`docs/autonomous_scientist/receipts/50244771731.json`),
where `AntitheticZeroInitModule` + dual-rate anchor achieved a breakthrough `+6.25%` excess
over the strongest control (`0.43750` vs `first_divergence_credit` `0.37500` and `+8.33%` vs
parameter-matched antithetic residual `0.35417`, `Holm p = 0.00684`), failing ONLY the strict
retention gate by 1 of 8 items (`0.750 -> 0.625`, `delta = -0.125`), while `dual_rate_anchor_baseline`
preserved `0.750` (`delta = 0.0`).

Directly tests 4 zero-forgetting + AntitheticZeroInit mechanisms against 3 matched controls
under IDENTICAL steps, tokens, seeds, zero-leakage calibration-retention-gated exploratory
selection, fresh one-time confirmation panel, and UNCHANGED `ImmutableAcceptancePolicy`:

Controls (matched budget):
  1. `first_divergence_credit`            — Strongest accuracy control from Runs 50242479167 & 50244771731
  2. `dual_rate_anchor_baseline`          — Verified 0.750 retention baseline (`delta = 0.0`)
  3. `matched_residual_two_phase`         — Parameter-matched `MatchedResidualControl` + `AntitheticZeroInitModule`
                                            + identical Two-Phase Plasticity->Consolidation recipe

New Zero-Forgetting Frontier Candidates (all with `AntitheticZeroInitModule`):
  4. `antithetic_guarded_dual_rate`       — Conservative zero-forgetting backbone (`bb=0.32`, Fisher anchor `0.10`,
                                            `kl_w=1.65`, `cos_floor=0.25`) + agile antithetic extension (`ext=2.2`)
  5. `antithetic_two_phase_consolidate`   — Two-phase plasticity (first 75% steps: `bb=0.52, ext=2.0`) followed by
                                            retention consolidation (final 25% steps: `bb=0.22, ext=0.65, kl=2.4, margin=1.5`)
  6. `antithetic_margin_guard_credit`     — Replay decision-margin hinge guard (`relu(m_teacher - m_student)`) on
                                            supervised replay answer tokens + Fisher dual-rate anchor (`bb=0.40, ext=2.1`)
  7. `antithetic_calibrated_lagrange`     — Live adaptive KL Lagrange multiplier ramping up when replay KL > 0.08
                                            + replay margin guard + Fisher dual-rate anchor (`bb=0.42, ext=2.1`)
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn
from torch.nn import functional as F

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
    train_combined_distill_credit,
)
from .dual_rate_research import AntitheticZeroInitModule, _estimate_diagonal_fisher_weights
from .verification import SealedVerificationAuthority

RETENTION_FRONTIER_ARMS: Tuple[str, ...] = (
    "first_divergence_credit",
    "dual_rate_anchor_baseline",
    "matched_residual_two_phase",
    "antithetic_guarded_dual_rate",
    "antithetic_two_phase_consolidate",
    "antithetic_margin_guard_credit",
    "antithetic_calibrated_lagrange",
)


def replay_decision_margin_guard_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    """Zero-at-init hinge penalty activated ONLY when student top-1 replay answer margin drops below teacher."""
    ans_mask = labels[:, 1:].ne(-100)
    if not bool(ans_mask.any().item()):
        return student_logits.new_zeros(())
    s_ans = student_logits[:, :-1, :][ans_mask]
    t_ans = teacher_logits[:, :-1, :][ans_mask]
    top1_idx = t_ans.argmax(dim=-1)
    top1_mask = F.one_hot(top1_idx, num_classes=t_ans.shape[-1]).bool()

    t_top1 = t_ans.gather(-1, top1_idx.unsqueeze(-1)).squeeze(-1)
    t_runner = t_ans.masked_fill(top1_mask, -1e9).amax(dim=-1)
    t_margin = (t_top1 - t_runner).detach()

    s_top1 = s_ans.gather(-1, top1_idx.unsqueeze(-1)).squeeze(-1)
    s_runner = s_ans.masked_fill(top1_mask, -1e9).amax(dim=-1)
    s_margin = s_top1 - s_runner

    deficit = F.relu(t_margin - s_margin)
    return deficit.mean() + 0.5 * deficit.pow(2).mean()


def train_retention_frontier_arm(
    parent_model: VincentFactoryLM,
    *,
    arm: str,
    train_tasks: Sequence[Any],
    replay_tasks: Sequence[Any],
    extension_module: Optional[nn.Module] = None,
    extension_name: str = "vri_rf_ext",
    steps: int = 32,
    batch_size: int = 12,
    lr: float = 4.5e-3,
    seed: int = 261218,
    distill_temp: float = 2.0,
) -> Tuple[VincentFactoryLM, Dict[str, Any]]:
    """Train an isolated clone with one of the 7 Retention-Plasticity Frontier arms."""
    require(arm in RETENTION_FRONTIER_ARMS, f"Unknown retention frontier arm: {arm}")
    if arm == "first_divergence_credit":
        return train_combined_distill_credit(
            parent_model,
            mechanism="first_divergence_credit",
            train_tasks=train_tasks,
            replay_tasks=replay_tasks,
            extension_module=extension_module,
            extension_name=extension_name,
            steps=steps,
            batch_size=batch_size,
            lr=lr,
            seed=seed,
            distill_temp=distill_temp,
        )
    if arm == "dual_rate_anchor_baseline":
        return train_combined_distill_credit(
            parent_model,
            mechanism="dual_rate_anchor_distill_credit",
            train_tasks=train_tasks,
            replay_tasks=replay_tasks,
            extension_module=extension_module,
            extension_name=extension_name,
            steps=steps,
            batch_size=batch_size,
            lr=lr,
            seed=seed,
            distill_temp=distill_temp,
        )

    parent_sha = model_state_digest(parent_model)
    codec = AsciiCodec()
    torch.manual_seed(seed)

    teacher = copy.deepcopy(parent_model)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    child = copy.deepcopy(parent_model)
    safe_ext = _sanitize_ext_name(extension_name)
    if extension_module is not None:
        attached = AntitheticZeroInitModule(
            extension_module, d_model=int(parent_model.d_model), init_std=0.08, seed=seed
        )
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

    fisher_weights = (
        _estimate_diagonal_fisher_weights(child, codec, replay_tasks, ext_prefix=ext_prefix)
        if replay_tasks
        else {}
    )

    if arm == "antithetic_guarded_dual_rate":
        bb_mult, ext_mult, cos_floor = 0.32, 2.20, 0.25
    elif arm in ("antithetic_two_phase_consolidate", "matched_residual_two_phase"):
        bb_mult, ext_mult, cos_floor = 0.52, 2.00, 0.45
    elif arm == "antithetic_margin_guard_credit":
        bb_mult, ext_mult, cos_floor = 0.40, 2.10, 0.30
    else:  # antithetic_calibrated_lagrange
        bb_mult, ext_mult, cos_floor = 0.42, 2.10, 0.30

    param_groups = [{"params": backbone_p, "lr": lr * bb_mult}]
    if ext_p:
        param_groups.append({"params": ext_p, "lr": lr * ext_mult})
    opt = torch.optim.AdamW(param_groups, weight_decay=0.01)
    all_trainable = backbone_p + ext_p
    base_lrs = [float(g["lr"]) for g in opt.param_groups]

    n_trainable = int(sum(p.numel() for p in all_trainable))
    n_frozen = int(sum(p.numel() for p in child.parameters() if not p.requires_grad))

    ordered_train = list(train_tasks)
    ordered_replay = list(replay_tasks) if replay_tasks else list(train_tasks)

    t0 = time.perf_counter()
    tokens_processed = 0
    losses: List[float] = []
    lagrange_kl = 1.20
    phase1_end = max(1, int(round(steps * 0.75)))
    gen = torch.Generator().manual_seed(seed)

    child.train()
    for step in range(steps):
        if arm in ("antithetic_two_phase_consolidate", "matched_residual_two_phase"):
            if step < phase1_end:
                cos_m = cos_floor + (1.0 - cos_floor) * 0.5 * (1.0 + math.cos(math.pi * step / max(phase1_end, 1)))
                opt.param_groups[0]["lr"] = base_lrs[0] * cos_m
                if len(opt.param_groups) > 1:
                    opt.param_groups[1]["lr"] = base_lrs[1] * cos_m
                tgt_w, cr_w, rep_w, kl_w, marg_w, anc_w, delta_w = 1.40, 0.65, 0.50, 0.95, 0.25, 0.05, 0.20
            else:
                # Phase 2: Retention consolidation — low LR, strong replay KL + margin repair
                opt.param_groups[0]["lr"] = lr * 0.22
                if len(opt.param_groups) > 1:
                    opt.param_groups[1]["lr"] = lr * 0.65
                tgt_w, cr_w, rep_w, kl_w, marg_w, anc_w, delta_w = 0.35, 0.25, 1.20, 2.40, 1.50, 0.10, 0.45
        else:
            cos_m = cos_floor + (1.0 - cos_floor) * 0.5 * (1.0 + math.cos(math.pi * step / max(steps, 1)))
            for grp, blr in zip(opt.param_groups, base_lrs):
                grp["lr"] = blr * cos_m
            if arm == "antithetic_guarded_dual_rate":
                tgt_w, cr_w, rep_w, kl_w, marg_w, anc_w, delta_w = 1.40, 0.70, 0.65, 1.65, 0.50, 0.10, 0.30
            elif arm == "antithetic_margin_guard_credit":
                tgt_w, cr_w, rep_w, kl_w, marg_w, anc_w, delta_w = 1.40, 0.70, 0.60, 1.35, 2.00, 0.07, 0.25
            else:  # antithetic_calibrated_lagrange
                tgt_w, cr_w, rep_w, kl_w, marg_w, anc_w, delta_w = 1.40, 0.70, 0.60, lagrange_kl, 1.00, 0.07, 0.25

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
        credit = _compute_first_divergence_contrast_loss(out_t["logits"], ty)
        margin_pen = replay_decision_margin_guard_loss(out_r["logits"], t_logits_r, ry) if marg_w > 0.0 else out_t["loss"].new_zeros(())
        h_pen = (out_r["hidden"] - t_hidden_r).pow(2).mean() if delta_w > 0.0 else out_t["loss"].new_zeros(())

        anc = out_t["loss"].new_zeros(())
        if anc_w > 0.0 and anchor_parent:
            for name, p in child.named_parameters():
                if name in anchor_parent:
                    diff_sq = (p - anchor_parent[name]).pow(2)
                    if name in fisher_weights:
                        anc = anc + (fisher_weights[name] * diff_sq).mean()
                    else:
                        anc = anc + diff_sq.mean()

        loss = (
            tgt_w * out_t["loss"]
            + cr_w * credit
            + rep_w * out_r["loss"]
            + kl_w * kl_r
            + marg_w * margin_pen
            + delta_w * h_pen
            + anc_w * anc
        )
        require(bool(torch.isfinite(loss).item()), f"Non-finite loss in {arm} step {step}")
        loss.backward()
        nn.utils.clip_grad_norm_(all_trainable, 1.0)
        opt.step()

        if arm == "antithetic_calibrated_lagrange":
            kl_val = float(kl_r.detach().item())
            lagrange_kl = max(0.60, min(4.50, lagrange_kl + 0.35 * (kl_val - 0.08)))

        losses.append(round(float(loss.detach().item()), 5))

    require(model_state_digest(parent_model) == parent_sha, "Immutable parent mutated")
    return child, {
        "arm": arm,
        "steps": steps,
        "tokens_processed": tokens_processed,
        "trainable_parameters": n_trainable,
        "frozen_parameters": n_frozen,
        "loss_history": losses,
        "final_loss": losses[-1] if losses else 0.0,
        "final_lagrange_kl": round(lagrange_kl, 4) if arm == "antithetic_calibrated_lagrange" else None,
        "wall_seconds": round(time.perf_counter() - t0, 5),
        "peak_rss_bytes": process_memory_stats()["peak_rss_bytes"],
        "final_state_digest": model_state_digest(child),
        "parent_immutable_verified": True,
    }


@dataclass(frozen=True)
class FrontierArmVerdict:
    arm: str
    arm_role: str
    uses_antithetic_zero_init: bool
    seeds: Tuple[int, ...]
    steps_per_seed: int
    tokens_processed: int
    trainable_parameters: int
    frozen_parameters: int
    exploratory_mean_accuracy: float
    calibration_retention_accuracy: float
    calibration_retention_delta: float
    confirmation_mean_accuracy: float
    confirmation_std_accuracy: float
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


class RetentionFrontierLab:
    """Tests zero-forgetting + AntitheticZeroInit frontier arms under strict unchanged acceptance gates."""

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
        calibration_retention_panel: SealedEvaluationPanel,
        confirmation_panel: SealedEvaluationPanel,
        retention_panel: SealedEvaluationPanel,
        extension_module: nn.Module,
        arms: Sequence[str] = RETENTION_FRONTIER_ARMS,
        seeds: Sequence[int] = (261218, 261235),
        steps: int = 32,
        lr: float = 4.5e-3,
    ) -> Dict[str, Any]:
        policy: ImmutableAcceptancePolicy = self.authority.policy
        parent_sha = model_state_digest(parent_model)
        self.authority.assert_train_tasks_uncontaminated(list(train_tasks) + list(replay_tasks))
        require(confirmation_panel.sealed_digest != exploratory_panel.sealed_digest, "Confirmation must differ from exploratory")
        require(
            calibration_retention_panel.sealed_digest != retention_panel.sealed_digest,
            "Calibration retention panel must be strictly disjoint from sealed retention panel",
        )

        anti_probe = AntitheticZeroInitModule(extension_module, d_model=int(parent_model.d_model), seed=seeds[0])
        anti_verify = anti_probe.verify_step0_and_grad_flow()
        require(anti_verify["exact_step0_preserved"], "AntitheticZeroInitModule violated step-0 preservation")
        require(anti_verify["inner_grad_flow_active_at_step0"], "AntitheticZeroInitModule lacked step-0 inner gradients")

        base_cal_ret_rep = self.authority.evaluator.evaluate(
            "frontier_base_cal_ret",
            self.codec.make_predict_fn(parent_model),
            calibration_retention_panel,
            evaluate_counterfactuals=False,
            evaluate_robustness=False,
            evaluate_self_correction=False,
        )
        base_cal_ret = float(base_cal_ret_rep.dimensions["generated_answer_accuracy"]["accuracy"])

        base_conf = self.authority.evaluator.evaluate(
            "frontier_study_baseline",
            self.codec.make_predict_fn(parent_model),
            confirmation_panel,
            retention_panel=retention_panel,
            evaluate_counterfactuals=True,
            evaluate_robustness=False,
            evaluate_self_correction=False,
        )
        base_acc = float(base_conf.dimensions["generated_answer_accuracy"]["accuracy"])
        base_ret = float(base_conf.dimensions["catastrophic_forgetting"]["retention_accuracy"])

        ext_params = int(sum(p.numel() for p in extension_module.parameters()))
        matched_rank = max(4, int(round(ext_params / max(2 * int(parent_model.d_model), 1))))
        matched_ctrl_mod = MatchedResidualControl(d_model=int(parent_model.d_model), rank=matched_rank)

        raw_runs: Dict[str, Dict[str, Any]] = {}
        for arm in arms:
            mod_arm = matched_ctrl_mod if arm == "matched_residual_two_phase" else extension_module
            exp_accs, cal_rets, conf_reps = [], [], {}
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
                    extension_name=f"rf_{arm[:10]}",
                    steps=steps,
                    lr=lr,
                    seed=int(s),
                )
                if idx == 0:
                    _, ra = train_retention_frontier_arm(
                        parent_model, arm=arm, train_tasks=train_tasks, replay_tasks=replay_tasks,
                        extension_module=mod_arm, extension_name=f"rf_{arm[:10]}", steps=min(2, steps), lr=lr, seed=int(s),
                    )
                    _, rb = train_retention_frontier_arm(
                        parent_model, arm=arm, train_tasks=train_tasks, replay_tasks=replay_tasks,
                        extension_module=mod_arm, extension_name=f"rf_{arm[:10]}", steps=min(2, steps), lr=lr, seed=int(s),
                    )
                    repro_ok = ra["final_state_digest"] == rb["final_state_digest"]

                exp_rep = self.authority.evaluator.evaluate(
                    f"rf_exp_{arm}_s{s}",
                    self.codec.make_predict_fn(trained),
                    exploratory_panel,
                    evaluate_counterfactuals=False,
                    evaluate_robustness=False,
                    evaluate_self_correction=False,
                )
                cal_ret_rep = self.authority.evaluator.evaluate(
                    f"rf_calret_{arm}_s{s}",
                    self.codec.make_predict_fn(trained),
                    calibration_retention_panel,
                    evaluate_counterfactuals=False,
                    evaluate_robustness=False,
                    evaluate_self_correction=False,
                )
                conf_rep = self.authority.evaluator.evaluate(
                    f"rf_conf_{arm}_s{s}",
                    self.codec.make_predict_fn(trained),
                    confirmation_panel,
                    retention_panel=retention_panel,
                    parent_retention_accuracy=base_ret,
                    evaluate_counterfactuals=True,
                    evaluate_robustness=False,
                    evaluate_self_correction=False,
                )
                exp_accs.append(float(exp_rep.dimensions["generated_answer_accuracy"]["accuracy"]))
                cal_rets.append(float(cal_ret_rep.dimensions["generated_answer_accuracy"]["accuracy"]))
                conf_reps[int(s)] = conf_rep
                toks_tot += int(info["tokens_processed"])
                wall_tot += float(info["wall_seconds"])
                peak_rss = max(peak_rss, int(info["peak_rss_bytes"]))
                n_tr, n_fr = int(info["trainable_parameters"]), int(info["frozen_parameters"])

            mean_conf = sum(r.dimensions["generated_answer_accuracy"]["accuracy"] for r in conf_reps.values()) / max(len(conf_reps), 1)
            raw_runs[arm] = {
                "arm_role": "control" if arm in self.CONTROL_ARMS else "frontier_candidate",
                "uses_antithetic": arm not in ("first_divergence_credit", "dual_rate_anchor_baseline"),
                "exp_mean": sum(exp_accs) / max(len(exp_accs), 1),
                "cal_ret_mean": sum(cal_rets) / max(len(cal_rets), 1),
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
            pooled_base, pooled_cand, pooled_ctrl = [], [], []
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
                if s in strongest_ctrl_reps:
                    pooled_ctrl.extend(strongest_ctrl_reps[s].per_item_correct)

            mean_acc = sum(accs) / len(accs)
            std_acc = math.sqrt(sum((a - mean_acc) ** 2 for a in accs) / len(accs))
            mean_ret = sum(rets) / len(rets)
            ret_delta = mean_ret - base_ret
            gain_base = mean_acc - base_acc
            excess_ctrl = mean_acc - strongest_ctrl_acc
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
                        "uses_antithetic_zero_init": r["uses_antithetic"],
                        "seeds": tuple(int(s) for s in seeds),
                        "steps_per_seed": steps,
                        "tokens_processed": r["tokens"],
                        "trainable_parameters": r["n_tr"],
                        "frozen_parameters": r["n_fr"],
                        "exploratory_mean_accuracy": round(r["exp_mean"], 5),
                        "calibration_retention_accuracy": round(r["cal_ret_mean"], 5),
                        "calibration_retention_delta": round(r["cal_ret_mean"] - base_cal_ret, 5),
                        "confirmation_mean_accuracy": round(mean_acc, 5),
                        "confirmation_std_accuracy": round(std_acc, 5),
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
        verdicts: List[FrontierArmVerdict] = []
        for item, pb, pc in zip(prelim, adj_b, adj_c):
            kw = item["kw"]
            kw["holm_p_vs_baseline"] = round(float(pb), 6)
            kw["holm_p_vs_strong_control"] = round(float(pc), 6)
            reasons = list(item["reasons_pre_holm"])
            if pb > policy.max_holm_alpha:
                reasons.append(f"holm_p_exceeded:{pb:.4f}>{policy.max_holm_alpha:.4f}")
            kw["rejection_reasons"] = tuple(reasons)
            kw["qualified_under_immutable_policy"] = len(reasons) == 0
            verdicts.append(FrontierArmVerdict(**kw))

        # Zero-leakage selection using ONLY exploratory accuracy + calibration-split retention!
        cal_ret_safe = [v for v in verdicts if v.calibration_retention_delta >= -0.02]
        pool = cal_ret_safe if cal_ret_safe else verdicts
        exp_selected = max(pool, key=lambda v: (v.exploratory_mean_accuracy, v.calibration_retention_delta, v.arm))

        token_counts = {v.tokens_processed for v in verdicts}
        return {
            "policy_digest": policy.digest(),
            "antithetic_step0_verification": anti_verify,
            "exploratory_panel_digest": exploratory_panel.sealed_digest,
            "calibration_retention_panel_digest": calibration_retention_panel.sealed_digest,
            "confirmation_panel_digest": confirmation_panel.sealed_digest,
            "retention_panel_digest": retention_panel.sealed_digest,
            "baseline_calibration_retention_accuracy": round(base_cal_ret, 5),
            "baseline_confirmation_accuracy": round(base_acc, 5),
            "baseline_retention_accuracy": round(base_ret, 5),
            "matched_steps_per_seed": steps,
            "matched_seeds": list(seeds),
            "matched_tokens_exact": len(token_counts) == 1,
            "strongest_control_name": strongest_ctrl,
            "strongest_control_accuracy": round(strongest_ctrl_acc, 5),
            "selection_basis": "exploratory_accuracy_and_calibration_retention_only",
            "exploratory_selected_arm": exp_selected.arm,
            "arms_preserving_retention_strict": [v.arm for v in verdicts if v.preserves_retention_strict],
            "arms_beating_strongest_control": [v.arm for v in verdicts if v.beats_strongest_control],
            "arms_qualified_under_immutable_policy": [v.arm for v in verdicts if v.qualified_under_immutable_policy],
            "verdicts": [v.to_dict() for v in verdicts],
        }
