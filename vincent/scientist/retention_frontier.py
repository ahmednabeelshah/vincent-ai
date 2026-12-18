"""Phase 3 Round 3: Retention-Plasticity Frontier Laboratory (`RetentionFrontierLab`).

Follows verified negative/partial receipts `50239783251` and `50242479167` without
repeating completed 8-arm or 6-arm sweeps.

Scientific Question (from `50242479167`):
  `dual_rate_anchor_distill_credit` achieved ZERO retention loss (0.75 -> 0.75, delta=0.0)
  with statistically significant acquisition (+0.1667, Holm p=0.0156), while unconstrained
  `first_divergence_credit` reached 0.39583 by sacrificing retention (-0.0625 to -0.125).
  Can selective retention-protection mechanisms close or surpass that plasticity gap
  WITHOUT violating `ImmutableAcceptancePolicy` (`retention_delta >= -0.02`)?

5-Arm Strictly Matched Frontier Study (identical steps, tokens, seeds, and fresh panels):
  Controls (2):
    1. `first_divergence_credit`            — Unconstrained strong control (known retention drop)
    2. `dual_rate_anchor_distill_credit`    — Retention-safe control from 50242479167 (0.0 ret drop)
  New Mechanisms (3 — never previously tested):
    3. `fisher_selective_dual_rate_credit`  — Diagonal Fisher mask protects top-40% replay-critical
                                              parent weights (0.20x grad + anchor) while freeing
                                              low-Fisher parent weights (0.85x) + extension (1.8x)
    4. `adaptive_kl_lagrange_credit`        — Primal-dual Lagrange multiplier dynamically adjusts
                                              replay-KL force around target trust region (0.035)
    5. `two_phase_plasticity_consolidation` — Matched total steps: 65% target+credit plasticity
                                              followed by 35% low-LR teacher-KL consolidation

Zero-leakage mechanism selection uses ONLY `exploratory_panel` + a separate non-sealed
`calibration_retention_panel` (`split="calibration"`), never peeking at fresh confirmation
or sealed retention panels.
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
from vincent.factory.evaluator import mcnemar_exact_p
from vincent.factory.orchestrator import AsciiCodec
from vincent.factory.search import holm_bonferroni
from vincent.vri.verification import paired_bootstrap_ci

from .contracts import ImmutableAcceptancePolicy, process_memory_stats, require
from .distill_credit_research import train_combined_distill_credit
from .verification import SealedVerificationAuthority

FRONTIER_CONTROL_MECHANISMS: Tuple[str, ...] = (
    "first_divergence_credit",
    "dual_rate_anchor_distill_credit",
)

FRONTIER_NEW_MECHANISMS: Tuple[str, ...] = (
    "fisher_selective_dual_rate_credit",
    "adaptive_kl_lagrange_credit",
    "two_phase_plasticity_consolidation",
)

FRONTIER_MECHANISMS: Tuple[str, ...] = FRONTIER_CONTROL_MECHANISMS + FRONTIER_NEW_MECHANISMS


def _sanitize_name(name: str) -> str:
    safe = "".join(c if (c.isalnum() or c == "_") else "_" for c in name)
    if not safe or not safe[0].isalpha():
        safe = f"ext_{safe}"
    return safe


def _wilson_ci(hits: int, total: int, z: float = 1.959964) -> Tuple[float, float]:
    if total <= 0:
        return 0.0, 0.0
    p = hits / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p)) / total + (z * z) / (4.0 * total * total))
    return round(max(0.0, center - half), 5), round(min(1.0, center + half), 5)


def _first_divergence_contrast(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    bsz, seqlen, _ = logits.shape
    first_pos: List[int] = []
    first_tok: List[int] = []
    for i in range(bsz):
        kept = torch.nonzero(labels[i].ne(-100), as_tuple=True)[0]
        if len(kept) == 0:
            continue
        p = int(kept[0].item())
        if 0 < p < seqlen:
            first_pos.append(p - 1)
            first_tok.append(int(labels[i, p].item()))
    if len(first_tok) < 2:
        return logits.new_zeros(())
    margins: List[torch.Tensor] = []
    for idx, (pos, tgt) in enumerate(zip(first_pos, first_tok)):
        foils = [t for t in first_tok if t != tgt]
        if not foils:
            continue
        foil = foils[idx % len(foils)]
        margins.append(F.softplus(-(logits[idx, pos, tgt] - logits[idx, pos, foil])))
    return torch.stack(margins).mean() if margins else logits.new_zeros(())


def _answer_focused_kl(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    temp: float = 2.0,
    answer_weight: float = 2.6,
    full_weight: float = 0.4,
) -> torch.Tensor:
    s_all = F.log_softmax(student_logits / temp, dim=-1)
    t_all = F.softmax(teacher_logits / temp, dim=-1)
    kl_all = F.kl_div(s_all, t_all, reduction="batchmean") * (temp ** 2)
    ans_mask = labels[:, 1:].ne(-100)
    if bool(ans_mask.any().item()):
        s_ans = student_logits[:, :-1, :][ans_mask]
        t_ans = teacher_logits[:, :-1, :][ans_mask]
        kl_ans = F.kl_div(
            F.log_softmax(s_ans / temp, dim=-1),
            F.softmax(t_ans / temp, dim=-1),
            reduction="batchmean",
        ) * (temp ** 2)
    else:
        kl_ans = kl_all
    return answer_weight * kl_ans + full_weight * kl_all


def _compute_replay_fisher_masks(
    model: VincentFactoryLM,
    codec: AsciiCodec,
    replay_tasks: Sequence[Any],
    *,
    protect_fraction: float = 0.40,
    ext_prefix: str = "extensions.",
) -> Tuple[Dict[str, torch.Tensor], int]:
    """Identify top-K% replay-critical parent weights via diagonal Fisher information."""
    model.eval()
    model.zero_grad(set_to_none=True)
    sample = list(replay_tasks[: min(20, len(replay_tasks))])
    bx, by = codec.collate(sample, max_seq_len=model.max_seq_len)
    loss = model(bx, labels=by)["loss"]
    loss.backward()

    scores: List[torch.Tensor] = []
    fisher: Dict[str, torch.Tensor] = {}
    for name, p in model.named_parameters():
        if name.startswith(ext_prefix) or p.grad is None:
            continue
        sq = p.grad.detach().pow(2)
        fisher[name] = sq
        scores.append(sq.reshape(-1))

    protect_masks: Dict[str, torch.Tensor] = {}
    protected_count = 0
    if scores:
        flat = torch.cat(scores)
        q = max(0.05, min(0.95, 1.0 - float(protect_fraction)))
        thresh = float(torch.quantile(flat, q).item())
        for name, sq in fisher.items():
            # 1.0 = high-importance retention-protected coordinate, 0.0 = free plasticity coordinate
            m = (sq >= thresh).to(dtype=sq.dtype)
            protect_masks[name] = m
            protected_count += int(m.sum().item())
    model.zero_grad(set_to_none=True)
    return protect_masks, protected_count


def train_frontier_mechanism(
    parent_model: VincentFactoryLM,
    *,
    mechanism: str,
    train_tasks: Sequence[Any],
    replay_tasks: Sequence[Any],
    extension_module: Optional[nn.Module] = None,
    extension_name: str = "vri_frontier_ext",
    steps: int = 24,
    batch_size: int = 12,
    lr: float = 4.5e-3,
    seed: int = 261218,
) -> Tuple[VincentFactoryLM, Dict[str, Any]]:
    """Train an isolated clone with one of the 5 Retention-Plasticity Frontier mechanisms."""
    require(mechanism in FRONTIER_MECHANISMS, f"Unknown frontier mechanism: {mechanism}")
    if mechanism in FRONTIER_CONTROL_MECHANISMS:
        return train_combined_distill_credit(
            parent_model,
            mechanism=mechanism,
            train_tasks=train_tasks,
            replay_tasks=replay_tasks,
            extension_module=extension_module,
            extension_name=extension_name,
            steps=steps,
            batch_size=batch_size,
            lr=lr,
            seed=seed,
        )

    parent_sha = model_state_digest(parent_model)
    codec = AsciiCodec()
    torch.manual_seed(seed)

    teacher = copy.deepcopy(parent_model)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    child = copy.deepcopy(parent_model)
    safe_ext = _sanitize_name(extension_name)
    if extension_module is not None:
        child.attach_extension(safe_ext, copy.deepcopy(extension_module))
    ext_prefix = f"extensions.{safe_ext}."

    backbone_p: List[nn.Parameter] = []
    ext_p: List[nn.Parameter] = []
    anchors: Dict[str, torch.Tensor] = {}
    for name, p in child.named_parameters():
        p.requires_grad_(True)
        if name.startswith(ext_prefix):
            ext_p.append(p)
        else:
            backbone_p.append(p)
            anchors[name] = p.detach().clone()

    fisher_masks: Dict[str, torch.Tensor] = {}
    protected_coords = 0
    if mechanism == "fisher_selective_dual_rate_credit" and replay_tasks:
        fisher_masks, protected_coords = _compute_replay_fisher_masks(
            child, codec, replay_tasks, protect_fraction=0.40, ext_prefix=ext_prefix
        )

    if mechanism == "fisher_selective_dual_rate_credit":
        base_lrs = [lr * 0.85, lr * 1.8] if ext_p else [lr * 0.85]
        groups = [{"params": backbone_p, "lr": base_lrs[0]}]
        if ext_p:
            groups.append({"params": ext_p, "lr": base_lrs[1]})
    elif mechanism == "adaptive_kl_lagrange_credit":
        base_lrs = [lr * 0.80, lr * 1.5] if ext_p else [lr * 0.80]
        groups = [{"params": backbone_p, "lr": base_lrs[0]}]
        if ext_p:
            groups.append({"params": ext_p, "lr": base_lrs[1]})
    else:  # two_phase_plasticity_consolidation
        base_lrs = [lr * 0.95, lr * 1.5] if ext_p else [lr * 0.95]
        groups = [{"params": backbone_p, "lr": base_lrs[0]}]
        if ext_p:
            groups.append({"params": ext_p, "lr": base_lrs[1]})

    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    trainable_params = backbone_p + ext_p
    ordered_train = list(train_tasks)
    ordered_replay = list(replay_tasks) if replay_tasks else list(train_tasks)

    t0 = time.perf_counter()
    tokens_processed = 0
    losses: List[float] = []
    gen = torch.Generator().manual_seed(seed)

    # Online primal-dual Lagrange multiplier state for adaptive_kl_lagrange_credit
    lambda_kl = 1.2
    kl_target = 0.035
    kl_history: List[float] = []
    phase1_cutoff = max(1, int(round(steps * 0.65)))

    child.train()
    for step in range(steps):
        idx_t = torch.randint(0, len(ordered_train), (batch_size,), generator=gen).tolist()
        idx_r = torch.randint(0, len(ordered_replay), (batch_size,), generator=gen).tolist()
        tx, ty = codec.collate([ordered_train[i] for i in idx_t], max_seq_len=child.max_seq_len)
        rx, ry = codec.collate([ordered_replay[i] for i in idx_r], max_seq_len=child.max_seq_len)
        tokens_processed += int(tx.numel() + rx.numel())

        # Schedule LR per mechanism
        if mechanism == "two_phase_plasticity_consolidation":
            lr_mult = 1.0 if step < phase1_cutoff else 0.35
        else:
            lr_mult = 0.30 + 0.70 * 0.5 * (1.0 + math.cos(math.pi * step / max(steps, 1)))
        for grp, blr in zip(opt.param_groups, base_lrs):
            grp["lr"] = blr * lr_mult

        opt.zero_grad(set_to_none=True)
        out_t = child(tx, labels=ty)
        out_r = child(rx, labels=ry)
        with torch.no_grad():
            t_logits_r = teacher(rx)["logits"]

        kl_focused = _answer_focused_kl(out_r["logits"], t_logits_r, ry, temp=2.0)
        kl_val = float(kl_focused.detach().item())
        kl_history.append(round(kl_val, 5))
        credit = _first_divergence_contrast(out_t["logits"], ty)

        if mechanism == "fisher_selective_dual_rate_credit":
            anchor_pen = out_t["loss"].new_zeros(())
            for name, p in child.named_parameters():
                if name in fisher_masks and name in anchors:
                    anchor_pen = anchor_pen + (fisher_masks[name] * (p - anchors[name]).pow(2)).mean()
            loss = out_t["loss"] + 0.55 * credit + 0.6 * out_r["loss"] + 1.4 * kl_focused + 1.5 * anchor_pen
            loss.backward()
            # Dampen gradients ONLY on Fisher-protected retention coordinates (keep 80% protected, 100% free elsewhere)
            for name, p in child.named_parameters():
                if name in fisher_masks and p.grad is not None:
                    scale = 1.0 - 0.80 * fisher_masks[name]
                    p.grad.mul_(scale)

        elif mechanism == "adaptive_kl_lagrange_credit":
            anchor_pen = out_t["loss"].new_zeros(())
            for name, p in child.named_parameters():
                if name in anchors:
                    anchor_pen = anchor_pen + (p - anchors[name]).pow(2).mean()
            # Primal-dual update on replay KL trust region
            loss = (
                out_t["loss"]
                + 0.55 * credit
                + (0.5 + 0.25 * lambda_kl) * out_r["loss"]
                + lambda_kl * kl_focused
                + (0.15 * lambda_kl) * anchor_pen
            )
            loss.backward()
            lambda_kl = max(0.30, min(6.0, lambda_kl + 4.0 * (kl_val - kl_target)))

        else:  # two_phase_plasticity_consolidation
            if step < phase1_cutoff:
                loss = out_t["loss"] + 0.60 * credit + 0.45 * out_r["loss"] + 0.80 * kl_focused
            else:
                anchor_pen = out_t["loss"].new_zeros(())
                for name, p in child.named_parameters():
                    if name in anchors:
                        anchor_pen = anchor_pen + (p - anchors[name]).pow(2).mean()
                loss = 0.35 * out_t["loss"] + 0.25 * credit + 1.20 * out_r["loss"] + 2.80 * kl_focused + 0.40 * anchor_pen
            loss.backward()

        nn.utils.clip_grad_norm_(trainable_params, 1.0)
        opt.step()
        losses.append(round(float(loss.detach().item()), 5))

    require(model_state_digest(parent_model) == parent_sha, "Immutable parent mutated during frontier training")
    child.eval()
    return child, {
        "mechanism": mechanism,
        "steps": steps,
        "tokens_processed": tokens_processed,
        "trainable_parameters": int(sum(p.numel() for p in trainable_params)),
        "frozen_parameters": 0,
        "protected_fisher_coordinates": protected_coords,
        "final_lambda_kl": round(lambda_kl, 4) if mechanism == "adaptive_kl_lagrange_credit" else None,
        "mean_kl_replay": round(sum(kl_history) / max(len(kl_history), 1), 5),
        "final_loss": losses[-1] if losses else 0.0,
        "wall_seconds": round(time.perf_counter() - t0, 5),
        "peak_rss_bytes": process_memory_stats()["peak_rss_bytes"],
        "final_state_digest": model_state_digest(child),
        "parent_immutable_verified": True,
    }


@dataclass(frozen=True)
class FrontierArmVerdict:
    """Strict confirmation verdict for one arm in the Retention-Plasticity Frontier study."""

    mechanism: str
    arm_role: str  # "control" | "frontier_candidate"
    seeds: Tuple[int, ...]
    steps_per_seed: int
    tokens_processed: int
    trainable_parameters: int
    protected_fisher_coordinates: int
    exploratory_mean_accuracy: float
    calibration_retention_accuracy: float
    calibration_retention_delta: float
    baseline_confirmation_accuracy: float
    confirmation_mean_accuracy: float
    confirmation_std_accuracy: float
    gain_vs_baseline: float
    strongest_control_name: str
    strongest_control_accuracy: float
    excess_over_strong_control: float
    strongest_retention_safe_control_name: str
    strongest_retention_safe_control_accuracy: float
    excess_over_retention_safe_control: float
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
    qualified_under_immutable_policy: bool
    beats_retention_safe_control_and_preserves: bool
    rejection_reasons: Tuple[str, ...]
    parent_immutable_verified: bool
    reproducibility_verified: bool
    wall_seconds: float
    peak_rss_bytes: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class RetentionFrontierLab:
    """Executes matched-budget 5-arm Retention-Plasticity Frontier experiments with zero leakage."""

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
        mechanisms: Sequence[str] = FRONTIER_MECHANISMS,
        seeds: Sequence[int] = (261218, 261235),
        steps: int = 24,
        lr: float = 4.5e-3,
    ) -> Dict[str, Any]:
        """Run matched controls + 3 new frontier mechanisms with retention-feasible exploratory selection."""
        policy: ImmutableAcceptancePolicy = self.authority.policy
        parent_sha = model_state_digest(parent_model)
        self.authority.assert_train_tasks_uncontaminated(list(train_tasks) + list(replay_tasks))

        # Baseline evaluations (never leaks confirmation into selection)
        base_cal_ret_rep = self.authority.evaluator.evaluate(
            "frontier_base_cal_ret",
            self.codec.make_predict_fn(parent_model),
            calibration_retention_panel,
            evaluate_counterfactuals=False,
            evaluate_robustness=False,
            evaluate_self_correction=False,
        )
        base_cal_ret = float(base_cal_ret_rep.dimensions["generated_answer_accuracy"]["accuracy"])

        base_conf_rep = self.authority.evaluator.evaluate(
            "frontier_base_conf",
            self.codec.make_predict_fn(parent_model),
            confirmation_panel,
            retention_panel=retention_panel,
            evaluate_counterfactuals=True,
            evaluate_robustness=False,
            evaluate_self_correction=False,
        )
        base_acc = float(base_conf_rep.dimensions["generated_answer_accuracy"]["accuracy"])
        base_ret = float(base_conf_rep.dimensions["catastrophic_forgetting"]["retention_accuracy"])

        raw_runs: Dict[str, Dict[str, Any]] = {}
        token_counts: List[int] = []
        for mech in mechanisms:
            exp_accs, cal_rets, conf_accs, sealed_rets, oods, cfs = [], [], [], [], [], []
            pooled_base, pooled_cand = [], []
            conf_items_by_seed: Dict[int, List[bool]] = {}
            hits_tot, n_tot = 0, 0
            toks_tot, wall_tot, peak_rss = 0, 0.0, 0
            n_tr, n_prot = 0, 0
            repro_ok = False

            for idx, s in enumerate(seeds):
                trained, info = train_frontier_mechanism(
                    parent_model,
                    mechanism=mech,
                    train_tasks=train_tasks,
                    replay_tasks=replay_tasks,
                    extension_module=extension_module,
                    steps=steps,
                    lr=lr,
                    seed=int(s),
                )
                if idx == 0:
                    _, ra = train_frontier_mechanism(
                        parent_model,
                        mechanism=mech,
                        train_tasks=train_tasks,
                        replay_tasks=replay_tasks,
                        extension_module=extension_module,
                        steps=min(2, steps),
                        lr=lr,
                        seed=int(s),
                    )
                    _, rb = train_frontier_mechanism(
                        parent_model,
                        mechanism=mech,
                        train_tasks=train_tasks,
                        replay_tasks=replay_tasks,
                        extension_module=extension_module,
                        steps=min(2, steps),
                        lr=lr,
                        seed=int(s),
                    )
                    repro_ok = ra["final_state_digest"] == rb["final_state_digest"]

                pred_fn = self.codec.make_predict_fn(trained)
                exp_rep = self.authority.evaluator.evaluate(
                    f"front_exp_{mech}_s{s}",
                    pred_fn,
                    exploratory_panel,
                    evaluate_counterfactuals=False,
                    evaluate_robustness=False,
                    evaluate_self_correction=False,
                )
                cal_ret_rep = self.authority.evaluator.evaluate(
                    f"front_calret_{mech}_s{s}",
                    pred_fn,
                    calibration_retention_panel,
                    evaluate_counterfactuals=False,
                    evaluate_robustness=False,
                    evaluate_self_correction=False,
                )
                conf_rep = self.authority.evaluator.evaluate(
                    f"front_conf_{mech}_s{s}",
                    pred_fn,
                    confirmation_panel,
                    retention_panel=retention_panel,
                    parent_retention_accuracy=base_ret,
                    evaluate_counterfactuals=True,
                    evaluate_robustness=False,
                    evaluate_self_correction=False,
                )
                exp_accs.append(float(exp_rep.dimensions["generated_answer_accuracy"]["accuracy"]))
                cal_rets.append(float(cal_ret_rep.dimensions["generated_answer_accuracy"]["accuracy"]))
                conf_accs.append(float(conf_rep.dimensions["generated_answer_accuracy"]["accuracy"]))
                sealed_rets.append(float(conf_rep.dimensions["catastrophic_forgetting"]["retention_accuracy"]))
                oods.append(float(conf_rep.dimensions["unseen_problem_structures"]["accuracy"]))
                cfs.append(
                    (conf_rep.counterfactual_both_correct / conf_rep.counterfactual_total)
                    if conf_rep.counterfactual_total > 0
                    else 0.0
                )
                hits_tot += int(conf_rep.dimensions["generated_answer_accuracy"]["hits"])
                n_tot += int(conf_rep.dimensions["generated_answer_accuracy"]["total"])
                pooled_base.extend(base_conf_rep.per_item_correct)
                pooled_cand.extend(conf_rep.per_item_correct)
                conf_items_by_seed[int(s)] = list(conf_rep.per_item_correct)
                toks_tot += int(info["tokens_processed"])
                wall_tot += float(info["wall_seconds"])
                peak_rss = max(peak_rss, int(info["peak_rss_bytes"]))
                n_tr = int(info["trainable_parameters"])
                n_prot = int(info.get("protected_fisher_coordinates", 0))

            token_counts.append(toks_tot)
            mean_conf = sum(conf_accs) / len(conf_accs)
            std_conf = math.sqrt(sum((a - mean_conf) ** 2 for a in conf_accs) / len(conf_accs))
            raw_runs[mech] = {
                "exp_mean": sum(exp_accs) / len(exp_accs),
                "cal_ret_mean": sum(cal_rets) / len(cal_rets),
                "conf_mean": mean_conf,
                "conf_std": std_conf,
                "ret_mean": sum(sealed_rets) / len(sealed_rets),
                "ood_mean": sum(oods) / len(oods),
                "cf_mean": sum(cfs) / len(cfs),
                "hits": hits_tot,
                "n": n_tot,
                "pooled_base": pooled_base,
                "pooled_cand": pooled_cand,
                "conf_items_by_seed": conf_items_by_seed,
                "toks": toks_tot,
                "wall": wall_tot,
                "peak_rss": peak_rss,
                "n_tr": n_tr,
                "n_prot": n_prot,
                "repro_ok": repro_ok,
            }

        ctrl_names = [m for m in mechanisms if m in FRONTIER_CONTROL_MECHANISMS]
        require(len(ctrl_names) >= 1, "At least one matched control required")
        strongest_ctrl = max(sorted(ctrl_names), key=lambda m: raw_runs[m]["conf_mean"])
        strongest_ctrl_acc = raw_runs[strongest_ctrl]["conf_mean"]
        strongest_ctrl_items: List[bool] = []
        for s in seeds:
            strongest_ctrl_items.extend(raw_runs[strongest_ctrl]["conf_items_by_seed"][int(s)])

        ret_safe_ctrls = [
            m for m in ctrl_names if (raw_runs[m]["ret_mean"] - base_ret) >= -policy.max_retention_drop
        ]
        safe_ctrl = (
            max(sorted(ret_safe_ctrls), key=lambda m: raw_runs[m]["conf_mean"])
            if ret_safe_ctrls
            else strongest_ctrl
        )
        safe_ctrl_acc = raw_runs[safe_ctrl]["conf_mean"]

        prelim: List[Dict[str, Any]] = []
        raw_ps_base: List[float] = []
        raw_ps_ctrl: List[float] = []
        for mech in mechanisms:
            r = raw_runs[mech]
            gain = r["conf_mean"] - base_acc
            excess = r["conf_mean"] - strongest_ctrl_acc
            excess_safe = r["conf_mean"] - safe_ctrl_acc
            ret_delta = r["ret_mean"] - base_ret
            cal_ret_delta = r["cal_ret_mean"] - base_cal_ret
            w_lo, w_hi = _wilson_ci(r["hits"], r["n"])
            p_base = float(mcnemar_exact_p(r["pooled_base"], r["pooled_cand"])["exact_two_sided_p"])
            p_ctrl = float(mcnemar_exact_p(strongest_ctrl_items, r["pooled_cand"])["exact_two_sided_p"])
            ci_base = paired_bootstrap_ci(r["pooled_base"], r["pooled_cand"])
            ci_ctrl = paired_bootstrap_ci(strongest_ctrl_items, r["pooled_cand"])

            reasons: List[str] = []
            if len(seeds) < policy.min_confirmation_seeds:
                reasons.append(f"insufficient_seeds:{len(seeds)}<{policy.min_confirmation_seeds}")
            if not r["repro_ok"]:
                reasons.append("reproducibility_failed")
            if gain < policy.min_gain_vs_untrained_baseline:
                reasons.append(f"insufficient_baseline_gain:{gain:.4f}<{policy.min_gain_vs_untrained_baseline:.4f}")
            if excess < policy.min_excess_over_strong_control:
                reasons.append(
                    f"did_not_beat_strong_control({strongest_ctrl}):{excess:.4f}<{policy.min_excess_over_strong_control:.4f}"
                )
            if ret_delta < -policy.max_retention_drop:
                reasons.append(f"retention_drop_exceeded:{ret_delta:.4f}<-{policy.max_retention_drop:.4f}")

            preserves = ret_delta >= -policy.max_retention_drop
            beats_safe = bool(preserves and excess_safe >= policy.min_excess_over_strong_control and gain >= policy.min_gain_vs_untrained_baseline)
            raw_ps_base.append(p_base)
            raw_ps_ctrl.append(p_ctrl)
            prelim.append(
                {
                    "reasons_pre_holm": reasons,
                    "kwargs": {
                        "mechanism": mech,
                        "arm_role": "control" if mech in FRONTIER_CONTROL_MECHANISMS else "frontier_candidate",
                        "seeds": tuple(int(s) for s in seeds),
                        "steps_per_seed": steps,
                        "tokens_processed": r["toks"],
                        "trainable_parameters": r["n_tr"],
                        "protected_fisher_coordinates": r["n_prot"],
                        "exploratory_mean_accuracy": round(r["exp_mean"], 5),
                        "calibration_retention_accuracy": round(r["cal_ret_mean"], 5),
                        "calibration_retention_delta": round(cal_ret_delta, 5),
                        "baseline_confirmation_accuracy": round(base_acc, 5),
                        "confirmation_mean_accuracy": round(r["conf_mean"], 5),
                        "confirmation_std_accuracy": round(r["conf_std"], 5),
                        "gain_vs_baseline": round(gain, 5),
                        "strongest_control_name": strongest_ctrl,
                        "strongest_control_accuracy": round(strongest_ctrl_acc, 5),
                        "excess_over_strong_control": round(excess, 5),
                        "strongest_retention_safe_control_name": safe_ctrl,
                        "strongest_retention_safe_control_accuracy": round(safe_ctrl_acc, 5),
                        "excess_over_retention_safe_control": round(excess_safe, 5),
                        "baseline_retention_accuracy": round(base_ret, 5),
                        "retention_mean_accuracy": round(r["ret_mean"], 5),
                        "retention_delta": round(ret_delta, 5),
                        "ood_accuracy": round(r["ood_mean"], 5),
                        "counterfactual_consistency": round(r["cf_mean"], 5),
                        "wilson_ci_low": w_lo,
                        "wilson_ci_high": w_hi,
                        "bootstrap_delta_vs_baseline_ci": ci_base,
                        "bootstrap_delta_vs_strong_control_ci": ci_ctrl,
                        "mcnemar_p_vs_baseline": round(p_base, 6),
                        "holm_p_vs_baseline": round(p_base, 6),
                        "mcnemar_p_vs_strong_control": round(p_ctrl, 6),
                        "holm_p_vs_strong_control": round(p_ctrl, 6),
                        "preserves_retention_strict": preserves,
                        "qualified_under_immutable_policy": False,
                        "beats_retention_safe_control_and_preserves": beats_safe,
                        "rejection_reasons": (),
                        "parent_immutable_verified": (model_state_digest(parent_model) == parent_sha),
                        "reproducibility_verified": r["repro_ok"],
                        "wall_seconds": round(r["wall"], 5),
                        "peak_rss_bytes": r["peak_rss"],
                    },
                }
            )

        adj_base = holm_bonferroni(raw_ps_base)
        adj_ctrl = holm_bonferroni(raw_ps_ctrl)
        verdicts: List[FrontierArmVerdict] = []
        for item, ab, ac in zip(prelim, adj_base, adj_ctrl):
            kw = item["kwargs"]
            kw["holm_p_vs_baseline"] = round(float(ab), 6)
            kw["holm_p_vs_strong_control"] = round(float(ac), 6)
            reasons = list(item["reasons_pre_holm"])
            if ab > policy.max_holm_alpha:
                reasons.append(f"holm_p_exceeded:{ab:.4f}>{policy.max_holm_alpha:.4f}")
            kw["rejection_reasons"] = tuple(reasons)
            kw["qualified_under_immutable_policy"] = len(reasons) == 0
            verdicts.append(FrontierArmVerdict(**kw))

        # Zero-leakage retention-feasible selection: uses ONLY exploratory accuracy + calibration retention!
        cal_feasible = [v for v in verdicts if v.calibration_retention_delta >= -policy.max_retention_drop]
        if cal_feasible:
            selected = max(
                cal_feasible,
                key=lambda v: (v.exploratory_mean_accuracy, v.calibration_retention_delta, v.mechanism),
            )
            selection_basis = "exploratory_accuracy_subject_to_calibration_retention"
        else:
            selected = max(
                verdicts,
                key=lambda v: (v.calibration_retention_delta, v.exploratory_mean_accuracy, v.mechanism),
            )
            selection_basis = "highest_calibration_retention_fallback"

        return {
            "policy_digest": policy.digest(),
            "exploratory_panel_digest": exploratory_panel.sealed_digest,
            "calibration_retention_panel_digest": calibration_retention_panel.sealed_digest,
            "confirmation_panel_digest": confirmation_panel.sealed_digest,
            "retention_panel_digest": retention_panel.sealed_digest,
            "matched_steps_per_seed": steps,
            "matched_seeds": list(seeds),
            "matched_tokens_exact": len(set(token_counts)) == 1,
            "baseline_calibration_retention_accuracy": round(base_cal_ret, 5),
            "baseline_confirmation_accuracy": round(base_acc, 5),
            "baseline_retention_accuracy": round(base_ret, 5),
            "strongest_control_name": strongest_ctrl,
            "strongest_control_accuracy": round(strongest_ctrl_acc, 5),
            "strongest_retention_safe_control_name": safe_ctrl,
            "strongest_retention_safe_control_accuracy": round(safe_ctrl_acc, 5),
            "exploratory_retention_feasible_mechanism": selected.mechanism,
            "selection_basis": selection_basis,
            "mechanisms_preserving_retention_strict": [v.mechanism for v in verdicts if v.preserves_retention_strict],
            "mechanisms_beating_retention_safe_control": [
                v.mechanism for v in verdicts if v.beats_retention_safe_control_and_preserves
            ],
            "mechanisms_qualified_under_immutable_policy": [
                v.mechanism for v in verdicts if v.qualified_under_immutable_policy
            ],
            "verdicts": [v.to_dict() for v in verdicts],
        }
