"""Combined Parent-Output Distillation + First-Divergence Credit Research Study.

Directly follows up on the archived 8-mechanism retention study (Run 50239783251,
0/8 qualifying, where `parent_output_distillation` reached 43.75% target / 68.75%
retention and `first_divergence_credit` reached 41.67% target / 68.75% retention).

Investigates three genuinely distinct combined mechanisms against matched controls
under identical steps, tokens, seeds, exploratory selection, fresh one-time
confirmation panel, and unchanged `ImmutableAcceptancePolicy`:

Controls (matched budget):
  1. `parent_output_distillation`         — Best single mechanism from Run 50239783251
  2. `first_divergence_credit`            — Second-best single mechanism from Run 50239783251
  3. `matched_residual_distill_credit`    — Parameter-matched featureless residual with combined objective

New Combined Research Mechanisms:
  4. `focused_answer_kl_plus_credit`      — Answer-position-weighted teacher KL (2.6x on supervised
                                            answer logits + 0.4x full-seq KL) + first-divergence credit
                                            + cosine LR annealing + parent L2 anchor
  5. `dual_rate_anchor_distill_credit`    — Dual LR (0.35x backbone, 1.6x invented extension) +
                                            parent L2 anchor + answer-focused KL + first-divergence credit
  6. `gated_frozen_parent_distill_credit` — 100% frozen parent weights + invented extension trained
                                            with zero-shift hidden-state replay anchor ||ext(h_r)-h_r||^2
                                            + answer-focused replay KL + first-divergence credit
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

from vincent.factory import (
    SealedEvaluationPanel,
    VincentFactoryLM,
    model_state_digest,
)
from vincent.factory.cognitive import MatchedResidualControl
from vincent.factory.evaluator import mcnemar_exact_p, wilson_ci
from vincent.factory.orchestrator import AsciiCodec
from vincent.factory.search import holm_bonferroni
from vincent.vri.verification import paired_bootstrap_ci

from .contracts import ImmutableAcceptancePolicy, process_memory_stats, require
from .retention_learning import train_with_retention_mechanism
from .verification import SealedVerificationAuthority

COMBINED_MECHANISMS: Tuple[str, ...] = (
    "parent_output_distillation",
    "first_divergence_credit",
    "matched_residual_distill_credit",
    "focused_answer_kl_plus_credit",
    "dual_rate_anchor_distill_credit",
    "gated_frozen_parent_distill_credit",
)


def _sanitize_ext_name(name: str) -> str:
    safe = "".join(c if (c.isalnum() or c == "_") else "_" for c in name)
    if not safe or not safe[0].isalpha():
        safe = f"ext_{safe}"
    return safe


def _compute_first_divergence_contrast_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    """First-divergence answer-token contrast loss aligned with native decision_credit."""
    bsz, seqlen, _vocab = logits.shape
    margins: List[torch.Tensor] = []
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
    for idx, (pos, tgt) in enumerate(zip(first_pos, first_tok)):
        foils = [t for t in first_tok if t != tgt]
        if not foils:
            continue
        foil = foils[idx % len(foils)]
        margin = logits[idx, pos, tgt] - logits[idx, pos, foil]
        margins.append(F.softplus(-margin))
    if not margins:
        return logits.new_zeros(())
    return torch.stack(margins).mean()


def _answer_focused_kl_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    temp: float = 2.0,
) -> torch.Tensor:
    """KL distillation focused on supervised answer decision positions + full-sequence stability."""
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
    return 0.4 * kl_all + 2.6 * kl_ans


def train_combined_distill_credit(
    parent_model: VincentFactoryLM,
    *,
    mechanism: str,
    train_tasks: Sequence[Any],
    replay_tasks: Sequence[Any],
    extension_module: Optional[nn.Module] = None,
    extension_name: str = "vri_comb_ext",
    steps: int = 24,
    batch_size: int = 12,
    lr: float = 4.5e-3,
    seed: int = 261218,
    distill_temp: float = 2.0,
    credit_weight: float = 0.5,
) -> Tuple[VincentFactoryLM, Dict[str, Any]]:
    """Train an isolated clone with one of the combined distillation+credit mechanisms."""
    require(mechanism in COMBINED_MECHANISMS, f"Unknown combined mechanism: {mechanism}")
    if mechanism in ("parent_output_distillation", "first_divergence_credit"):
        return train_with_retention_mechanism(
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
            distill_temp=distill_temp,
            credit_weight=credit_weight,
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
        child.attach_extension(safe_ext, copy.deepcopy(extension_module))
    ext_prefix = f"extensions.{safe_ext}."

    anchor_parent: Dict[str, torch.Tensor] = {}
    if mechanism == "gated_frozen_parent_distill_credit":
        require(extension_module is not None, "gated_frozen_parent_distill_credit requires extension_module")
        for name, p in child.named_parameters():
            p.requires_grad_(name.startswith(ext_prefix))
        trainable_params = [p for p in child.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(trainable_params, lr=lr * 1.5, weight_decay=0.01)
    elif mechanism == "dual_rate_anchor_distill_credit":
        backbone_p, ext_p = [], []
        for name, p in child.named_parameters():
            p.requires_grad_(True)
            if name.startswith(ext_prefix):
                ext_p.append(p)
            else:
                backbone_p.append(p)
                anchor_parent[name] = p.detach().clone()
        param_groups = [{"params": backbone_p, "lr": lr * 0.35}]
        if ext_p:
            param_groups.append({"params": ext_p, "lr": lr * 1.6})
        opt = torch.optim.AdamW(param_groups, weight_decay=0.01)
        trainable_params = backbone_p + ext_p
    else:
        for name, p in child.named_parameters():
            p.requires_grad_(True)
            if not name.startswith(ext_prefix):
                anchor_parent[name] = p.detach().clone()
        trainable_params = [p for p in child.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(trainable_params, lr=lr * 0.75, weight_decay=0.01)

    n_trainable = int(sum(p.numel() for p in trainable_params))
    n_frozen = int(sum(p.numel() for p in child.parameters() if not p.requires_grad))
    base_lrs = [float(g["lr"]) for g in opt.param_groups]

    ordered_train = list(train_tasks)
    ordered_replay = list(replay_tasks) if replay_tasks else list(train_tasks)

    t0 = time.perf_counter()
    tokens_processed = 0
    losses: List[float] = []
    gen = torch.Generator().manual_seed(seed)

    child.train()
    for step in range(steps):
        cos_mult = 0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * step / max(steps, 1)))
        for grp, blr in zip(opt.param_groups, base_lrs):
            grp["lr"] = blr * cos_mult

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

        kl_focused = _answer_focused_kl_loss(out_r["logits"], t_logits_r, ry, temp=distill_temp)
        credit = _compute_first_divergence_contrast_loss(out_t["logits"], ty)

        if mechanism == "gated_frozen_parent_distill_credit":
            zero_shift_pen = (out_r["hidden"] - t_hidden_r).pow(2).mean()
            loss = out_t["loss"] + credit_weight * credit + 0.6 * out_r["loss"] + 1.5 * kl_focused + 5.0 * zero_shift_pen
        else:
            loss = out_t["loss"] + credit_weight * credit + 0.6 * out_r["loss"] + 1.5 * kl_focused
            if anchor_parent:
                anc = loss.new_zeros(())
                for name, p in child.named_parameters():
                    if name in anchor_parent:
                        anc = anc + (p - anchor_parent[name]).pow(2).mean()
                loss = loss + 0.08 * anc

        require(bool(torch.isfinite(loss).item()), f"Non-finite loss in {mechanism} step {step}")
        loss.backward()
        nn.utils.clip_grad_norm_(trainable_params, 1.0)
        opt.step()
        losses.append(round(float(loss.detach().item()), 5))

    require(model_state_digest(parent_model) == parent_sha, "Immutable parent mutated")
    return child, {
        "mechanism": mechanism,
        "steps": steps,
        "tokens_processed": tokens_processed,
        "trainable_parameters": n_trainable,
        "frozen_parameters": n_frozen,
        "loss_history": losses,
        "final_loss": losses[-1] if losses else 0.0,
        "wall_seconds": round(time.perf_counter() - t0, 5),
        "peak_rss_bytes": process_memory_stats()["peak_rss_bytes"],
        "final_state_digest": model_state_digest(child),
        "parent_immutable_verified": True,
    }


@dataclass(frozen=True)
class CombinedArmVerdict:
    """Strict confirmation verdict for one arm in the combined distillation+credit study."""

    mechanism: str
    arm_role: str
    seeds: Tuple[int, ...]
    steps_per_seed: int
    tokens_processed: int
    trainable_parameters: int
    frozen_parameters: int
    exploratory_mean_accuracy: float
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
    qualified_under_immutable_policy: bool
    rejection_reasons: Tuple[str, ...]
    reproducibility_verified: bool
    parent_immutable_verified: bool
    wall_seconds: float
    peak_rss_bytes: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class CombinedDistillCreditLab:
    """Runs matched-budget experiments combining distillation + first-divergence credit."""

    CONTROL_ARMS = frozenset({"parent_output_distillation", "first_divergence_credit", "matched_residual_distill_credit"})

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
        mechanisms: Sequence[str] = COMBINED_MECHANISMS,
        seeds: Sequence[int] = (261218, 261235),
        steps: int = 24,
        lr: float = 4.5e-3,
    ) -> Dict[str, Any]:
        policy: ImmutableAcceptancePolicy = self.authority.policy
        parent_sha = model_state_digest(parent_model)
        self.authority.assert_train_tasks_uncontaminated(list(train_tasks) + list(replay_tasks))
        require(
            confirmation_panel.sealed_digest != exploratory_panel.sealed_digest,
            "Confirmation panel must be distinct from exploratory panel",
        )

        base_conf = self.authority.evaluator.evaluate(
            "combined_study_baseline",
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
        for mech in mechanisms:
            mod_for_arm = matched_ctrl_mod if mech == "matched_residual_distill_credit" else extension_module
            exp_accs, conf_reps = [], {}
            toks_tot, wall_tot, peak_rss = 0, 0.0, 0
            n_tr, n_fr = 0, 0
            repro_ok = False

            for idx, s in enumerate(seeds):
                trained, info = train_combined_distill_credit(
                    parent_model,
                    mechanism=mech,
                    train_tasks=train_tasks,
                    replay_tasks=replay_tasks,
                    extension_module=mod_for_arm,
                    extension_name=f"comb_{mech[:10]}",
                    steps=steps,
                    lr=lr,
                    seed=int(s),
                )
                if idx == 0:
                    _, ra = train_combined_distill_credit(
                        parent_model,
                        mechanism=mech,
                        train_tasks=train_tasks,
                        replay_tasks=replay_tasks,
                        extension_module=mod_for_arm,
                        extension_name=f"comb_{mech[:10]}",
                        steps=min(2, steps),
                        lr=lr,
                        seed=int(s),
                    )
                    _, rb = train_combined_distill_credit(
                        parent_model,
                        mechanism=mech,
                        train_tasks=train_tasks,
                        replay_tasks=replay_tasks,
                        extension_module=mod_for_arm,
                        extension_name=f"comb_{mech[:10]}",
                        steps=min(2, steps),
                        lr=lr,
                        seed=int(s),
                    )
                    repro_ok = ra["final_state_digest"] == rb["final_state_digest"]

                exp_rep = self.authority.evaluator.evaluate(
                    f"comb_exp_{mech}_s{s}",
                    self.codec.make_predict_fn(trained),
                    exploratory_panel,
                    retention_panel=retention_panel,
                    parent_retention_accuracy=base_ret,
                    evaluate_counterfactuals=False,
                    evaluate_robustness=False,
                    evaluate_self_correction=False,
                )
                conf_rep = self.authority.evaluator.evaluate(
                    f"comb_conf_{mech}_s{s}",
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

            mean_conf = sum(
                r.dimensions["generated_answer_accuracy"]["accuracy"] for r in conf_reps.values()
            ) / max(len(conf_reps), 1)
            raw_runs[mech] = {
                "arm_role": "control" if mech in self.CONTROL_ARMS else "combined_candidate",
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

        ctrl_names = [m for m in mechanisms if m in self.CONTROL_ARMS]
        require(len(ctrl_names) >= 1, "At least one matched control required")
        strongest_ctrl = max(sorted(ctrl_names), key=lambda m: raw_runs[m]["conf_mean"])
        strongest_ctrl_acc = float(raw_runs[strongest_ctrl]["conf_mean"])
        strongest_ctrl_reps = raw_runs[strongest_ctrl]["conf_reps"]

        prelim: List[Dict[str, Any]] = []
        raw_ps_base: List[float] = []
        raw_ps_ctrl: List[float] = []

        for mech in mechanisms:
            r = raw_runs[mech]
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
                        "mechanism": mech,
                        "arm_role": r["arm_role"],
                        "seeds": tuple(int(s) for s in seeds),
                        "steps_per_seed": steps,
                        "tokens_processed": r["tokens"],
                        "trainable_parameters": r["n_tr"],
                        "frozen_parameters": r["n_fr"],
                        "exploratory_mean_accuracy": round(r["exp_mean"], 5),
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
        verdicts: List[CombinedArmVerdict] = []
        for item, pb, pc in zip(prelim, adj_b, adj_c):
            kw = item["kw"]
            kw["holm_p_vs_baseline"] = round(float(pb), 6)
            kw["holm_p_vs_strong_control"] = round(float(pc), 6)
            reasons = list(item["reasons_pre_holm"])
            if pb > policy.max_holm_alpha:
                reasons.append(f"holm_p_exceeded:{pb:.4f}>{policy.max_holm_alpha:.4f}")
            kw["rejection_reasons"] = tuple(reasons)
            kw["qualified_under_immutable_policy"] = len(reasons) == 0
            verdicts.append(CombinedArmVerdict(**kw))

        usable = [v for v in verdicts if v.mechanism != "gated_frozen_parent_distill_credit"]
        exp_selected = max(usable, key=lambda v: (v.exploratory_mean_accuracy, v.mechanism))
        any_preserves_ret = [v.mechanism for v in verdicts if v.preserves_retention_strict]
        any_qualified = [v.mechanism for v in verdicts if v.qualified_under_immutable_policy]

        token_counts = {v.tokens_processed for v in verdicts}
        return {
            "policy_digest": policy.digest(),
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
            "exploratory_selected_mechanism": exp_selected.mechanism,
            "mechanisms_preserving_retention_strict": any_preserves_ret,
            "mechanisms_qualified_under_immutable_policy": any_qualified,
            "verdicts": [v.to_dict() for v in verdicts],
        }
