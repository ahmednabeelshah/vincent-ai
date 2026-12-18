"""Section 4: Intelligence Acquisition & Retention Laboratory (`RetentionAndAcquisitionLab`).

Directly investigates and addresses the Phase 1/2 retention degradation (75% -> 50%)
and the Phase 3 8-mechanism finding (run 50239783251: 0/8 passed strict retention
`delta >= -0.02`, with `parent_output_distillation` at 43.75%/68.75% and
`first_divergence_credit` at 41.67%/68.75% / OOD 68.75% / CF 25.0% strongest).

Implements both the original 8 single mechanisms AND 4 targeted combined mechanisms
specifically addressing the diagnosed failure modes (padding-diluted KL & unprotected
retained decision margins):
  9. `answer_focused_distill_credit`   — Per-token masked parent-output KL (4x answer-token weight)
                                         + first-divergence decision-margin credit on BOTH target & retained answers
 10. `distill_credit_pcgrad`           — Answer-focused distillation + first-divergence credit
                                         + orthogonal PCGrad projection removing target grads conflicting with retention
 11. `distill_credit_fisher_anchor`    — Answer-focused distillation + first-divergence credit
                                         + diagonal Fisher-weighted EWC anchor on parent weights
 12. `frozen_parent_distilled_ext`     — 100% frozen parent weights + trainable zero-init extension regularized by
                                         answer-focused parent-output KL (zero parent drift) + first-divergence credit

All comparisons run under STRICTLY MATCHED step budgets, token budgets, seeds,
unchanged strict retention gates (`retention_delta >= -0.02`), and fresh confirmation panels.
Training-loss reduction alone is NEVER treated as intelligence improvement.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from vincent.factory import (
    CurriculumEngine,
    SealedEvaluationPanel,
    UniversalEvaluator,
    VincentFactoryLM,
    model_state_digest,
)
from vincent.factory.cognitive import MatchedResidualControl
from vincent.factory.orchestrator import AsciiCodec

from .contracts import process_memory_stats, require

SINGLE_RETENTION_MECHANISMS: Tuple[str, ...] = (
    "full_finetune_replay",
    "frozen_parent_extension",
    "parent_output_distillation",
    "gradient_conflict_projection",
    "dynamic_parameter_isolation",
    "replay_protected_subspace",
    "first_divergence_credit",
    "primitive_trace_curriculum",
)

COMBINED_RETENTION_MECHANISMS: Tuple[str, ...] = (
    "answer_focused_distill_credit",
    "distill_credit_pcgrad",
    "distill_credit_fisher_anchor",
    "frozen_parent_distilled_ext",
)

RETENTION_MECHANISMS: Tuple[str, ...] = SINGLE_RETENTION_MECHANISMS + COMBINED_RETENTION_MECHANISMS


@dataclass(frozen=True)
class RetentionMechanismReceipt:
    """Measured multi-seed receipt for one intelligence-acquisition / retention mechanism."""

    mechanism: str
    seeds: Tuple[int, ...]
    steps_per_seed: int
    tokens_processed: int
    trainable_parameters: int
    frozen_parameters: int
    baseline_confirmation_accuracy: float
    confirmation_mean_accuracy: float
    confirmation_std_accuracy: float
    gain_vs_baseline: float
    baseline_retention_accuracy: float
    retention_mean_accuracy: float
    retention_delta: float
    ood_accuracy: float
    counterfactual_consistency: float
    mean_final_loss: float
    preserves_retention_strict: bool  # unchanged strict gate: retention_delta >= -0.02
    beats_baseline_and_preserves_retention: bool
    wall_seconds: float
    peak_rss_bytes: int
    parent_immutable_verified: bool
    reproducibility_verified: bool
    architecture_role: str = "invented_extension"
    final_state_digests: Dict[int, str] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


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


def _answer_focused_masked_kl(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    *,
    pad_id: int = 0,
    temp: float = 2.0,
    answer_weight: float = 4.0,
) -> torch.Tensor:
    """Per-token masked KL divergence excluding PAD tokens and upweighting answer decisions.

    Directly corrects the padding-dilution and batchmean-over-3D scaling bug found
    in the initial 8-mechanism retention study (run 50239783251).
    """
    # Align causal next-token positions: logits[:, :-1] predict input_ids[:, 1:] / labels[:, 1:]
    s_logp = F.log_softmax(student_logits[:, :-1, :] / temp, dim=-1)
    t_prob = F.softmax(teacher_logits[:, :-1, :] / temp, dim=-1)
    per_pos_kl = F.kl_div(s_logp, t_prob, reduction="none").sum(dim=-1)  # [B, T-1]

    non_pad = input_ids[:, 1:].ne(pad_id).to(dtype=per_pos_kl.dtype)
    is_answer = labels[:, 1:].ne(-100).to(dtype=per_pos_kl.dtype)
    weights = non_pad * (1.0 + (answer_weight - 1.0) * is_answer)
    denom = weights.sum().clamp_min(1.0)
    return ((per_pos_kl * weights).sum() / denom) * (temp ** 2)


def _estimate_fisher_diagonal(
    model: VincentFactoryLM,
    codec: AsciiCodec,
    replay_tasks: Sequence[Any],
    *,
    extension_prefix: str = "extensions.",
) -> Dict[str, torch.Tensor]:
    """Compute diagonal empirical Fisher information on replay tasks for parent weights."""
    model.eval()
    model.zero_grad(set_to_none=True)
    sample = list(replay_tasks[: min(16, len(replay_tasks))])
    bx, by = codec.collate(sample, max_seq_len=model.max_seq_len)
    loss = model(bx, labels=by)["loss"]
    loss.backward()

    fisher: Dict[str, torch.Tensor] = {}
    for name, p in model.named_parameters():
        if name.startswith(extension_prefix) or p.grad is None:
            continue
        fisher[name] = p.grad.detach().pow(2).clone()
    model.zero_grad(set_to_none=True)
    return fisher


def _estimate_fisher_freeze_masks(
    model: VincentFactoryLM,
    codec: AsciiCodec,
    replay_tasks: Sequence[Any],
    *,
    freeze_fraction: float = 0.55,
    extension_prefix: str = "extensions.",
) -> Dict[str, torch.Tensor]:
    fisher = _estimate_fisher_diagonal(model, codec, replay_tasks, extension_prefix=extension_prefix)
    masks: Dict[str, torch.Tensor] = {}
    if fisher:
        all_s = torch.cat([sq.reshape(-1) for sq in fisher.values()])
        q = max(0.0, min(0.95, 1.0 - float(freeze_fraction)))
        thresh = float(torch.quantile(all_s, q).item())
        for name, sq in fisher.items():
            masks[name] = (sq <= thresh).to(dtype=sq.dtype)
    return masks


def train_with_retention_mechanism(
    parent_model: VincentFactoryLM,
    *,
    mechanism: str,
    train_tasks: Sequence[Any],
    replay_tasks: Sequence[Any],
    extension_module: Optional[nn.Module] = None,
    extension_name: str = "vri_ret_ext",
    steps: int = 24,
    batch_size: int = 12,
    lr: float = 4.5e-3,
    seed: int = 261218,
    distill_weight: float = 1.5,
    distill_temp: float = 2.0,
    credit_weight: float = 0.5,
    fisher_anchor_weight: float = 12.0,
) -> Tuple[VincentFactoryLM, Dict[str, Any]]:
    """Train an isolated clone of parent_model using a specified acquisition/retention mechanism."""
    require(mechanism in RETENTION_MECHANISMS, f"Unknown retention mechanism: {mechanism}")
    parent_sha = model_state_digest(parent_model)
    codec = AsciiCodec()
    torch.manual_seed(seed)

    teacher = copy.deepcopy(parent_model)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    child = copy.deepcopy(parent_model)
    safe_ext = "".join(c if (c.isalnum() or c == "_") else "_" for c in extension_name)
    if not safe_ext or not safe_ext[0].isalpha():
        safe_ext = "ext_" + safe_ext
    if extension_module is not None:
        child.attach_extension(safe_ext, copy.deepcopy(extension_module))

    ext_prefix = f"extensions.{safe_ext}."
    if mechanism in ("frozen_parent_extension", "frozen_parent_distilled_ext"):
        require(extension_module is not None, f"{mechanism} requires an attached extension_module")
        for name, p in child.named_parameters():
            p.requires_grad_(name.startswith(ext_prefix))
    elif mechanism == "replay_protected_subspace":
        for name, p in child.named_parameters():
            is_lower = name.startswith(("embed.", "pos_embed.", "layers.0."))
            p.requires_grad_(not is_lower)
    else:
        for p in child.parameters():
            p.requires_grad_(True)

    fisher_masks: Dict[str, torch.Tensor] = {}
    fisher_diag: Dict[str, torch.Tensor] = {}
    parent_anchor: Dict[str, torch.Tensor] = {}
    if mechanism == "dynamic_parameter_isolation" and replay_tasks:
        fisher_masks = _estimate_fisher_freeze_masks(
            child, codec, replay_tasks, freeze_fraction=0.55, extension_prefix="extensions."
        )
    elif mechanism == "distill_credit_fisher_anchor" and replay_tasks:
        fisher_diag = _estimate_fisher_diagonal(child, codec, replay_tasks, extension_prefix="extensions.")
        # Normalize Fisher scale so quadratic penalty is well-conditioned across layers
        if fisher_diag:
            mean_f = sum(float(v.mean().item()) for v in fisher_diag.values()) / len(fisher_diag)
            norm_f = max(mean_f, 1e-8)
            fisher_diag = {k: (v / norm_f).clamp(0.0, 20.0) for k, v in fisher_diag.items()}
            parent_anchor = {
                name: p.detach().clone()
                for name, p in child.named_parameters()
                if name in fisher_diag
            }

    trainable_params = [p for p in child.parameters() if p.requires_grad]
    n_trainable = int(sum(p.numel() for p in trainable_params))
    n_frozen = int(sum(p.numel() for p in child.parameters() if not p.requires_grad))
    if fisher_masks:
        masked_frozen = int(sum(int((m == 0).sum().item()) for m in fisher_masks.values()))
        n_frozen += masked_frozen
        n_trainable = max(1, n_trainable - masked_frozen)

    opt = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)

    ordered_train = list(train_tasks)
    if mechanism == "primitive_trace_curriculum":
        ordered_train.sort(
            key=lambda t: (int(getattr(t, "complexity", 1)), len(getattr(t, "prompt", "")), getattr(t, "problem_id", ""))
        )
    ordered_replay = list(replay_tasks) if replay_tasks else list(train_tasks)

    t0 = time.perf_counter()
    tokens_processed = 0
    losses: List[float] = []
    gen = torch.Generator().manual_seed(seed)

    child.train()
    for step in range(steps):
        if mechanism == "primitive_trace_curriculum" and step < steps // 2:
            pool_t = ordered_train[: max(batch_size, len(ordered_train) // 2)]
        else:
            pool_t = ordered_train

        idx_t = torch.randint(0, len(pool_t), (batch_size,), generator=gen).tolist()
        idx_r = torch.randint(0, len(ordered_replay), (batch_size,), generator=gen).tolist()
        t_batch = [pool_t[i] for i in idx_t]
        r_batch = [ordered_replay[i] for i in idx_r]

        tx, ty = codec.collate(t_batch, max_seq_len=child.max_seq_len)
        rx, ry = codec.collate(r_batch, max_seq_len=child.max_seq_len)
        tokens_processed += int(tx.numel() + rx.numel())

        opt.zero_grad(set_to_none=True)

        if mechanism in ("gradient_conflict_projection", "replay_protected_subspace"):
            out_r = child(rx, labels=ry)
            loss_r = out_r["loss"]
            loss_r.backward()
            g_ret = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in trainable_params]

            opt.zero_grad(set_to_none=True)
            out_t = child(tx, labels=ty)
            loss_t = out_t["loss"]
            loss_t.backward()
            g_tgt = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in trainable_params]

            dot = sum(float((gt * gr).sum().item()) for gt, gr in zip(g_tgt, g_ret))
            norm_r_sq = sum(float((gr * gr).sum().item()) for gr in g_ret) + 1e-8
            proj_scale = (dot / norm_r_sq) if dot < 0.0 else 0.0

            for p, gt, gr in zip(trainable_params, g_tgt, g_ret):
                p.grad = (gt - proj_scale * gr) + gr
            step_loss = float((loss_t.detach() + loss_r.detach()).item())

        elif mechanism == "distill_credit_pcgrad":
            # Retention objective: answer-focused masked KL + replay CE + retained decision margin credit
            out_r = child(rx, labels=ry)
            with torch.no_grad():
                t_logits = teacher(rx)["logits"]
            kl_r = _answer_focused_masked_kl(
                out_r["logits"], t_logits, rx, ry, pad_id=codec.PAD_ID, temp=distill_temp, answer_weight=4.0
            )
            ret_credit = _compute_first_divergence_contrast_loss(out_r["logits"], ry)
            loss_r = out_r["loss"] + 2.5 * kl_r + 0.35 * ret_credit
            loss_r.backward()
            g_ret = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in trainable_params]

            # Target objective: target CE + first-divergence credit
            opt.zero_grad(set_to_none=True)
            out_t = child(tx, labels=ty)
            tgt_credit = _compute_first_divergence_contrast_loss(out_t["logits"], ty)
            loss_t = out_t["loss"] + credit_weight * tgt_credit
            loss_t.backward()
            g_tgt = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in trainable_params]

            # Project out ANY target gradient component conflicting with retained decision preservation
            dot = sum(float((gt * gr).sum().item()) for gt, gr in zip(g_tgt, g_ret))
            norm_r_sq = sum(float((gr * gr).sum().item()) for gr in g_ret) + 1e-8
            proj_scale = (dot / norm_r_sq) if dot < 0.0 else 0.0
            for p, gt, gr in zip(trainable_params, g_tgt, g_ret):
                p.grad = (gt - proj_scale * gr) + gr
            step_loss = float((loss_t.detach() + loss_r.detach()).item())

        elif mechanism in ("answer_focused_distill_credit", "distill_credit_fisher_anchor", "frozen_parent_distilled_ext"):
            out_t = child(tx, labels=ty)
            out_r = child(rx, labels=ry)
            with torch.no_grad():
                t_logits = teacher(rx)["logits"]
            kl_r = _answer_focused_masked_kl(
                out_r["logits"], t_logits, rx, ry, pad_id=codec.PAD_ID, temp=distill_temp, answer_weight=4.0
            )
            tgt_credit = _compute_first_divergence_contrast_loss(out_t["logits"], ty)
            ret_credit = _compute_first_divergence_contrast_loss(out_r["logits"], ry)

            kl_w = 4.0 if mechanism == "frozen_parent_distilled_ext" else 2.5
            loss = out_t["loss"] + credit_weight * tgt_credit + 0.8 * out_r["loss"] + kl_w * kl_r + 0.35 * ret_credit

            if mechanism == "distill_credit_fisher_anchor" and fisher_diag:
                ewc = loss.new_zeros(())
                for name, p in child.named_parameters():
                    if name in fisher_diag:
                        ewc = ewc + (fisher_diag[name] * (p - parent_anchor[name]).pow(2)).mean()
                loss = loss + (fisher_anchor_weight / max(len(fisher_diag), 1)) * ewc

            loss.backward()
            step_loss = float(loss.detach().item())

        elif mechanism in ("parent_output_distillation", "first_divergence_credit", "primitive_trace_curriculum"):
            out_t = child(tx, labels=ty)
            out_r = child(rx, labels=ry)
            with torch.no_grad():
                t_logits = teacher(rx)["logits"]
            s_logp = F.log_softmax(out_r["logits"] / distill_temp, dim=-1)
            t_prob = F.softmax(t_logits / distill_temp, dim=-1)
            kl = F.kl_div(s_logp, t_prob, reduction="batchmean") * (distill_temp ** 2)
            loss = out_t["loss"] + 0.5 * out_r["loss"] + distill_weight * kl
            if mechanism == "first_divergence_credit":
                credit = _compute_first_divergence_contrast_loss(out_t["logits"], ty)
                loss = loss + credit_weight * credit
            loss.backward()
            step_loss = float(loss.detach().item())

        elif mechanism == "dynamic_parameter_isolation":
            out_t = child(tx, labels=ty)
            out_r = child(rx, labels=ry)
            loss = out_t["loss"] + 0.6 * out_r["loss"]
            loss.backward()
            for name, p in child.named_parameters():
                if name in fisher_masks and p.grad is not None:
                    p.grad.mul_(fisher_masks[name])
            step_loss = float(loss.detach().item())

        else:  # full_finetune_replay or frozen_parent_extension
            out_t = child(tx, labels=ty)
            out_r = child(rx, labels=ry)
            loss = out_t["loss"] + 0.6 * out_r["loss"]
            loss.backward()
            step_loss = float(loss.detach().item())

        nn.utils.clip_grad_norm_(trainable_params, 1.0)
        opt.step()
        losses.append(round(step_loss, 5))

    require(model_state_digest(parent_model) == parent_sha, "Immutable parent mutated during retention training")
    child.eval()
    wall_s = round(time.perf_counter() - t0, 5)
    return child, {
        "mechanism": mechanism,
        "steps": steps,
        "tokens_processed": tokens_processed,
        "trainable_parameters": n_trainable,
        "frozen_parameters": n_frozen,
        "loss_history": losses,
        "final_loss": losses[-1] if losses else 0.0,
        "wall_seconds": wall_s,
        "peak_rss_bytes": process_memory_stats()["peak_rss_bytes"],
        "final_state_digest": model_state_digest(child),
        "parent_immutable_verified": True,
    }


class RetentionAndAcquisitionLab:
    """Runs matched-budget multi-seed experiments across single & combined retention mechanisms."""

    def __init__(self, *, curriculum: CurriculumEngine, evaluator: UniversalEvaluator) -> None:
        self.curriculum = curriculum
        self.evaluator = evaluator
        self.codec = AsciiCodec()

    def _evaluate_arm(
        self,
        *,
        parent_model: VincentFactoryLM,
        mechanism: str,
        train_tasks: Sequence[Any],
        replay_tasks: Sequence[Any],
        confirmation_panel: SealedEvaluationPanel,
        retention_panel: SealedEvaluationPanel,
        extension_module: Optional[nn.Module],
        architecture_role: str,
        base_acc: float,
        base_ret: float,
        seeds: Sequence[int],
        steps: int,
        lr: float,
    ) -> RetentionMechanismReceipt:
        parent_sha = model_state_digest(parent_model)
        accs, rets, oods, cfs, final_losses = [], [], [], [], []
        toks_tot, wall_tot, peak_rss = 0, 0.0, 0
        n_tr, n_fr = 0, 0
        digests: Dict[int, str] = {}
        repro_ok = False

        for idx, s in enumerate(seeds):
            trained, info = train_with_retention_mechanism(
                parent_model,
                mechanism=mechanism,
                train_tasks=train_tasks,
                replay_tasks=replay_tasks,
                extension_module=extension_module,
                steps=steps,
                lr=lr,
                seed=int(s),
            )
            if idx == 0:
                _, ra = train_with_retention_mechanism(
                    parent_model,
                    mechanism=mechanism,
                    train_tasks=train_tasks,
                    replay_tasks=replay_tasks,
                    extension_module=extension_module,
                    steps=min(2, steps),
                    lr=lr,
                    seed=int(s),
                )
                _, rb = train_with_retention_mechanism(
                    parent_model,
                    mechanism=mechanism,
                    train_tasks=train_tasks,
                    replay_tasks=replay_tasks,
                    extension_module=extension_module,
                    steps=min(2, steps),
                    lr=lr,
                    seed=int(s),
                )
                repro_ok = ra["final_state_digest"] == rb["final_state_digest"]

            rep = self.evaluator.evaluate(
                f"retlab_{mechanism}_{architecture_role}_s{s}",
                self.codec.make_predict_fn(trained),
                confirmation_panel,
                retention_panel=retention_panel,
                parent_retention_accuracy=base_ret,
                evaluate_counterfactuals=True,
                evaluate_robustness=False,
                evaluate_self_correction=False,
            )
            accs.append(float(rep.dimensions["generated_answer_accuracy"]["accuracy"]))
            rets.append(float(rep.dimensions["catastrophic_forgetting"]["retention_accuracy"]))
            oods.append(float(rep.dimensions["unseen_problem_structures"]["accuracy"]))
            cf_r = (rep.counterfactual_both_correct / rep.counterfactual_total) if rep.counterfactual_total > 0 else 0.0
            cfs.append(cf_r)
            final_losses.append(float(info["final_loss"]))
            toks_tot += int(info["tokens_processed"])
            wall_tot += float(info["wall_seconds"])
            peak_rss = max(peak_rss, int(info["peak_rss_bytes"]))
            n_tr, n_fr = int(info["trainable_parameters"]), int(info["frozen_parameters"])
            digests[int(s)] = str(info["final_state_digest"])

        mean_acc = sum(accs) / len(accs)
        std_acc = math.sqrt(sum((a - mean_acc) ** 2 for a in accs) / len(accs))
        mean_ret = sum(rets) / len(rets)
        ret_delta = mean_ret - base_ret
        gain = mean_acc - base_acc
        preserves = ret_delta >= -0.02
        return RetentionMechanismReceipt(
            mechanism=mechanism,
            seeds=tuple(int(s) for s in seeds),
            steps_per_seed=steps,
            tokens_processed=toks_tot,
            trainable_parameters=n_tr,
            frozen_parameters=n_fr,
            baseline_confirmation_accuracy=round(base_acc, 5),
            confirmation_mean_accuracy=round(mean_acc, 5),
            confirmation_std_accuracy=round(std_acc, 5),
            gain_vs_baseline=round(gain, 5),
            baseline_retention_accuracy=round(base_ret, 5),
            retention_mean_accuracy=round(mean_ret, 5),
            retention_delta=round(ret_delta, 5),
            ood_accuracy=round(sum(oods) / len(oods), 5),
            counterfactual_consistency=round(sum(cfs) / len(cfs), 5),
            mean_final_loss=round(sum(final_losses) / len(final_losses), 5),
            preserves_retention_strict=preserves,
            beats_baseline_and_preserves_retention=bool(preserves and gain >= 0.05),
            wall_seconds=round(wall_tot, 5),
            peak_rss_bytes=peak_rss,
            parent_immutable_verified=(model_state_digest(parent_model) == parent_sha),
            reproducibility_verified=repro_ok,
            architecture_role=architecture_role,
            final_state_digests=digests,
        )

    def run_comparative_study(
        self,
        *,
        parent_model: VincentFactoryLM,
        train_tasks: Sequence[Any],
        replay_tasks: Sequence[Any],
        confirmation_panel: SealedEvaluationPanel,
        retention_panel: SealedEvaluationPanel,
        extension_module: nn.Module,
        mechanisms: Sequence[str] = SINGLE_RETENTION_MECHANISMS,
        seeds: Sequence[int] = (261218, 261235),
        steps: int = 24,
        lr: float = 4.5e-3,
    ) -> Dict[str, Any]:
        self.evaluator.assert_not_in_sealed_panels(list(train_tasks) + list(replay_tasks))
        base_rep = self.evaluator.evaluate(
            "retention_lab_baseline",
            self.codec.make_predict_fn(parent_model),
            confirmation_panel,
            retention_panel=retention_panel,
            evaluate_counterfactuals=True,
            evaluate_robustness=False,
            evaluate_self_correction=False,
        )
        base_acc = float(base_rep.dimensions["generated_answer_accuracy"]["accuracy"])
        base_ret = float(base_rep.dimensions["catastrophic_forgetting"]["retention_accuracy"])

        receipts = [
            self._evaluate_arm(
                parent_model=parent_model,
                mechanism=mech,
                train_tasks=train_tasks,
                replay_tasks=replay_tasks,
                confirmation_panel=confirmation_panel,
                retention_panel=retention_panel,
                extension_module=None if mech == "full_finetune_replay" else extension_module,
                architecture_role="unexpanded_control" if mech == "full_finetune_replay" else "invented_extension",
                base_acc=base_acc,
                base_ret=base_ret,
                seeds=seeds,
                steps=steps,
                lr=lr,
            )
            for mech in mechanisms
        ]
        ranked = sorted(
            receipts,
            key=lambda r: (1 if r.preserves_retention_strict else 0, r.confirmation_mean_accuracy, r.retention_delta),
            reverse=True,
        )
        return {
            "confirmation_panel_digest": confirmation_panel.sealed_digest,
            "retention_panel_digest": retention_panel.sealed_digest,
            "baseline_confirmation_accuracy": round(base_acc, 5),
            "baseline_retention_accuracy": round(base_ret, 5),
            "matched_steps_per_seed": steps,
            "matched_seeds": list(seeds),
            "best_retention_preserving_mechanism": ranked[0].mechanism if ranked else None,
            "any_mechanism_solves_retention_and_acquires": any(r.beats_baseline_and_preserves_retention for r in receipts),
            "results": [r.to_dict() for r in receipts],
        }

    def run_combined_retention_credit_study(
        self,
        *,
        parent_model: VincentFactoryLM,
        train_tasks: Sequence[Any],
        replay_tasks: Sequence[Any],
        confirmation_panel: SealedEvaluationPanel,
        retention_panel: SealedEvaluationPanel,
        extension_module: nn.Module,
        seeds: Sequence[int] = (261218, 261235),
        steps: int = 24,
        lr: float = 4.0e-3,
    ) -> Dict[str, Any]:
        """Follow-up study combining parent_output_distillation + first_divergence_credit under matched controls.

        Does NOT repeat the archived 8-mechanism sweep; directly compares the 4 new
        combined mechanisms against matched single-mechanism controls, unexpanded
        conventional control, AND a parameter-matched residual control under the
        exact same unchanged strict retention gate (`retention_delta >= -0.02`).
        """
        self.evaluator.assert_not_in_sealed_panels(list(train_tasks) + list(replay_tasks))
        base_rep = self.evaluator.evaluate(
            "combined_study_baseline",
            self.codec.make_predict_fn(parent_model),
            confirmation_panel,
            retention_panel=retention_panel,
            evaluate_counterfactuals=True,
            evaluate_robustness=False,
            evaluate_self_correction=False,
        )
        base_acc = float(base_rep.dimensions["generated_answer_accuracy"]["accuracy"])
        base_ret = float(base_rep.dimensions["catastrophic_forgetting"]["retention_accuracy"])

        ext_params = int(sum(p.numel() for p in extension_module.parameters()))
        matched_rank = max(4, int(round(ext_params / max(2 * int(parent_model.d_model), 1))))
        matched_ctrl_mod = MatchedResidualControl(d_model=int(parent_model.d_model), rank=matched_rank)

        arms: List[Tuple[str, Optional[nn.Module], str]] = [
            # Matched controls
            ("full_finetune_replay", None, "unexpanded_conventional_control"),
            ("parent_output_distillation", extension_module, "single_mechanism_control"),
            ("first_divergence_credit", extension_module, "single_mechanism_control"),
            # 4 new combined mechanisms
            ("answer_focused_distill_credit", extension_module, "invented_extension"),
            ("distill_credit_pcgrad", extension_module, "invented_extension"),
            ("distill_credit_fisher_anchor", extension_module, "invented_extension"),
            ("frozen_parent_distilled_ext", extension_module, "invented_extension"),
            # Parameter-matched residual control under the exact same combined objective
            ("answer_focused_distill_credit", matched_ctrl_mod, "parameter_matched_residual_control"),
        ]

        receipts = [
            self._evaluate_arm(
                parent_model=parent_model,
                mechanism=mech,
                train_tasks=train_tasks,
                replay_tasks=replay_tasks,
                confirmation_panel=confirmation_panel,
                retention_panel=retention_panel,
                extension_module=mod,
                architecture_role=role,
                base_acc=base_acc,
                base_ret=base_ret,
                seeds=seeds,
                steps=steps,
                lr=lr,
            )
            for mech, mod, role in arms
        ]

        qualifying = [r for r in receipts if r.beats_baseline_and_preserves_retention]
        ranked = sorted(
            receipts,
            key=lambda r: (1 if r.preserves_retention_strict else 0, r.confirmation_mean_accuracy, r.retention_delta),
            reverse=True,
        )
        # Prefer a non-frozen-only mechanism as default orchestrator objective so unexpanded controls can share it
        best_general = next(
            (r.mechanism for r in ranked if r.mechanism != "frozen_parent_distilled_ext"),
            "answer_focused_distill_credit",
        )
        return {
            "study_id": "combined_distillation_credit_followup_v1",
            "prior_archived_study_run_id": 50239783251,
            "strict_retention_gate": "retention_delta >= -0.02 (unchanged)",
            "confirmation_panel_digest": confirmation_panel.sealed_digest,
            "retention_panel_digest": retention_panel.sealed_digest,
            "baseline_confirmation_accuracy": round(base_acc, 5),
            "baseline_retention_accuracy": round(base_ret, 5),
            "matched_steps_per_seed": steps,
            "matched_seeds": list(seeds),
            "qualifying_arms_count": len(qualifying),
            "qualifying_arms": [f"{r.mechanism} ({r.architecture_role})" for r in qualifying],
            "best_overall_arm": f"{ranked[0].mechanism} ({ranked[0].architecture_role})" if ranked else None,
            "best_general_mechanism_for_cycles": best_general,
            "any_mechanism_solves_retention_and_acquires": len(qualifying) > 0,
            "results": [r.to_dict() for r in receipts],
        }
