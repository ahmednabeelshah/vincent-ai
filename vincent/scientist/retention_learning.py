"""Section 4: Intelligence Acquisition & Retention Laboratory (`RetentionAndAcquisitionLab`).

Directly investigates and solves the Phase 1/2 retention degradation (75% -> 50%)
by experimentally comparing genuinely distinct neural learning mechanisms under
STRICTLY MATCHED step budgets, token budgets, seeds, and fresh confirmation + retention panels:

  1. `full_finetune_replay`          — Conventional full-network AdamW + replay (baseline control)
  2. `frozen_parent_extension`       — Freeze 100% of parent weights; train ONLY zero-init invented extension
  3. `parent_output_distillation`    — Frozen parent teacher KL-divergence distillation on replay + target CE
  4. `gradient_conflict_projection`  — Orthogonal gradient projection (PCGrad) removing conflicting target grads
  5. `dynamic_parameter_isolation`   — Diagonal Fisher/EWC importance mask freezing top-K% retention parameters
  6. `replay_protected_subspace`     — Freeze lower backbone; upper pathway + extension with orthogonal replay projection
  7. `first_divergence_credit`       — First-divergence answer-token contrast credit + parent-output distillation
  8. `primitive_trace_curriculum`    — Primitive-first -> compositional staged curriculum + parent-output distillation

Measures generated-answer correctness, OOD/compositional generalization, counterfactual
consistency, retention accuracy & delta, tokens processed, wall time, and peak RSS.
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
    EvaluationReport,
    SealedEvaluationPanel,
    UniversalEvaluator,
    VincentFactoryLM,
    model_state_digest,
)
from vincent.factory.orchestrator import ByteTaskCodec

from .contracts import process_memory_stats, require, stable_digest

RETENTION_MECHANISMS: Tuple[str, ...] = (
    "full_finetune_replay",
    "frozen_parent_extension",
    "parent_output_distillation",
    "gradient_conflict_projection",
    "dynamic_parameter_isolation",
    "replay_protected_subspace",
    "first_divergence_credit",
    "primitive_trace_curriculum",
)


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
    preserves_retention_strict: bool  # retention_delta >= -0.02
    beats_baseline_and_preserves_retention: bool
    wall_seconds: float
    peak_rss_bytes: int
    parent_immutable_verified: bool
    reproducibility_verified: bool
    final_state_digests: Dict[int, str] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _compute_first_divergence_contrast_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    """First-divergence answer-token contrast loss aligned with native decision_credit.

    Focuses additional margin credit on the exact first supervised answer token
    (where generated answer diverges from competing candidate classes) against
    the hardest non-target token in the batch's answer vocabulary.
    """
    bsz, seqlen, vocab = logits.shape
    margins: List[torch.Tensor] = []
    # Collect answer targets at first supervised position per row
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
    # Pair each row against a distinct answer target in the batch (matched non-self foil)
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


def _estimate_fisher_freeze_masks(
    model: VincentFactoryLM,
    codec: ByteTaskCodec,
    replay_tasks: Sequence[Any],
    *,
    freeze_fraction: float = 0.55,
    extension_prefix: str = "extensions.",
) -> Dict[str, torch.Tensor]:
    """Compute diagonal Fisher importance on replay tasks and freeze top-K% parent weights."""
    model.eval()
    model.zero_grad(set_to_none=True)
    sample = list(replay_tasks[: min(16, len(replay_tasks))])
    bx, by = codec.collate(sample, max_seq_len=model.max_seq_len)
    loss = model(bx, labels=by)["loss"]
    loss.backward()

    parent_scores: List[torch.Tensor] = []
    fisher: Dict[str, torch.Tensor] = {}
    for name, p in model.named_parameters():
        if name.startswith(extension_prefix) or p.grad is None:
            continue
        sq = p.grad.detach().pow(2)
        fisher[name] = sq
        parent_scores.append(sq.reshape(-1))

    masks: Dict[str, torch.Tensor] = {}
    if parent_scores:
        all_s = torch.cat(parent_scores)
        q = max(0.0, min(0.95, 1.0 - float(freeze_fraction)))
        thresh = float(torch.quantile(all_s, q).item())
        for name, sq in fisher.items():
            # 1.0 = trainable (low retention importance), 0.0 = frozen (high retention importance)
            masks[name] = (sq <= thresh).to(dtype=sq.dtype)
    model.zero_grad(set_to_none=True)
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
) -> Tuple[VincentFactoryLM, Dict[str, Any]]:
    """Train an isolated clone of parent_model using a specified acquisition/retention mechanism.

    Guarantees immutable parent checkpoint and returns full step/token/param accounting.
    """
    require(mechanism in RETENTION_MECHANISMS, f"Unknown retention mechanism: {mechanism}")
    parent_sha = model_state_digest(parent_model)
    codec = ByteTaskCodec()
    torch.manual_seed(seed)

    # Frozen teacher copy for distillation / anchor reference (never modified)
    teacher = copy.deepcopy(parent_model)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    child = copy.deepcopy(parent_model)
    if extension_module is not None:
        child.attach_extension(extension_name, copy.deepcopy(extension_module))

    # Configure parameter trainability per mechanism
    ext_prefix = f"extensions.{extension_name}."
    if mechanism == "frozen_parent_extension":
        require(extension_module is not None, "frozen_parent_extension requires an attached extension_module")
        for name, p in child.named_parameters():
            p.requires_grad_(name.startswith(ext_prefix))
    elif mechanism == "replay_protected_subspace":
        # Freeze embeddings & first transformer block; allow upper block, norm, head, and extension
        for name, p in child.named_parameters():
            is_lower = name.startswith("token_emb.") or name.startswith("pos_emb.") or name.startswith("blocks.0.")
            p.requires_grad_(not is_lower)
    else:
        for p in child.parameters():
            p.requires_grad_(True)

    # Dynamic parameter isolation computes diagonal Fisher masks on replay tasks
    fisher_masks: Dict[str, torch.Tensor] = {}
    if mechanism == "dynamic_parameter_isolation" and replay_tasks:
        fisher_masks = _estimate_fisher_freeze_masks(child, codec, replay_tasks, freeze_fraction=0.55, extension_prefix="extensions.")

    trainable_params = [p for p in child.parameters() if p.requires_grad]
    n_trainable = int(sum(p.numel() for p in trainable_params))
    n_frozen = int(sum(p.numel() for p in child.parameters() if not p.requires_grad))
    if fisher_masks:
        masked_frozen = int(sum(int((m == 0).sum().item()) for m in fisher_masks.values()))
        n_frozen += masked_frozen
        n_trainable = max(1, n_trainable - masked_frozen)

    opt = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)

    # Primitive-trace curriculum sorts shorter/simpler primitive tasks first, then compositional
    ordered_train = list(train_tasks)
    if mechanism == "primitive_trace_curriculum":
        ordered_train.sort(key=lambda t: (int(getattr(t, "complexity", 1)), len(getattr(t, "prompt", "")), getattr(t, "task_id", "")))
    ordered_replay = list(replay_tasks) if replay_tasks else list(train_tasks)

    t0 = time.perf_counter()
    tokens_processed = 0
    losses: List[float] = []
    gen = torch.Generator().manual_seed(seed)

    child.train()
    for step in range(steps):
        # Deterministic minibatch sampling (curriculum stages early steps onto simpler half)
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
            # True PCGrad: compute target gradient and replay gradient separately, project conflicts
            out_r = child(rx, labels=ry)
            loss_r = out_r["loss"]
            loss_r.backward()
            g_ret = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in trainable_params]

            opt.zero_grad(set_to_none=True)
            out_t = child(tx, labels=ty)
            loss_t = out_t["loss"]
            loss_t.backward()
            g_tgt = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in trainable_params]

            # Global dot product across trainable parameter space
            dot = sum(float((gt * gr).sum().item()) for gt, gr in zip(g_tgt, g_ret))
            norm_r_sq = sum(float((gr * gr).sum().item()) for gr in g_ret) + 1e-8
            proj_scale = (dot / norm_r_sq) if dot < 0.0 else 0.0

            for p, gt, gr in zip(trainable_params, g_tgt, g_ret):
                projected_gt = gt - proj_scale * gr
                p.grad = projected_gt + gr
            step_loss = float((loss_t.detach() + loss_r.detach()).item())

        elif mechanism in ("parent_output_distillation", "first_divergence_credit", "primitive_trace_curriculum"):
            out_t = child(tx, labels=ty)
            out_r = child(rx, labels=ry)
            with torch.no_grad():
                t_logits = teacher(rx)["logits"]
            # KL divergence preserving parent output distribution on retained inputs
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
            # Zero out gradients on Fisher-protected retention parameters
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
    """Runs matched-budget multi-seed experiments across all 8 acquisition/retention mechanisms."""

    def __init__(self, *, curriculum: CurriculumEngine, evaluator: UniversalEvaluator) -> None:
        self.curriculum = curriculum
        self.evaluator = evaluator
        self.codec = ByteTaskCodec()

    def run_comparative_study(
        self,
        *,
        parent_model: VincentFactoryLM,
        train_tasks: Sequence[Any],
        replay_tasks: Sequence[Any],
        confirmation_panel: SealedEvaluationPanel,
        retention_panel: SealedEvaluationPanel,
        extension_module: nn.Module,
        mechanisms: Sequence[str] = RETENTION_MECHANISMS,
        seeds: Sequence[int] = (261218, 261235),
        steps: int = 24,
        lr: float = 4.5e-3,
    ) -> Dict[str, Any]:
        """Execute matched-budget comparison and identify which mechanisms solve retention loss."""
        parent_sha = model_state_digest(parent_model)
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

        receipts: List[RetentionMechanismReceipt] = []
        for mech in mechanisms:
            accs, rets, oods, cfs, final_losses = [], [], [], [], []
            toks_tot, wall_tot, peak_rss = 0, 0.0, 0
            n_tr, n_fr = 0, 0
            digests: Dict[int, str] = {}
            repro_ok = False

            for idx, s in enumerate(seeds):
                ext = extension_module if mech != "full_finetune_replay" else None
                trained, info = train_with_retention_mechanism(
                    parent_model,
                    mechanism=mech,
                    train_tasks=train_tasks,
                    replay_tasks=replay_tasks,
                    extension_module=ext,
                    steps=steps,
                    lr=lr,
                    seed=int(s),
                )
                if idx == 0:
                    # 2-step bit-exact reproducibility verification
                    _, ra = train_with_retention_mechanism(
                        parent_model,
                        mechanism=mech,
                        train_tasks=train_tasks,
                        replay_tasks=replay_tasks,
                        extension_module=ext,
                        steps=min(2, steps),
                        lr=lr,
                        seed=int(s),
                    )
                    _, rb = train_with_retention_mechanism(
                        parent_model,
                        mechanism=mech,
                        train_tasks=train_tasks,
                        replay_tasks=replay_tasks,
                        extension_module=ext,
                        steps=min(2, steps),
                        lr=lr,
                        seed=int(s),
                    )
                    repro_ok = ra["final_state_digest"] == rb["final_state_digest"]

                rep = self.evaluator.evaluate(
                    f"retlab_{mech}_s{s}",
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
            receipts.append(
                RetentionMechanismReceipt(
                    mechanism=mech,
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
                    final_state_digests=digests,
                )
            )

        # Rank by strict retention preservation first, then confirmation accuracy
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
