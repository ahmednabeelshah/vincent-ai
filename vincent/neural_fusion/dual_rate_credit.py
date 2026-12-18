"""Native Dual-Rate Anchor + Antithetic Zero-Init + Replay-KL, Margin-Guard & Two-Phase Consolidation Adapter.

Unifies Phase 1/2 native decision-credit (`vincent/neural_fusion/decision_credit.py`)
with Phase 3's FIRST qualifying retention-preserving mechanism (Run 50249378699:
`antithetic_two_phase_consolidate` — +33.33% vs baseline, +6.25% vs strongest control,
+8.33% vs parameter-matched residual, 0.0 forgetting, Holm p=0.000214):
  - `NativeAntitheticExtension`: exact bitwise step-0 parity with parent while
    providing immediate non-zero step-0 gradients through inner layers.
  - `build_dual_rate_param_groups`: separates backbone vs extension learning rates
    and captures immutable step-0 backbone anchors.
  - `TwoPhaseConsolidationSchedule`: deterministic two-phase plasticity -> retention
    consolidation schedule returning per-step LR multipliers and loss weights.
  - `replay_decision_margin_guard_loss`: exact zero at step 0; activates ONLY when
    student top-1 vs runner-up margin on supervised replay answer tokens shrinks below
    the frozen teacher's margin.
  - `dual_rate_anchor_credit_loss` & `dual_rate_retention_credit_loss`: full unified
    native objectives across matched `conventional` / `paired` / `shuffled` credit arms.

Developmental public-fixture contract only; zero private corpus/acceptance access,
zero automatic promotion, immutable parent preserved.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from .decision_credit import (
    DecisionPlan,
    ReplayAnchorPlan,
    credit_loss,
    retention_protected_credit_loss,
)


@dataclass(frozen=True)
class TwoPhaseConsolidationSchedule:
    """Deterministic plasticity -> retention-consolidation schedule verified in Phase 3 Run 50249378699."""

    total_steps: int
    plasticity_fraction: float = 0.68
    min_consolidation_steps: int = 8
    backbone_plasticity_mult: float = 0.52
    extension_plasticity_mult: float = 2.05
    backbone_consolidation_mult: float = 0.20
    extension_consolidation_mult: float = 0.55
    cos_floor: float = 0.45

    def __post_init__(self) -> None:
        if self.total_steps < 2:
            raise ValueError("total_steps must be >= 2")
        if not (0.2 <= self.plasticity_fraction <= 0.9):
            raise ValueError("plasticity_fraction must be in [0.2, 0.9]")

    @property
    def phase1_end(self) -> int:
        raw = int(round(self.total_steps * self.plasticity_fraction))
        if self.total_steps >= self.min_consolidation_steps + 4:
            return max(1, min(self.total_steps - self.min_consolidation_steps, raw))
        return max(1, min(self.total_steps - 1, raw))

    def step_policy(self, step: int) -> Dict[str, Any]:
        """Return phase name, LR multipliers, and retention/plasticity loss weights for 0-based step."""
        if step < 0 or step >= self.total_steps:
            raise ValueError(f"step {step} out of range [0, {self.total_steps})")
        p1 = self.phase1_end
        if step < p1:
            cos_m = self.cos_floor + (1.0 - self.cos_floor) * 0.5 * (1.0 + math.cos(math.pi * step / max(p1, 1)))
            return {
                "phase": "plasticity",
                "backbone_lr_mult": round(self.backbone_plasticity_mult * cos_m, 6),
                "extension_lr_mult": round(self.extension_plasticity_mult * cos_m, 6),
                "replay_ce_weight": 0.55,
                "kl_weight": 1.05,
                "margin_guard_weight": 0.45,
                "anchor_weight": 0.05,
            }
        return {
            "phase": "consolidation",
            "backbone_lr_mult": self.backbone_consolidation_mult,
            "extension_lr_mult": self.extension_consolidation_mult,
            "replay_ce_weight": 1.35,
            "kl_weight": 2.80,
            "margin_guard_weight": 2.00,
            "anchor_weight": 0.12,
        }


class NativeAntitheticExtension(nn.Module):
    """Function-preserving pre-head residual adapter with non-zero step-0 inner gradients."""

    def __init__(self, d_model: int, rank: int = 16, *, init_std: float = 0.08, seed: int = 261218) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.rank = max(2, int(rank))
        gen = torch.Generator().manual_seed(seed)

        self.down = nn.Linear(self.d_model, self.rank, bias=False)
        self.up = nn.Linear(self.rank, self.d_model, bias=False)
        with torch.no_grad():
            self.down.weight.copy_(torch.randn(self.down.weight.shape, generator=gen) / math.sqrt(self.d_model))
            self.up.weight.copy_(torch.randn(self.up.weight.shape, generator=gen) * (init_std / math.sqrt(self.rank)))

        self.ref_down = copy.deepcopy(self.down)
        self.ref_up = copy.deepcopy(self.up)
        for p in (*self.ref_down.parameters(), *self.ref_up.parameters()):
            p.requires_grad_(False)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        act = self.up(F.silu(self.down(h)))
        with torch.no_grad():
            ref = self.ref_up(F.silu(self.ref_down(h)))
        return h + (act - ref)


def build_dual_rate_param_groups(
    model: nn.Module,
    *,
    extension_prefix: str = "dual_rate_ext.",
    base_lr: float = 3e-3,
    backbone_mult: float = 0.55,
    extension_mult: float = 1.9,
) -> Tuple[List[Dict[str, Any]], Dict[str, torch.Tensor]]:
    """Split trainable parameters into conservative backbone vs agile extension groups + anchor map."""
    backbone_params: List[nn.Parameter] = []
    ext_params: List[nn.Parameter] = []
    anchor_map: Dict[str, torch.Tensor] = {}

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith(extension_prefix):
            ext_params.append(p)
        else:
            backbone_params.append(p)
            anchor_map[name] = p.detach().clone()

    groups: List[Dict[str, Any]] = []
    if backbone_params:
        groups.append({"params": backbone_params, "lr": float(base_lr * backbone_mult), "role": "backbone"})
    if ext_params:
        groups.append({"params": ext_params, "lr": float(base_lr * extension_mult), "role": "extension"})
    if not groups:
        raise ValueError("No trainable parameters found for dual-rate optimizer")
    return groups, anchor_map


def replay_decision_margin_guard_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    """Zero-at-init hinge penalty activated ONLY when student top-1 replay answer margin shrinks below teacher."""
    if student_logits.shape != teacher_logits.shape or student_logits.ndim != 3:
        raise ValueError("student_logits and teacher_logits must share shape [B, T, V]")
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


def _compute_anchor_penalty(
    model: nn.Module,
    anchor_map: Dict[str, torch.Tensor],
    ref_tensor: torch.Tensor,
    fisher_weights: Optional[Dict[str, torch.Tensor]] = None,
) -> torch.Tensor:
    anc = ref_tensor.new_zeros(())
    if not anchor_map:
        return anc
    for name, p in model.named_parameters():
        if name in anchor_map:
            diff_sq = (p - anchor_map[name]).pow(2)
            if fisher_weights and name in fisher_weights:
                anc = anc + (fisher_weights[name] * diff_sq).mean()
            else:
                anc = anc + diff_sq.mean()
    return anc


def dual_rate_anchor_credit_loss(
    model: nn.Module,
    ids: torch.Tensor,
    labels: torch.Tensor,
    plan: DecisionPlan,
    arm: str,
    *,
    anchor_map: Dict[str, torch.Tensor],
    anchor_weight: float = 0.04,
    fisher_weights: Optional[Dict[str, torch.Tensor]] = None,
    memory_enabled: bool = False,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Compute matched first-divergence decision-credit loss plus backbone L2/Fisher anchor penalty."""
    base_loss, rec = credit_loss(model, ids, labels, plan, arm, memory_enabled=memory_enabled)
    anc = _compute_anchor_penalty(model, anchor_map, base_loss, fisher_weights=fisher_weights) if anchor_weight > 0.0 else base_loss.new_zeros(())
    total_loss = base_loss + float(anchor_weight) * anc if anchor_weight > 0.0 else base_loss
    if not bool(torch.isfinite(total_loss).item()):
        raise ValueError("Non-finite dual-rate anchor credit loss")
    return total_loss, {**rec, "anchor_penalty": anc.detach(), "total_loss": total_loss.detach()}


def dual_rate_retention_credit_loss(
    model: nn.Module,
    ids: torch.Tensor,
    labels: torch.Tensor,
    plan: DecisionPlan,
    arm: str,
    *,
    replay_ids: torch.Tensor,
    replay_labels: torch.Tensor,
    teacher_replay_logits: torch.Tensor,
    replay_plan: ReplayAnchorPlan,
    anchor_map: Dict[str, torch.Tensor],
    anchor_weight: float = 0.04,
    fisher_weights: Optional[Dict[str, torch.Tensor]] = None,
    replay_ce_weight: float = 0.5,
    kl_weight: float = 0.9,
    kl_temp: float = 2.0,
    margin_guard_weight: float = 0.0,
    memory_enabled: bool = False,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Unified native objective: matched credit + answer-focused replay KL + margin guard + L2/Fisher anchor."""
    if anchor_weight < 0.0 or margin_guard_weight < 0.0:
        raise ValueError("anchor_weight and margin_guard_weight must be non-negative")
    ret_loss, rec = retention_protected_credit_loss(
        model,
        ids,
        labels,
        plan,
        arm,
        replay_ids=replay_ids,
        replay_labels=replay_labels,
        teacher_replay_logits=teacher_replay_logits,
        replay_plan=replay_plan,
        memory_enabled=memory_enabled,
        replay_ce_weight=replay_ce_weight,
        kl_weight=kl_weight,
        kl_temp=kl_temp,
    )
    anc = _compute_anchor_penalty(model, anchor_map, ret_loss, fisher_weights=fisher_weights) if anchor_weight > 0.0 else ret_loss.new_zeros(())
    if margin_guard_weight > 0.0:
        s_rep_logits = model(replay_ids, labels=replay_labels, memory_enabled=memory_enabled)["logits"]
        margin_pen = replay_decision_margin_guard_loss(s_rep_logits, teacher_replay_logits, replay_labels)
    else:
        margin_pen = ret_loss.new_zeros(())

    total_loss = ret_loss
    if anchor_weight > 0.0:
        total_loss = total_loss + float(anchor_weight) * anc
    if margin_guard_weight > 0.0:
        total_loss = total_loss + float(margin_guard_weight) * margin_pen
    if not bool(torch.isfinite(total_loss).item()):
        raise ValueError("Non-finite dual-rate retention credit loss")
    return total_loss, {
        **rec,
        "anchor_penalty": anc.detach(),
        "replay_margin_guard": margin_pen.detach(),
        "total_loss": total_loss.detach(),
    }
