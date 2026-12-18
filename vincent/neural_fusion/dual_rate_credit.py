"""Native Dual-Rate Anchor + Antithetic Zero-Init + Replay-KL Adapter for First-Divergence Decision Credit.

Unifies Phase 1/2 native decision-credit (`vincent/neural_fusion/decision_credit.py`)
with Phase 3's retention-preserving Dual-Rate Anchor, Fisher weighting, frozen-teacher
answer-focused KL guard, and Antithetic Zero-Init mechanism on branch
`research/vincent-integrated-intelligence`:
  - `NativeAntitheticExtension`: guarantees exact bitwise step-0 parity with parent
    while providing immediate non-zero step-0 gradients through inner layers.
  - `build_dual_rate_param_groups`: separates backbone vs extension learning rates
    and captures immutable step-0 backbone anchors.
  - `dual_rate_anchor_credit_loss`: matched `conventional` / `paired` / `shuffled`
    credit arms plus L2 (or Fisher-weighted) backbone anchor penalty.
  - `dual_rate_retention_credit_loss`: full unified native objective combining
    matched decision-credit + frozen-teacher answer-focused replay KL + replay CE +
    L2/Fisher backbone anchor penalty.

Developmental public-fixture contract only; zero private corpus/acceptance access,
zero automatic promotion, immutable parent preserved.
"""
from __future__ import annotations

import copy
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
    memory_enabled: bool = False,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Unified native objective: matched credit + answer-focused replay KL + L2/Fisher backbone anchor."""
    if anchor_weight < 0.0:
        raise ValueError("anchor_weight must be non-negative")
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
    total_loss = ret_loss + float(anchor_weight) * anc if anchor_weight > 0.0 else ret_loss
    if not bool(torch.isfinite(total_loss).item()):
        raise ValueError("Non-finite dual-rate retention credit loss")
    return total_loss, {**rec, "anchor_penalty": anc.detach(), "total_loss": total_loss.detach()}
