"""Native Dual-Rate Anchor + Antithetic Zero-Init Adapter for First-Divergence Decision Credit.

Unifies Phase 1/2 native decision-credit (`vincent/neural_fusion/decision_credit.py`)
with Phase 3's retention-preserving Dual-Rate Anchor and Antithetic Zero-Init
mechanism on branch `research/vincent-integrated-intelligence`:
  - `NativeAntitheticExtension`: guarantees exact bitwise step-0 parity with parent
    while providing immediate non-zero step-0 gradients through inner layers.
  - `dual_rate_credit_step`: separates backbone vs extension learning rates, applies
    L2 backbone anchor regularization against the immutable step-0 snapshot, and
    evaluates identical matched `conventional` / `paired` / `shuffled` credit arms.

Developmental public-fixture contract only; zero private corpus/acceptance access,
zero automatic promotion, immutable parent preserved.
"""
from __future__ import annotations

import copy
import math
from typing import Any, Dict, List, Sequence, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from .decision_credit import DecisionPlan, credit_loss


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


def dual_rate_anchor_credit_loss(
    model: nn.Module,
    ids: torch.Tensor,
    labels: torch.Tensor,
    plan: DecisionPlan,
    arm: str,
    *,
    anchor_map: Dict[str, torch.Tensor],
    anchor_weight: float = 0.04,
    memory_enabled: bool = False,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Compute matched first-divergence decision-credit loss plus backbone L2 anchor penalty."""
    base_loss, rec = credit_loss(model, ids, labels, plan, arm, memory_enabled=memory_enabled)
    anc = base_loss.new_zeros(())
    if anchor_weight > 0.0 and anchor_map:
        for name, p in model.named_parameters():
            if name in anchor_map:
                anc = anc + (p - anchor_map[name]).pow(2).mean()
        total_loss = base_loss + float(anchor_weight) * anc
    else:
        total_loss = base_loss
    if not bool(torch.isfinite(total_loss).item()):
        raise ValueError("Non-finite dual-rate anchor credit loss")
    return total_loss, {**rec, "anchor_penalty": anc.detach(), "total_loss": total_loss.detach()}
