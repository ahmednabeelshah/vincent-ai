"""Antithetic Zero-Init Function-Preserving Expansion Primitives for Vincent Intelligence Factory.

Eliminates the standard zero-init step-0 gradient dead zone (`out_proj = 0` -> zero
step-0 gradients into inner layers) while preserving exact bitwise step-0 parent
equivalence (`max_abs_logit_diff == 0.0`):

    out(h) = h + (W_act @ SiLU(D_act @ h) - W_ref @ SiLU(D_ref @ h))

where `(W_ref, D_ref)` is a frozen step-0 snapshot of `(W_act, D_act)` with non-zero
`W_act` initialization.
"""
from __future__ import annotations

import copy
import math
from typing import Any, Dict

import torch
from torch import nn
from torch.nn import functional as F

from .contracts import require


class AntitheticResidualBranch(nn.Module):
    """Function-preserving residual branch with immediate non-zero step-0 inner gradients."""

    IS_TRAINABLE_NEURAL: bool = True
    MECHANISM_KIND: str = "antithetic_residual_branch"

    def __init__(self, d_model: int, rank: int = 16, *, init_std: float = 0.08, seed: int = 261218) -> None:
        super().__init__()
        require(isinstance(d_model, int) and d_model > 0, "d_model must be positive")
        require(isinstance(rank, int) and rank > 0, "rank must be positive")
        self.d_model = int(d_model)
        self.rank = int(rank)

        gen = torch.Generator().manual_seed(seed)
        self.down = nn.Linear(self.d_model, self.rank, bias=False)
        self.up = nn.Linear(self.rank, self.d_model, bias=False)
        with torch.no_grad():
            self.down.weight.copy_(torch.randn(self.down.weight.shape, generator=gen) / math.sqrt(self.d_model))
            self.up.weight.copy_(torch.randn(self.up.weight.shape, generator=gen) * (init_std / math.sqrt(self.rank)))

        self.ref_down = copy.deepcopy(self.down)
        self.ref_up = copy.deepcopy(self.up)
        self.ref_down._vincent_permanent_reference = True
        self.ref_up._vincent_permanent_reference = True
        for p in (*self.ref_down.parameters(), *self.ref_up.parameters()):
            p.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        act = self.up(F.silu(self.down(x)))
        with torch.no_grad():
            ref = self.ref_up(F.silu(self.ref_down(x)))
        return x + (act - ref)

    def verify_step0_and_gradients(self) -> Dict[str, Any]:
        torch.manual_seed(261218)
        x = torch.randn(2, 6, self.d_model, requires_grad=True)
        self.zero_grad(set_to_none=True)
        out = self.forward(x)
        diff = float((out.detach() - x.detach()).abs().max().item())
        (out - torch.randn_like(out)).pow(2).mean().backward()
        return {
            "step0_max_abs_diff": diff,
            "exact_step0_preserved": diff == 0.0,
            "down_grad_nonzero": float(self.down.weight.grad.abs().sum().item()) > 0.0,
            "up_grad_nonzero": float(self.up.weight.grad.abs().sum().item()) > 0.0,
            "ref_frozen": self.ref_down.weight.grad is None and self.ref_up.weight.grad is None,
        }
