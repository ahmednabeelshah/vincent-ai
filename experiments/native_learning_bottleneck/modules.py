"""Targeted, reversible, parameter-matched adapters and gradient-combination operators.

All adapters wrap immutable parent parameters without mutating original buffers
(including frozen INT8 weight_q/weight_scale tensors) and support exact fold()
verification where applicable.
"""
from __future__ import annotations

import copy
import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from vincent.neural_fusion.expanded_fusion import PeerBlockBank


class LowRankLinear(nn.Module):
    """Zero-init leaf low-rank delta W + (B @ A) [@ P_null] around an immutable nn.Linear."""

    def __init__(
        self,
        base: nn.Linear,
        rank: int,
        seed: int = 0,
        *,
        input_projector: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError(f"Expected nn.Linear, got {type(base)}")
        if rank <= 0 or rank > min(base.in_features, base.out_features):
            raise ValueError(f"Invalid rank {rank} for {(base.out_features, base.in_features)}")
        self.base = base
        self.base.requires_grad_(False)
        self.rank = rank
        gen = torch.Generator().manual_seed(seed)
        scale = 1.0 / math.sqrt(base.in_features)
        a_init = torch.randn((rank, base.in_features), generator=gen, dtype=base.weight.dtype) * scale
        if input_projector is not None:
            proj = input_projector.detach().to(dtype=base.weight.dtype, device=base.weight.device)
            a_init = a_init @ proj
            self.register_buffer("input_projector", proj)
        else:
            self.input_projector = None
        self.A = nn.Parameter(a_init)
        self.B = nn.Parameter(torch.zeros((base.out_features, rank), dtype=base.weight.dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x @ self.input_projector if self.input_projector is not None else x
        delta = F.linear(F.linear(h, self.A), self.B)
        return self.base(x) + delta

    @torch.no_grad()
    def fold(self) -> nn.Linear:
        folded = nn.Linear(
            self.base.in_features,
            self.base.out_features,
            bias=self.base.bias is not None,
            device=self.base.weight.device,
            dtype=self.base.weight.dtype,
        )
        delta_w = self.B @ self.A
        if self.input_projector is not None:
            delta_w = delta_w @ self.input_projector
        folded.weight.copy_(self.base.weight + delta_w)
        if self.base.bias is not None:
            folded.bias.copy_(self.base.bias)
        return folded


class DeltaRMSNorm(nn.Module):
    """Reversible additive delta on an immutable RMSNorm weight (exact no-op at init)."""

    def __init__(self, base: nn.Module) -> None:
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        self.delta = nn.Parameter(torch.zeros_like(base.weight))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.base.eps)
        return x * rms * (self.base.weight + self.delta)

    @torch.no_grad()
    def fold(self) -> nn.Module:
        folded = copy.deepcopy(self.base)
        folded.weight.copy_(self.base.weight + self.delta)
        return folded


class AdaptivePeerBlockBank(PeerBlockBank):
    """Extends the real PeerBlockBank with bounded vs unbounded & sparse top-1 routing.

    Reuses PeerBlockBank.attach_weight_controller geometry ((num_blocks, d_model))
    so parameter counts are identical across all adaptive weighting arms.
    """

    VALID_MODES = ("static_orig", "contextual_orig", "contextual_unbounded", "contextual_sparse_top1")

    def __init__(self, base: nn.Module, blocks: Sequence[nn.Module], width: int, mode: str) -> None:
        if mode not in self.VALID_MODES:
            raise ValueError(f"Unsupported AdaptivePeerBlockBank mode: {mode}")
        super().__init__(base, list(blocks))
        self.base.requires_grad_(False)
        for blk in self.blocks:
            blk.requires_grad_(False)
        self.gains.requires_grad_(False)
        self.routing_mode = mode
        # Attach via the real PeerBlockBank API so weight_controller shape is exact.
        parent_mode = "static" if mode == "static_orig" else "contextual"
        self.attach_weight_controller(width, parent_mode)
        self.sparse_tau = 0.5
        self.unbounded_scale = 1.5
        # Non-zero base prior escapes the gains=0 dead-start saddle point for corrected modes.
        if mode == "contextual_unbounded":
            with torch.no_grad():
                self.gains.fill_(0.1)
        self.last_active_blocks: float = float(len(self.blocks))
        self.last_gates: Optional[torch.Tensor] = None

    def effective_gains(self, x: torch.Tensor) -> torch.Tensor:
        if self.routing_mode in ("static_orig", "contextual_orig"):
            gains = super().effective_gains(x)
            self.last_gates = gains.detach()
            self.last_active_blocks = float(len(self.blocks))
            return gains
        width = self.weight_controller.shape[1]
        if x.shape[-1] != width:
            raise ValueError("AdaptivePeerBlockBank width drift")
        features = F.normalize(x, dim=-1, eps=1e-8)
        raw = F.linear(features, self.weight_controller)
        if self.routing_mode == "contextual_unbounded":
            gains = self.gains + self.unbounded_scale * torch.tanh(raw)
            self.last_gates = gains.detach()
            self.last_active_blocks = float(len(self.blocks))
            return gains
        # contextual_sparse_top1: softmax train, hard top-1 execution at eval for CPU efficiency.
        probs = F.softmax(raw / self.sparse_tau, dim=-1)
        self.last_gates = probs.detach()
        if not self.training:
            top_idx = probs.argmax(dim=-1, keepdim=True)
            hard = torch.zeros_like(probs).scatter_(-1, top_idx, 1.0)
            self.last_active_blocks = 1.0
            return hard
        self.last_active_blocks = float(len(self.blocks))
        return probs

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        gains = self.effective_gains(x)
        if self.routing_mode == "contextual_sparse_top1" and not self.training:
            # Execute ONLY the winning specialist block per token (true CPU-first sparsity).
            idx = gains.argmax(dim=-1)  # [B, T]
            for i, block in enumerate(self.blocks):
                mask = idx == i
                if bool(mask.any()):
                    sel = x[mask]
                    out_sel = block(sel.unsqueeze(0)).squeeze(0)
                    out = out.clone()
                    out[mask] = out[mask] + out_sel.to(out.dtype)
            return out
        for i, block in enumerate(self.blocks):
            out = out + gains[..., i : i + 1].to(out.dtype) * block(x)
        return out


@torch.no_grad()
def compute_retention_nullspace_projector(
    model: nn.Module,
    ret_x: torch.Tensor,
    *,
    variance_frac: float = 0.90,
    max_rank_frac: float = 0.50,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute orthogonal projector P_null = I - V_k^T V_k strictly from retention-train hidden states."""
    model.eval()
    h = model(ret_x)["hidden"][:, -1, :].float()  # [N, D]
    d = h.shape[-1]
    _, s, vh = torch.linalg.svd(h, full_matrices=False)
    energy = s.square()
    total = energy.sum().clamp_min(1e-12)
    cum = torch.cumsum(energy / total, dim=0)
    max_k = max(1, int(d * max_rank_frac))
    need = int((cum < variance_frac).sum().item()) + 1
    k = min(need, max_k, vh.shape[0])
    vk = vh[:k, :]  # [k, D]
    p_null = torch.eye(d, dtype=h.dtype, device=h.device) - vk.T @ vk
    captured = float((energy[:k].sum() / total).item())
    return p_null, {"removed_rank": float(k), "d_model": float(d), "variance_captured": captured}


def flatten_grads(grads: Sequence[torch.Tensor]) -> torch.Tensor:
    return torch.cat([g.reshape(-1) for g in grads])


def unflatten_grads(flat: torch.Tensor, params: Sequence[nn.Parameter]) -> List[torch.Tensor]:
    out: List[torch.Tensor] = []
    offset = 0
    for p in params:
        n = p.numel()
        out.append(flat[offset : offset + n].view_as(p))
        offset += n
    return out


def combine_gradients(
    mode: str,
    task_grads: Sequence[torch.Tensor],
    ret_grads: Optional[Sequence[torch.Tensor]] = None,
    *,
    sensitivity_mask: Optional[torch.Tensor] = None,
    params: Optional[Sequence[nn.Parameter]] = None,
    readout_mask: Optional[Sequence[bool]] = None,
) -> Tuple[List[torch.Tensor], Dict[str, float]]:
    """Combine task and retention gradients with exact diagnostic telemetry."""
    tg = flatten_grads(task_grads)
    t_norm = float(tg.norm().item())
    stats: Dict[str, float] = {"task_grad_norm": t_norm, "ret_grad_norm": 0.0, "cosine": 0.0, "conflict": 0.0}

    if mode == "no_retention" or ret_grads is None:
        out_flat = tg
        stats["signal_retained_ratio"] = 1.0
    else:
        rg = flatten_grads(ret_grads)
        r_norm = float(rg.norm().item())
        denom = max(t_norm * r_norm, 1e-12)
        dot = float(torch.dot(tg, rg).item())
        cos = dot / denom
        stats["ret_grad_norm"] = r_norm
        stats["cosine"] = cos
        stats["conflict"] = 1.0 if dot < 0.0 else 0.0

        if mode == "plain_sum":
            out_flat = tg + rg
        elif mode == "sgca_asym_pcgrad":
            # Reproduces SGCA's exact asymmetric rule for diagnostic comparison only.
            coef = min(dot, 0.0) / max(r_norm * r_norm, 1e-12)
            out_flat = (tg - coef * rg) + rg
        elif mode == "norm_matched_dual_cone":
            # Norm-balance task and retention gradients first so stiff retention CE/KL
            # cannot drown out task signal; then project symmetrically onto dual cone.
            target_scale = 0.5 * (t_norm + r_norm)
            gt = tg * (target_scale / max(t_norm, 1e-12)) if t_norm > 1e-12 else tg
            gr = rg * (target_scale / max(r_norm, 1e-12)) if r_norm > 1e-12 else rg
            dd = float(torch.dot(gt, gr).item())
            if dd < 0.0:
                gt_n2 = float(gt.square().sum().item())
                gr_n2 = float(gr.square().sum().item())
                gt_proj = gt - (dd / max(gr_n2, 1e-12)) * gr
                gr_proj = gr - (dd / max(gt_n2, 1e-12)) * gt
                out_flat = gt_proj + gr_proj
            else:
                out_flat = gt + gr
        elif mode == "sensitivity_orthogonal_mask":
            if sensitivity_mask is None:
                raise ValueError("sensitivity_orthogonal_mask requires train-only sensitivity mask")
            # Dampen task updates on high-sensitivity retention coordinates; keep retention gradient.
            out_flat = tg * sensitivity_mask + 0.5 * rg
        else:
            raise ValueError(f"Unknown gradient combination mode: {mode}")

        proj_on_task = float(torch.dot(out_flat, tg).item()) / max(t_norm * t_norm, 1e-12)
        stats["signal_retained_ratio"] = proj_on_task
        stats["final_grad_norm"] = float(out_flat.norm().item())

    if params is None:
        return [out_flat], stats
    out_list = unflatten_grads(out_flat, params)

    # Optional readout-vs-body gradient-norm balancing so lm_head cannot starve trunk.
    if readout_mask is not None and any(readout_mask) and not all(readout_mask):
        r_sq = sum(float(g.square().sum().item()) for g, is_ro in zip(out_list, readout_mask) if is_ro)
        b_sq = sum(float(g.square().sum().item()) for g, is_ro in zip(out_list, readout_mask) if not is_ro)
        r_n = math.sqrt(max(r_sq, 1e-12))
        b_n = math.sqrt(max(b_sq, 1e-12))
        stats["readout_to_body_grad_ratio"] = r_n / max(b_n, 1e-12)
        if r_sq > 0.0 and b_sq > 0.0:
            # Geometric-mean balance between readout and body gradient norms.
            target = math.sqrt(r_n * b_n)
            r_scale = target / r_n
            b_scale = target / b_n
            out_list = [g * (r_scale if is_ro else b_scale) for g, is_ro in zip(out_list, readout_mask)]
    return out_list, stats


def compute_retention_sensitivity_mask(
    model: nn.Module,
    params: Sequence[nn.Parameter],
    ret_x: torch.Tensor,
    ret_y: torch.Tensor,
    *,
    strength: float = 4.0,
) -> torch.Tensor:
    """Compute diagonal empirical Fisher sensitivity mask strictly on retention train split."""
    model.eval()
    fisher = torch.zeros(sum(p.numel() for p in params), dtype=torch.float32)
    n = ret_x.shape[0]
    bs = min(32, n)
    steps = 0
    for start in range(0, n, bs):
        xb = ret_x[start : start + bs]
        yb = ret_y[start : start + bs]
        logits = model(xb)["logits"][:, -1, :]
        loss = F.cross_entropy(logits, yb)
        grads = torch.autograd.grad(loss, params, allow_unused=True)
        flat = torch.cat(
            [torch.zeros_like(p).reshape(-1) if g is None else g.detach().reshape(-1) for p, g in zip(params, grads)]
        )
        fisher += flat.square()
        steps += 1
    fisher = fisher / max(steps, 1)
    med = fisher.median().clamp_min(1e-10)
    norm_f = (fisher / med).clamp_max(10.0)
    # Soft orthogonal mask: 1.0 on low-sensitivity directions, ~1/(1+strength*norm_f) on protected ones.
    mask = 1.0 / (1.0 + strength * norm_f)
    return mask.detach()


def fold_model_and_verify(
    model: nn.Module,
    parent_state: Dict[str, torch.Tensor],
    sample_x: torch.Tensor,
    *,
    allowed_changed_keys: Sequence[str],
    tol: float = 2e-5,
) -> Tuple[nn.Module, Dict[str, object]]:
    """Fold all LowRankLinear / DeltaRMSNorm modules back into plain native layers and check parity."""
    folded = copy.deepcopy(model)
    folded.eval()

    def _replace_children(module: nn.Module) -> None:
        for name, child in list(module.named_children()):
            if isinstance(child, (LowRankLinear, DeltaRMSNorm)):
                setattr(module, name, child.fold())
            else:
                _replace_children(child)

    _replace_children(folded)
    has_leftover = any(isinstance(m, (LowRankLinear, DeltaRMSNorm)) for m in folded.modules())
    if has_leftover:
        raise AssertionError("Adapter modules remain after fold()")

    fstate = folded.state_dict()
    if set(parent_state.keys()) != set(fstate.keys()):
        raise AssertionError("Folded state_dict keys do not match original parent")

    allowed = set(allowed_changed_keys)
    untouched = all(torch.equal(parent_state[k], fstate[k]) for k in parent_state if k not in allowed)
    if not untouched:
        raise AssertionError("Untouched parent tensor changed after fold()")

    with torch.no_grad():
        logits_orig = model(sample_x)["logits"]
        logits_fold = folded(sample_x)["logits"]
        max_err = float((logits_orig - logits_fold).abs().max().item())
    if max_err > tol:
        raise AssertionError(f"Fold parity exceeded tolerance: {max_err} > {tol}")
    return folded, {
        "max_abs_logit_error": max_err,
        "untouched_parent_tensors_byte_exact": untouched,
        "leftover_adapter_modules": has_leftover,
        "folded_param_count": sum(p.numel() for p in folded.parameters()),
    }
