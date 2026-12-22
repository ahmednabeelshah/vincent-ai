"""Reversible, parameter-matched overlays for native 617M adaptive weighting qualification.

Supports three exact parameter-matched arms around an immutable VincentNativeLM + PeerBlockBank parent:
  - wc_orig:        original PeerBlockBank.attach_weight_controller(d_model, "contextual")
                    (gains + 0.25 * tanh(W @ normalize(x)))
  - wc_unbounded:   improved contextual controller from the five-seed study (c_wc_contextual_unbounded)
                    (gains + 1.5 * tanh(W @ normalize(x))), preserving parent gains on real checkpoints
  - native_matched: exact parameter-matched native-only LoRA on transformer attention o_proj layers
                    (zero weight_controller overlay, zero donor routing change)

All overlays freeze every parent parameter and int8 buffer, are completely reversible via
uninstall(), and compose directly with vincent.learning_control.lowmem.enable(model, "recompute").
"""
from __future__ import annotations

import math
import types
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn
import torch.nn.functional as F

from vincent.neural_fusion.expanded_fusion import PeerBlockBank

ARMS: Tuple[str, ...] = ("wc_orig", "wc_unbounded", "native_matched")
ORIG_CAP = 0.25
UNBOUNDED_CAP = 1.5


def peer_banks(model: nn.Module) -> List[Tuple[str, PeerBlockBank]]:
    """Return every PeerBlockBank in deterministic module traversal order."""
    return [(name, m) for name, m in model.named_modules() if isinstance(m, PeerBlockBank)]


def controller_param_count(model: nn.Module) -> int:
    """Exact number of parameters in a contextual weight_controller overlay across all banks."""
    width = int(model.d_model)
    banks = peer_banks(model)
    if not banks:
        raise ValueError("Model contains no PeerBlockBank modules")
    total = sum(len(bank.blocks) * width for _, bank in banks)
    if total <= 0:
        raise ValueError("PeerBlockBank modules contain no expansion blocks")
    return total


def _allocate_lora_ranks(num_layers: int, total_blocks: int) -> Tuple[List[Tuple[int, int]], bool]:
    """Split floor(total_blocks / 2) rank across o_proj layers (preferring later layers).

    Returns ([(layer_idx, rank), ...], needs_bias_row) such that:
        sum(2 * rank * d_model) + (d_model if needs_bias_row else 0) == total_blocks * d_model
    """
    if num_layers <= 0 or total_blocks <= 0:
        raise ValueError("Invalid layer or block count")
    total_rank = total_blocks // 2
    needs_bias = (total_blocks % 2) == 1
    if total_rank == 0:
        return [], needs_bias
    # Distribute across L1, L2, L0 (or available layers from deepest upward) so updates stay
    # distributed rather than single-layer bottlenecked (consistent with Study A finding).
    preferred = [i for i in (1, 2, 0) if i < num_layers]
    if len(preferred) < num_layers:
        preferred.extend(i for i in range(num_layers - 1, -1, -1) if i not in preferred)
    # Use up to 2 layers when total_rank >= 2 (on 617M: L1 r=14 + L2 r=14 -> exact 7,168 params).
    active_layers = preferred[: min(2, num_layers)] if total_rank >= 2 else preferred[:1]
    base_r, rem = divmod(total_rank, len(active_layers))
    plan: List[Tuple[int, int]] = []
    for idx, layer_idx in enumerate(active_layers):
        r = base_r + (1 if idx < rem else 0)
        if r > 0:
            plan.append((layer_idx, r))
    return plan, needs_bias


class LoRALinearOverlay(nn.Module):
    """Reversible zero-initialized low-rank (+ optional d_model bias) overlay on an nn.Linear."""

    def __init__(self, base: nn.Linear, rank: int, *, add_bias_row: bool = False, seed: int = 0) -> None:
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise ValueError("LoRALinearOverlay requires nn.Linear")
        self.base = base
        self.base.requires_grad_(False)
        d_in, d_out = base.in_features, base.out_features
        self.rank = int(rank)
        gen = torch.Generator(device="cpu").manual_seed(int(seed) & 0xFFFFFFFF)
        if self.rank > 0:
            a = torch.randn((self.rank, d_in), generator=gen, dtype=torch.float32) * (1.0 / math.sqrt(d_in))
            self.lora_a = nn.Parameter(a)
            self.lora_b = nn.Parameter(torch.zeros((d_out, self.rank), dtype=torch.float32))
            self.scale = 1.0 / math.sqrt(self.rank)
        else:
            self.register_parameter("lora_a", None)
            self.register_parameter("lora_b", None)
            self.scale = 0.0
        if add_bias_row:
            self.extra_bias = nn.Parameter(torch.zeros((d_out,), dtype=torch.float32))
        else:
            self.register_parameter("extra_bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.lora_a is not None and self.lora_b is not None:
            out = out + F.linear(F.linear(x, self.lora_a.to(x.dtype)), self.lora_b.to(x.dtype)) * self.scale
        if self.extra_bias is not None:
            out = out + self.extra_bias.to(x.dtype)
        return out


class OverlayHandle:
    """Tracks temporary overlays attached to a model and restores the parent bit-identically."""

    def __init__(
        self,
        model: nn.Module,
        arm: str,
        *,
        params: List[nn.Parameter],
        banks: List[Tuple[str, PeerBlockBank]],
        orig_gains: Dict[str, torch.Tensor],
        orig_o_projs: List[Tuple[nn.Module, nn.Module]],
        cap: Optional[float],
    ) -> None:
        self.model = model
        self.arm = arm
        self.params = params
        self.banks = banks
        self.orig_gains = orig_gains
        self.orig_o_projs = orig_o_projs
        self.cap = cap
        self.stats_enabled = False
        self._stats_acc: Dict[str, List[float]] = {
            "gain_abs": [],
            "sat_frac": [],
            "entropy": [],
        }

    def reset_stats(self) -> None:
        for lst in self._stats_acc.values():
            lst.clear()

    def record_bank_gains(self, delta: torch.Tensor, gains: torch.Tensor, cap: float) -> None:
        if not self.stats_enabled:
            return
        with torch.no_grad():
            g = gains.detach().float()
            d = delta.detach().float()
            self._stats_acc["gain_abs"].append(float(g.abs().mean().item()))
            self._stats_acc["sat_frac"].append(float((d.abs() >= 0.95 * cap).float().mean().item()))
            if g.shape[-1] > 1:
                w = g.abs()
                p = w / w.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                ent = -(p * p.clamp_min(1e-12).log()).sum(dim=-1) / math.log(g.shape[-1])
                self._stats_acc["entropy"].append(float(ent.mean().item()))
            else:
                self._stats_acc["entropy"].append(0.0)

    def summarize_stats(self) -> Dict[str, float]:
        def _mean(xs: List[float]) -> float:
            return float(sum(xs) / len(xs)) if xs else 0.0

        return {
            "gain_abs_mean": _mean(self._stats_acc["gain_abs"]),
            "saturation_frac": _mean(self._stats_acc["sat_frac"]),
            "norm_entropy": _mean(self._stats_acc["entropy"]),
            "active_blocks_eval": float(sum(len(b.blocks) for _, b in self.banks)) / max(len(self.banks), 1)
            if self.banks
            else 0.0,
        }

    def uninstall(self) -> None:
        """Remove every temporary overlay, method override, and restore original parent gains."""
        with torch.no_grad():
            for name, bank in self.banks:
                if "effective_gains" in bank.__dict__:
                    del bank.__dict__["effective_gains"]
                if hasattr(bank, "weight_controller"):
                    delattr(bank, "weight_controller")
                if hasattr(bank, "weight_controller_mode"):
                    delattr(bank, "weight_controller_mode")
                if name in self.orig_gains:
                    bank.gains.copy_(self.orig_gains[name])
            for attn_mod, orig_proj in self.orig_o_projs:
                attn_mod.o_proj = orig_proj
            for p in self.model.parameters():
                p.requires_grad_(False)


def _make_effective_gains(handle: OverlayHandle, cap: float):
    def _effective_gains(self: PeerBlockBank, x: torch.Tensor) -> torch.Tensor:
        if not hasattr(self, "weight_controller") or getattr(self, "weight_controller_ablation", False):
            return self.gains
        width = self.weight_controller.shape[1]
        if x.shape[-1] != width:
            raise ValueError("Adapter controller width drift")
        features = F.normalize(x, dim=-1, eps=1e-8)
        raw = F.linear(features, self.weight_controller)
        delta = cap * torch.tanh(raw)
        gains = self.gains + delta
        handle.record_bank_gains(delta, gains, cap)
        return gains

    return _effective_gains


def install_arm(
    model: nn.Module,
    arm: str,
    *,
    seed: int = 0,
    unbounded_cap: float = UNBOUNDED_CAP,
    orig_cap: float = ORIG_CAP,
    zero_gain_prior: float = 0.0,
) -> OverlayHandle:
    """Attach one reversible arm overlay to model. Parent parameters and buffers stay frozen.

    On real native_sampled_recovery_v9b, all 56 expansion blocks already have non-zero trained
    gains (min 0.000567, median 0.1053, max 0.1348), so zero_gain_prior defaults to 0.0 to
    preserve exact step-0 parent equivalence while unlocking the 1.5 * tanh dynamic range.
    """
    if arm not in ARMS:
        raise ValueError(f"Unknown qualification arm: {arm}")
    for p in model.parameters():
        p.requires_grad_(False)

    banks = peer_banks(model)
    width = int(model.d_model)
    target_params = controller_param_count(model)
    orig_gains = {name: bank.gains.detach().clone() for name, bank in banks}

    if arm in ("wc_orig", "wc_unbounded"):
        cap = float(orig_cap if arm == "wc_orig" else unbounded_cap)
        params: List[nn.Parameter] = []
        handle = OverlayHandle(
            model,
            arm,
            params=params,
            banks=banks,
            orig_gains=orig_gains,
            orig_o_projs=[],
            cap=cap,
        )
        for _, bank in banks:
            if hasattr(bank, "weight_controller"):
                raise ValueError("Duplicate weight_controller on PeerBlockBank")
            if arm == "wc_unbounded" and zero_gain_prior != 0.0:
                with torch.no_grad():
                    if bool((bank.gains.abs() == 0).all()):
                        bank.gains.fill_(float(zero_gain_prior))
            bank.attach_weight_controller(width, "contextual")
            bank.weight_controller.requires_grad_(True)
            bank.effective_gains = types.MethodType(_make_effective_gains(handle, cap), bank)
            params.append(bank.weight_controller)
        actual = sum(p.numel() for p in params)
        if actual != target_params:
            handle.uninstall()
            raise ValueError(f"Parameter count mismatch for {arm}: {actual} != {target_params}")
        return handle

    # native_matched: exact parameter-matched native-only LoRA on attn.o_proj
    total_blocks = sum(len(bank.blocks) for _, bank in banks)
    plan, needs_bias = _allocate_lora_ranks(len(model.layers), total_blocks)
    orig_o_projs: List[Tuple[nn.Module, nn.Module]] = []
    params = []
    applied_bias = False
    for idx, (layer_idx, rank) in enumerate(plan):
        attn = model.layers[layer_idx].attn
        orig_o_projs.append((attn, attn.o_proj))
        add_b = needs_bias and not applied_bias
        applied_bias = applied_bias or add_b
        overlay = LoRALinearOverlay(attn.o_proj, rank, add_bias_row=add_b, seed=seed * 101 + idx + 7)
        attn.o_proj = overlay
        params.extend(p for p in overlay.parameters() if p.requires_grad)
    if needs_bias and not applied_bias:
        attn = model.layers[-1].attn
        orig_o_projs.append((attn, attn.o_proj))
        overlay = LoRALinearOverlay(attn.o_proj, 0, add_bias_row=True, seed=seed * 101 + 99)
        attn.o_proj = overlay
        params.extend(p for p in overlay.parameters() if p.requires_grad)

    handle = OverlayHandle(
        model,
        arm,
        params=params,
        banks=[],
        orig_gains={},
        orig_o_projs=orig_o_projs,
        cap=None,
    )
    actual = sum(p.numel() for p in params)
    if actual != target_params:
        handle.uninstall()
        raise ValueError(f"Parameter count mismatch for {arm}: {actual} != {target_params}")
    return handle


def parent_gain_summary(model: nn.Module) -> Dict[str, float]:
    """Read-only summary of existing PeerBlockBank.gains before any overlay attaches."""
    vals: List[float] = []
    for _, bank in peer_banks(model):
        vals.extend(float(v) for v in bank.gains.detach().float().abs().reshape(-1).tolist())
    if not vals:
        return {"count": 0, "zero_count": 0, "lt_0p01_count": 0, "min": 0.0, "median": 0.0, "max": 0.0}
    s = sorted(vals)
    return {
        "count": len(s),
        "zero_count": sum(1 for v in s if v == 0.0),
        "lt_0p01_count": sum(1 for v in s if v < 0.01),
        "min": round(s[0], 6),
        "median": round(s[len(s) // 2], 6),
        "max": round(s[-1], 6),
    }


def measure_step0_gradients(
    model_wrapped: nn.Module,
    handle: OverlayHandle,
    x: torch.Tensor,
    y: torch.Tensor,
    w: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    """One bounded forward+backward pass to measure step-0 gradient flow into overlays and block paths."""
    model_wrapped.zero_grad(set_to_none=True)
    block_grad_sq = 0.0
    block_grad_seen = 0
    hooks = []

    def _make_block_hook():
        def _hook(_mod, _gin, gout):
            nonlocal block_grad_sq, block_grad_seen
            for t in gout:
                if isinstance(t, torch.Tensor):
                    block_grad_sq += float(t.detach().float().pow(2).sum().item())
                    block_grad_seen += 1

        return _hook

    for _, bank in handle.banks:
        for blk in bank.blocks:
            hooks.append(blk.register_full_backward_hook(_make_block_hook()))

    try:
        model_wrapped.train()
        out = model_wrapped(x, labels=y, token_weights=w)
        loss = out["loss"]
        if not torch.isfinite(loss):
            raise ValueError("Non-finite loss during step-0 gradient probe")
        loss.backward()
        param_sq = 0.0
        nonzero_t = 0
        for p in handle.params:
            if p.grad is not None:
                gn = float(p.grad.detach().float().norm().item())
                param_sq += gn * gn
                if gn > 0.0:
                    nonzero_t += 1
        return {
            "step0_param_grad_norm": round(math.sqrt(param_sq), 6),
            "step0_block_grad_norm": round(math.sqrt(block_grad_sq), 6),
            "step0_nonzero_grad_tensors": nonzero_t,
            "step0_total_grad_tensors": len(handle.params),
            "step0_block_hooks_fired": block_grad_seen,
        }
    finally:
        for h in hooks:
            h.remove()
        model_wrapped.zero_grad(set_to_none=True)
