"""LoRA / QLoRA / adapter fusion.

LoRA: W' = W + (alpha/r) * B A, A in R^{r x in} ~ N(0, 1/r) (Kaiming-ish), B in R^{out x r} = 0, so training starts exactly at
the base function. Only A, B receive gradients. `merge()` folds the delta into W for deployment.
QLoRA: base W is stored 4-bit (NF4 blockwise absmax, 64-element blocks, fp32 scales: no double-quant here) and de-quantised
on the fly in the forward pass; gradients flow through the dequantised weight into the LoRA path only.
(On the 96 GB GPU the production path uses bitsandbytes `load_in_4bit`; this module is the CPU-verifiable reference.)
Adapter fusion: weighted average of deltas (task arithmetic on adapters), or concatenation which is EXACT for sum of deltas.
"""
from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

# NF4 codebook (Dettmers et al. 2023): quantiles of N(0,1) normalised to [-1,1], with an exact zero.
NF4 = torch.tensor([-1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453, -0.28444138169288635,
                    -0.18477343022823334, -0.09105003625154495, 0.0, 0.07958029955625534, 0.16093020141506195,
                    0.24611230194568634, 0.33791524171829224, 0.44070982933044434, 0.5626170039176941,
                    0.7229568362236023, 1.0])


def nf4_quantize(w: torch.Tensor, block: int = 64):
    flat = w.detach().float().reshape(-1)
    pad = (-flat.numel()) % block
    flat = F.pad(flat, (0, pad)).view(-1, block)
    scale = flat.abs().amax(1, keepdim=True).clamp_min(1e-8)
    idx = ((flat / scale)[..., None] - NF4).abs().argmin(-1).to(torch.uint8)
    return idx, scale.squeeze(1), w.shape, pad


def nf4_dequantize(idx, scale, shape, pad, block: int = 64) -> torch.Tensor:
    flat = (NF4[idx.long()] * scale[:, None]).reshape(-1)
    return (flat[:-pad] if pad else flat).view(shape)


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16, dropout: float = 0.0, quantize: bool = False):
        super().__init__()
        self.r, self.scale = r, alpha / r
        self.in_features, self.out_features = base.in_features, base.out_features
        self.quantized = quantize
        if quantize:
            idx, sc, shape, pad = nf4_quantize(base.weight.data)
            self.register_buffer("q_idx", idx)
            self.register_buffer("q_scale", sc)
            self._qmeta = (shape, pad)
            self.weight = None
        else:
            self.weight = nn.Parameter(base.weight.data.clone(), requires_grad=False)
        self.bias = None if base.bias is None else nn.Parameter(base.bias.data.clone(), requires_grad=False)
        self.A = nn.Parameter(torch.randn(r, self.in_features) / math.sqrt(r))
        self.B = nn.Parameter(torch.zeros(self.out_features, r))
        self.drop = nn.Dropout(dropout) if dropout else nn.Identity()
        self.merged = False

    def base_weight(self) -> torch.Tensor:
        return nf4_dequantize(self.q_idx, self.q_scale, *self._qmeta) if self.quantized else self.weight

    def forward(self, x):
        y = F.linear(x, self.base_weight(), self.bias)
        return y if self.merged else y + (self.drop(x) @ self.A.t() @ self.B.t()) * self.scale

    def delta(self) -> torch.Tensor:
        return (self.B @ self.A) * self.scale

    @torch.no_grad()
    def merge(self):
        if not self.merged and not self.quantized:
            self.weight += self.delta()
            self.merged = True


def apply_lora(model: nn.Module, targets: Sequence[str] = ("q", "k", "v", "o", "up", "down"), r: int = 8, alpha: float = 16,
               dropout: float = 0.0, quantize: bool = False) -> List[str]:
    """Freeze everything, replace matching nn.Linear modules with LoRALinear. Returns replaced module names."""
    for p in model.parameters():
        p.requires_grad = False
    done = []
    for name, mod in list(model.named_modules()):
        for cn, ch in list(mod.named_children()):
            if isinstance(ch, nn.Linear) and cn in targets:
                setattr(mod, cn, LoRALinear(ch, r, alpha, dropout, quantize))
                done.append(f"{name}.{cn}".lstrip("."))
    return done


def lora_state(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in model.state_dict().items() if k.endswith((".A", ".B"))}


def load_lora_state(model: nn.Module, st: Dict[str, torch.Tensor]) -> None:
    model.load_state_dict(st, strict=False)


def merge_all(model: nn.Module) -> None:
    for m in model.modules():
        if isinstance(m, LoRALinear):
            m.merge()


def fuse_adapters(states: Sequence[Dict[str, torch.Tensor]], weights: Optional[Sequence[float]] = None) -> Dict[str, torch.Tensor]:
    """Exact weighted sum of LoRA deltas via concatenation: sum_i w_i B_i A_i = [B_1 .. B_n] diag-stacked [A_1; ..; A_n].
    The fused adapter has rank sum(r_i) (must be applied to a LoRALinear built with that rank) and is exact only if the fused
    module's scale alpha/r equals every source adapter's alpha_i/r_i (e.g. alpha_fused = n * alpha for n rank-r adapters);
    otherwise fold alpha_i/r_i / scale_fused into `weights`."""
    w = list(weights) if weights else [1.0] * len(states)
    out: Dict[str, torch.Tensor] = {}
    for k in states[0]:
        if k.endswith(".A"):
            out[k] = torch.cat([s[k] for s in states], 0)
        elif k.endswith(".B"):
            out[k] = torch.cat([s[k] * wi for s, wi in zip(states, w)], 1)
    return out
