"""Weight-only post-training quantisation for TinyLM inference: int8 per-output-channel and NF4 (reused from LoRA).

int8 (symmetric, per output channel j):  s_j = max_i |W_ji| / 127,  Q_ji = round(W_ji / s_j) in [-127, 127],
  W_ji ~= s_j Q_ji, with |error| <= s_j / 2 per weight.  y = x W^T = (x Q^T) * s  (scale factored out of the matmul),
  computed by `torch._weight_int8pack_mm` (fused int8-weight GEMM, as used by gpt-fast) when available, otherwise by
  dequantise-then-matmul.  Storage: 1 byte/weight + 4 bytes/row.
NF4 (Dettmers et al. 2023): 4-bit codebook of N(0,1) quantiles, blockwise absmax (64 weights/block); stored here as one
  uint8 index per weight (a packed GPU kernel stores two per byte - `nbytes` reports the packed size).  Dequantised on
  the fly in forward; on CPU this is slower than fp32 (memory-bound GPU decode is where 4-bit wins).
Activations stay fp32 (weight-only), so no calibration data is needed.  Embeddings / LayerNorms stay fp32; the LM
head is quantised (it is the largest matrix for small d).
"""
from __future__ import annotations

import copy
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...training.lora import nf4_dequantize, nf4_quantize

_HAS_INT8_MM = hasattr(torch, "_weight_int8pack_mm")


def quantize_int8(w: torch.Tensor):
    s = (w.detach().abs().amax(1) / 127.0).clamp_min(1e-12)
    q = torch.round(w.detach() / s[:, None]).clamp(-127, 127).to(torch.int8)
    return q, s.float()


class Int8Linear(nn.Module):
    def __init__(self, lin: nn.Linear):
        super().__init__()
        q, s = quantize_int8(lin.weight)
        self.register_buffer("qweight", q.contiguous())
        self.register_buffer("scale", s)
        self.register_buffer("bias", None if lin.bias is None else lin.bias.detach().clone())
        self.in_features, self.out_features = lin.in_features, lin.out_features

    def dequantized(self) -> torch.Tensor:
        return self.qweight.float() * self.scale[:, None]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shp = x.shape
        x2 = x.reshape(-1, shp[-1])
        if _HAS_INT8_MM and x2.dtype == torch.float32:
            y = torch._weight_int8pack_mm(x2.contiguous(), self.qweight, self.scale)
        else:
            y = x2 @ self.dequantized().T
        if self.bias is not None:
            y = y + self.bias
        return y.reshape(*shp[:-1], self.out_features)

    def nbytes(self) -> int:
        return self.qweight.numel() + 4 * self.scale.numel() + (0 if self.bias is None else 4 * self.bias.numel())


class NF4Linear(nn.Module):
    def __init__(self, lin: nn.Linear, block: int = 64):
        super().__init__()
        idx, scale, shape, pad = nf4_quantize(lin.weight, block)
        self.register_buffer("idx", idx)
        self.register_buffer("absmax", scale)
        self.shape, self.pad, self.block = tuple(shape), pad, block
        self.register_buffer("bias", None if lin.bias is None else lin.bias.detach().clone())
        self.in_features, self.out_features = lin.in_features, lin.out_features

    def dequantized(self) -> torch.Tensor:
        return nf4_dequantize(self.idx, self.absmax, torch.Size(self.shape), self.pad, self.block)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.dequantized(), self.bias)

    def nbytes(self) -> int:
        return (self.idx.numel() + 1) // 2 + 4 * self.absmax.numel() + (0 if self.bias is None else 4 * self.bias.numel())


def quantize_model(model: nn.Module, mode: str = "int8") -> nn.Module:
    """Deep-copied model with every nn.Linear replaced (q/k/v/o, FFN / experts, router excluded, LM head)."""
    if mode not in ("int8", "nf4"):
        raise ValueError("mode must be int8|nf4")
    m = copy.deepcopy(model).eval()
    cls = Int8Linear if mode == "int8" else NF4Linear

    def swap(mod: nn.Module) -> None:
        for name, ch in mod.named_children():
            if isinstance(ch, nn.Linear) and name != "router":
                setattr(mod, name, cls(ch))
            else:
                swap(ch)
    swap(m)
    return m


def model_nbytes(model: nn.Module) -> int:
    """Weight bytes as stored (quantised modules report their packed size; everything else fp32)."""
    total = 0
    seen = set()
    for mod in model.modules():
        if isinstance(mod, (Int8Linear, NF4Linear)):
            total += mod.nbytes()
            seen.update(id(b) for b in mod.buffers())
    for p in list(model.parameters()) + list(model.buffers()):
        if id(p) not in seen:
            total += p.numel() * p.element_size()
    return total


@torch.inference_mode()
def logit_agreement(ref: nn.Module, quant: nn.Module, ids: torch.Tensor) -> Dict[str, float]:
    """KL(ref || quant) per token, top-1 agreement and max |delta logit| on a batch of sequences."""
    a, b = ref(ids).float(), quant(ids).float()
    la, lb = a.log_softmax(-1), b.log_softmax(-1)
    kl = (la.exp() * (la - lb)).sum(-1).mean()
    return {"kl_per_token": float(kl), "top1_agreement": float((a.argmax(-1) == b.argmax(-1)).float().mean()),
            "max_abs_logit_err": float((a - b).abs().max())}
