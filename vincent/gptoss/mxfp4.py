"""MXFP4 (OCP microscaling FP4) for the GPT-OSS expert weights, CPU reference implementation.

Checkpoint layout (per layer, verified against the official index byte size):
  ``gate_up_proj_blocks`` uint8 [E, 2I, H/32, 16]   two E2M1 values per byte, low nibble first
  ``gate_up_proj_scales`` uint8 [E, 2I, H/32]       E8M0 exponent, bias 127
  ``down_proj_blocks``    uint8 [E, H, I/32, 16]
  ``down_proj_scales``    uint8 [E, H, I/32]

Dequantized value = E2M1(nibble) * 2**(scale - 127). The dequantized matrices are
transposed into the module layout used by ``GptOssExperts``: gate_up [E, H, 2I],
down [E, I, H].

``MXFP4Experts`` keeps experts packed and dequantizes only the experts a batch routes
to. Its matmul recomputes the dequantized weight in backward instead of saving it, so
frozen experts cost packed storage (~4.25 bits/value) plus one expert's transient
dequantized copy at a time.
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
from torch import nn

E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
E2M1_MAX = 6.0
E2M1_EMAX = 2          # exponent of the largest normal E2M1 value (6 = 1.5 * 2**2)
SCALE_BIAS = 127
BLOCK = 32


def _lut(dtype, device) -> torch.Tensor:
    return torch.tensor(E2M1_VALUES, dtype=dtype, device=device)


def unpack_rows(blocks: torch.Tensor, scales: torch.Tensor, dtype=torch.float32) -> torch.Tensor:
    """[..., G, 16] uint8 + [..., G] uint8 -> [..., G*32] dequantized (checkpoint row order)."""
    if blocks.dtype != torch.uint8 or scales.dtype != torch.uint8:
        raise TypeError("MXFP4 blocks and scales must be uint8")
    if blocks.shape[:-1] != scales.shape or blocks.shape[-1] != BLOCK // 2:
        raise ValueError(f"shape mismatch: blocks {tuple(blocks.shape)} scales {tuple(scales.shape)}")
    lut = _lut(dtype, blocks.device)
    lo = lut[(blocks & 0x0F).long()]
    hi = lut[(blocks >> 4).long()]
    vals = torch.stack((lo, hi), dim=-1).flatten(-2)  # [..., G, 32], low nibble = even element
    exp = scales.to(torch.int32) - SCALE_BIAS
    vals = torch.ldexp(vals, exp.unsqueeze(-1).to(vals.dtype))
    return vals.flatten(-2)


_DIRECT_DTYPES = (torch.bfloat16, torch.float32)
_DIRECT_LUTS = {}


def _direct_luts(dtype, device):
    key = (dtype, str(device))
    if key not in _DIRECT_LUTS:
        lut = torch.tensor(E2M1_VALUES, dtype=torch.float32)
        b = torch.arange(256)
        pair = torch.stack((lut[b & 0x0F], lut[b >> 4]), dim=-1).to(dtype)          # byte -> (low, high) values
        pow2 = torch.ldexp(torch.ones(256), torch.arange(256) - SCALE_BIAS).to(dtype)  # E8M0 code -> 2**(code-127)
        _DIRECT_LUTS[key] = (pair.to(device), pow2.to(device))
    return _DIRECT_LUTS[key]


def unpack_rows_direct(blocks: torch.Tensor, scales: torch.Tensor, dtype=torch.bfloat16) -> torch.Tensor:
    """Same values as ``unpack_rows(...).to(dtype)``, computed directly in ``dtype`` (BF16 or FP32) with one byte-pair
    lookup and one power-of-two multiply. Bitwise identical for every (byte, scale) pair: an E2M1 value has at most
    two significant bits, so its product with 2**k is exact in BF16/FP32 wherever the FP32 path is (including the
    subnormal, overflow and NaN cases); checked exhaustively in tests. About half the time and 2/3 of the transient
    memory of the FP32 path on CPU (memtrace)."""
    if dtype not in _DIRECT_DTYPES:
        return unpack_rows(blocks, scales, torch.float32).to(dtype)
    if blocks.dtype != torch.uint8 or scales.dtype != torch.uint8:
        raise TypeError("MXFP4 blocks and scales must be uint8")
    if blocks.shape[:-1] != scales.shape or blocks.shape[-1] != BLOCK // 2:
        raise ValueError(f"shape mismatch: blocks {tuple(blocks.shape)} scales {tuple(scales.shape)}")
    pair, pow2 = _direct_luts(dtype, blocks.device)
    try:
        vals, sc = pair[blocks.int()], pow2[scales.int()]           # int32 indices: 4 bytes per packed byte
    except (RuntimeError, IndexError):                               # builds without int32 index support
        vals, sc = pair[blocks.long()], pow2[scales.long()]
    return (vals.reshape(*blocks.shape[:-1], BLOCK) * sc.unsqueeze(-1)).flatten(-2)


def dequantize(blocks: torch.Tensor, scales: torch.Tensor, dtype=torch.bfloat16) -> torch.Tensor:
    """Checkpoint tensors [E, R, G, 16] / [E, R, G] -> module layout [E, G*32, R]."""
    rows = unpack_rows(blocks, scales, dtype=torch.float32)  # exact: E2M1 * 2**k is exact in fp32 for |k| < 126
    return rows.transpose(-1, -2).contiguous().to(dtype)


def dequantize_expert(blocks: torch.Tensor, scales: torch.Tensor, e: int, dtype=torch.float32) -> torch.Tensor:
    """One expert's weight in module layout [in, out]."""
    return unpack_rows(blocks[e], scales[e], dtype=torch.float32).transpose(0, 1).to(dtype)


def _nearest_e2m1_code(x: torch.Tensor) -> torch.Tensor:
    """Round |x| <= 6 to the nearest E2M1 magnitude (ties to the even mantissa), return 4-bit codes."""
    mags = torch.tensor(E2M1_VALUES[:8], dtype=torch.float64, device=x.device)
    a = x.abs().to(torch.float64).clamp(max=E2M1_MAX)
    d = (a.unsqueeze(-1) - mags).abs()
    best = d.min(dim=-1, keepdim=True).values
    cand = (d == best)
    # tie-break: prefer even code (mantissa bit 0), which is round-half-to-even on this grid
    even = torch.tensor([i % 2 == 0 for i in range(8)], device=x.device)
    pick = torch.where(cand & even, 1, 0) * 2 + cand.to(torch.int64)
    code = pick.argmax(dim=-1)
    sign = (torch.signbit(x) & (code != 0)).to(torch.int64) << 3
    return (code | sign).to(torch.uint8)


def quantize(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Module layout [E, in, out] float -> checkpoint (blocks [E, out, in/32, 16], scales [E, out, in/32]).

    Shared exponent per 32-block follows the OCP MX rule: floor(log2(amax)) - emax(E2M1).
    Values beyond the representable range after scaling saturate at +-6.
    """
    if w.dim() != 3 or w.shape[1] % BLOCK:
        raise ValueError("expected [E, in, out] with in divisible by 32")
    rows = w.detach().to(torch.float64).transpose(1, 2)  # [E, out, in]
    E, R, K = rows.shape
    g = rows.reshape(E, R, K // BLOCK, BLOCK)
    amax = g.abs().amax(dim=-1)
    exp = torch.where(amax > 0, torch.floor(torch.log2(amax.clamp_min(1e-300))) - E2M1_EMAX, torch.zeros_like(amax))
    exp = exp.clamp(-SCALE_BIAS, 127)
    scaled = g / torch.pow(2.0, exp).unsqueeze(-1)
    codes = _nearest_e2m1_code(scaled)  # [E, R, G, 32]
    packed = (codes[..., 0::2] | (codes[..., 1::2] << 4)).to(torch.uint8)
    scales = (exp + SCALE_BIAS).to(torch.uint8)
    return packed.contiguous(), scales.contiguous()


def packed_bytes(blocks: torch.Tensor, scales: torch.Tensor) -> int:
    return blocks.numel() + scales.numel()


class _DequantMatmul(torch.autograd.Function):
    """y = x @ W(blocks, scales). Saves only the packed tensors; recomputes W in backward.
    The packed weight is frozen, so only dL/dx is produced."""

    @staticmethod
    def forward(ctx, x, blocks, scales, compute_dtype):
        w = unpack_rows_direct(blocks, scales, compute_dtype).transpose(0, 1)
        ctx.save_for_backward(blocks, scales)
        ctx.compute_dtype = compute_dtype
        return x.to(compute_dtype) @ w

    @staticmethod
    def backward(ctx, g):
        blocks, scales = ctx.saved_tensors
        w = unpack_rows_direct(blocks, scales, ctx.compute_dtype).transpose(0, 1)
        return g @ w.transpose(0, 1), None, None, None


def dequant_matmul(x: torch.Tensor, blocks: torch.Tensor, scales: torch.Tensor, compute_dtype=None) -> torch.Tensor:
    return _DequantMatmul.apply(x, blocks, scales, compute_dtype or x.dtype)


def swiglu_gate(gate_up: torch.Tensor, alpha: float, limit: float) -> torch.Tensor:
    """GPT-OSS gated activation: interleaved gate/up, clamp, (up + 1) * gate * sigmoid(alpha * gate)."""
    gate, up = gate_up[..., ::2], gate_up[..., 1::2]
    gate = gate.clamp(min=None, max=limit)
    up = up.clamp(min=-limit, max=limit)
    return (up + 1) * (gate * torch.sigmoid(gate * alpha))


class MXFP4Experts(nn.Module):
    """Frozen packed experts with routed on-the-fly dequantization (same math as GptOssExperts).

    ``adapter`` (optional) is called as ``adapter(kind, e, x)`` and returns an additive
    delta for the projection output (``kind`` in {"gate_up", "down"}); see adapters.py.
    """

    def __init__(self, gate_up_blocks, gate_up_scales, gate_up_bias, down_blocks, down_scales, down_bias,
                 alpha: float = 1.702, limit: float = 7.0, compute_dtype=torch.float32):
        super().__init__()
        self.register_buffer("gate_up_blocks", gate_up_blocks.contiguous(), persistent=True)
        self.register_buffer("gate_up_scales", gate_up_scales.contiguous(), persistent=True)
        self.register_buffer("down_blocks", down_blocks.contiguous(), persistent=True)
        self.register_buffer("down_scales", down_scales.contiguous(), persistent=True)
        self.gate_up_proj_bias = nn.Parameter(gate_up_bias.detach().clone(), requires_grad=False)
        self.down_proj_bias = nn.Parameter(down_bias.detach().clone(), requires_grad=False)
        self.num_experts = gate_up_blocks.shape[0]
        self.intermediate_size = gate_up_blocks.shape[1] // 2
        self.hidden_size = down_blocks.shape[1]
        self.alpha, self.limit = alpha, limit
        self.compute_dtype = compute_dtype
        self.adapter: Optional[nn.Module] = None

    @classmethod
    def from_dense(cls, experts: nn.Module, compute_dtype=torch.float32) -> "MXFP4Experts":
        gu_b, gu_s = quantize(experts.gate_up_proj)
        d_b, d_s = quantize(experts.down_proj)
        return cls(gu_b, gu_s, experts.gate_up_proj_bias, d_b, d_s, experts.down_proj_bias,
                   alpha=getattr(experts, "alpha", 1.702), limit=getattr(experts, "limit", 7.0), compute_dtype=compute_dtype)

    def dense_weights(self, dtype=torch.float32):
        return dequantize(self.gate_up_blocks, self.gate_up_scales, dtype), dequantize(self.down_blocks, self.down_scales, dtype)

    def resident_bytes(self) -> int:
        return (packed_bytes(self.gate_up_blocks, self.gate_up_scales) + packed_bytes(self.down_blocks, self.down_scales)
                + self.gate_up_proj_bias.numel() * self.gate_up_proj_bias.element_size()
                + self.down_proj_bias.numel() * self.down_proj_bias.element_size())

    def forward(self, hidden_states, router_indices=None, routing_weights=None):
        out = torch.zeros_like(hidden_states)
        with torch.no_grad():
            mask = torch.nn.functional.one_hot(router_indices, num_classes=self.num_experts).permute(2, 1, 0)
            hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
        for e_t in hit:
            e = int(e_t[0])
            pos, tok = torch.where(mask[e])
            x = hidden_states[tok]
            gu = dequant_matmul(x, self.gate_up_blocks[e], self.gate_up_scales[e], self.compute_dtype) + self.gate_up_proj_bias[e]
            if self.adapter is not None:
                gu = gu + self.adapter("gate_up", e, x)
            h = swiglu_gate(gu, self.alpha, self.limit)
            y = dequant_matmul(h, self.down_blocks[e], self.down_scales[e], self.compute_dtype) + self.down_proj_bias[e]
            if self.adapter is not None:
                y = y + self.adapter("down", e, h)
            out.index_add_(0, tok, (y * routing_weights[tok, pos, None]).to(hidden_states.dtype))
        return out


def convert_model_experts_to_mxfp4(model: nn.Module, compute_dtype=torch.float32) -> int:
    """Replace every GptOssMLP.experts with a packed MXFP4Experts (in place). Returns the count."""
    from transformers.models.gpt_oss.modeling_gpt_oss import GptOssMLP
    n = 0
    for _, mod in model.named_modules():
        if isinstance(mod, GptOssMLP) and not isinstance(mod.experts, MXFP4Experts):
            mod.experts = MXFP4Experts.from_dense(mod.experts, compute_dtype=compute_dtype)
            n += 1
    return n


def quantization_error(w: torch.Tensor) -> dict:
    b, s = quantize(w)
    wq = dequantize(b, s, torch.float32)
    err = (wq - w.float()).norm() / w.float().norm().clamp_min(1e-30)
    return {"rel_l2": float(err), "bits_per_value": 8.0 * packed_bytes(b, s) / w.numel(),
            "max_abs": float((wq - w.float()).abs().max())}
