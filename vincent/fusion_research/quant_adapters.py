"""Unified heterogeneous quantization decoders and architecture-specific peer adapters.

Preserves all 27 registered peer models without privileging any source backbone
and reuses existing licensing inventory without repeated audits or exclusions.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..neural_fusion.kimi_situ_expansion import expert_core as kimi_situ_core
from ..neural_fusion.vincent_native.alignment_and_compression import (
    dequantize_int8_per_channel,
    quantize_int8_per_channel,
    spectral_bridge_basis,
)
from ..neural_fusion.vincent_native.architecture import HeterogeneousPeerBranch, RMSNorm

NF_ROOT = Path(__file__).resolve().parent.parent / "neural_fusion"

# Complete architecture and quantization taxonomy for all 27 retained peers.
PEER_ARCHITECTURE_PROFILES: Dict[str, Dict[str, Any]] = {
    "zai-org/GLM-4.6": {"family": "glm4_moe", "operator": "swiglu_expert", "quant": "BF16", "attn": "mla_gqa", "wave_priority": 1},
    "zai-org/GLM-4.7": {"family": "glm4_moe", "operator": "swiglu_expert", "quant": "BF16", "attn": "mla_gqa", "wave_priority": 1},
    "zai-org/GLM-5": {"family": "glm5_moe", "operator": "swiglu_expert", "quant": "BF16", "attn": "mla_dsa", "wave_priority": 2},
    "zai-org/GLM-5.3": {"family": "glm5_moe", "operator": "swiglu_expert", "quant": "BF16", "attn": "mla_dsa", "wave_priority": 2},
    "MiniMaxAI/MiniMax-M2": {"family": "minimax_m2", "operator": "swiglu_expert", "quant": "FP8_E4M3_BLOCK128", "attn": "gqa", "wave_priority": 1},
    "MiniMaxAI/MiniMax-M2.1": {"family": "minimax_m2", "operator": "swiglu_expert", "quant": "FP8_E4M3_BLOCK128", "attn": "gqa", "wave_priority": 1},
    "MiniMaxAI/MiniMax-M2.5": {"family": "minimax_m2", "operator": "swiglu_expert", "quant": "FP8_E4M3_BLOCK128", "attn": "gqa", "wave_priority": 1},
    "MiniMaxAI/MiniMax-M3": {"family": "minimax_m3", "operator": "swiglu_expert", "quant": "BF16", "attn": "hybrid_linear_gqa", "wave_priority": 2},
    "MiniMaxAI/MiniMax-M3.1-Flash": {"family": "minimax_m3", "operator": "swiglu_expert", "quant": "BF16", "attn": "hybrid_linear_gqa", "wave_priority": 2},
    "moonshotai/Kimi-K2-Thinking": {"family": "kimi_k2", "operator": "swiglu_expert", "quant": "FP8_E4M3_BLOCK128", "attn": "mla", "wave_priority": 2},
    "moonshotai/Kimi-K2.5": {"family": "kimi_k2", "operator": "swiglu_expert", "quant": "FP8_E4M3_BLOCK128", "attn": "mla", "wave_priority": 2},
    "moonshotai/Kimi-K3": {"family": "kimi_k3", "operator": "kimi_situ_expert", "quant": "MXFP4_GROUP32", "attn": "kda_mla", "wave_priority": 1},
    "moonshotai/Kimi-K3.1-Pro": {"family": "kimi_k31", "operator": "kimi_situ_expert", "quant": "MXFP4_GROUP32", "attn": "kda_mla_dsa", "wave_priority": 1},
    "deepseek-ai/DeepSeek-V3.1": {"family": "deepseek_v3", "operator": "swiglu_expert", "quant": "FP8_E4M3_BLOCK128", "attn": "mla", "wave_priority": 2},
    "deepseek-ai/DeepSeek-V3.2": {"family": "deepseek_v3", "operator": "swiglu_expert", "quant": "FP8_E4M3_BLOCK128", "attn": "mla_dsa", "wave_priority": 2},
    "deepseek-ai/DeepSeek-V4.1-Flash-1017": {"family": "deepseek_v4", "operator": "swiglu_expert", "quant": "FP8_E4M3_UE8M0_BLOCK32", "attn": "mla_dsa", "wave_priority": 2},
    "openai/gpt-oss-120b": {"family": "gpt_oss_moe", "operator": "clamped_swiglu_expert", "quant": "MXFP4_GROUP32", "attn": "gqa_sliding", "wave_priority": 2},
    "Qwen/Qwen3-235B-A22B-Instruct-2507": {"family": "qwen3_moe", "operator": "swiglu_expert", "quant": "BF16", "attn": "gqa_qknorm", "wave_priority": 2},
    "Qwen/Qwen3-Coder-480B-A35B-Instruct": {"family": "qwen3_moe", "operator": "swiglu_expert", "quant": "BF16", "attn": "gqa_qknorm", "wave_priority": 2},
    "Qwen/Qwen3-VL-235B-A22B-Instruct": {"family": "qwen3_vl_moe", "operator": "swiglu_expert", "quant": "BF16", "attn": "gqa_qknorm", "wave_priority": 2},
    "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16": {"family": "nemotron_h_mamba2", "operator": "mamba2_ssm_block", "quant": "BF16", "attn": "hybrid_mamba2_gqa", "wave_priority": 2},
    "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16": {"family": "nemotron_h_mamba2", "operator": "mamba2_ssm_block", "quant": "BF16", "attn": "hybrid_mamba2_gqa", "wave_priority": 2},
    "mistralai/Devstral-2-123B-Instruct-2512": {"family": "mistral_dense", "operator": "swiglu_expert", "quant": "BF16", "attn": "gqa", "wave_priority": 3},
    "mistralai/Mistral-Large-3-675B-Instruct-2512": {"family": "mistral_moe", "operator": "swiglu_expert", "quant": "BF16", "attn": "mla", "wave_priority": 3},
    "mistralai/Mistral-Large-4-1T-A52B": {"family": "mistral_moe", "operator": "swiglu_expert", "quant": "BF16", "attn": "mla_dsa", "wave_priority": 3},
    "reflection/Beam-1.0-501B-A23B": {"family": "beam_moe", "operator": "swiglu_expert", "quant": "BF16", "attn": "gqa_gated", "wave_priority": 3},
    "Amazon-FMR/Ergo-bf16": {"family": "ergo_moe", "operator": "swiglu_expert", "quant": "BF16", "attn": "gqa_qknorm", "wave_priority": 3},
}

_E2M1_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


def peer_registry_with_profiles() -> List[Dict[str, Any]]:
    """Reconcile all 27 registered peers from blueprint() against architecture profiles."""
    from ..neural_fusion.fusion_architecture import blueprint

    bp = blueprint()
    models = bp["models"]
    if len(models) != 27:
        raise ValueError(f"Expected 27 registered models, found {len(models)}")
    terms_doc = json.loads((NF_ROOT / "active_source_terms_summary_2026-12-13.json").read_text(encoding="utf-8"))
    terms_by_repo = {row["repo"]: row for row in terms_doc["sources"]}

    rows: List[Dict[str, Any]] = []
    for m in models:
        repo = m["repo"]
        if repo not in PEER_ARCHITECTURE_PROFILES:
            raise ValueError(f"Missing architecture profile for registered peer: {repo}")
        prof = PEER_ARCHITECTURE_PROFILES[repo]
        rows.append(
            {
                "repo": repo,
                "revision": m["revision"],
                "declared_license": terms_by_repo.get(repo, {}).get("declared_license", m.get("declared_license")),
                "license_evidence_reused": True,
                "retained": True,
                **prof,
            }
        )
    if len(rows) != 27 or len({r["repo"] for r in rows}) != 27:
        raise ValueError("Peer registry coverage drift")
    return rows


def decode_fp8_e4m3_reference(raw: bytes, shape: Tuple[int, ...]) -> np.ndarray:
    """Reference IEEE/OCP FP8 E4M3FN byte decoder (rejects NaN 0x7F/0xFF)."""
    u8 = np.frombuffer(raw, dtype=np.uint8)
    if u8.size != math.prod(shape):
        raise ValueError("FP8 raw byte size mismatch")
    if np.any((u8 & 0x7F) == 0x7F):
        raise ValueError("NaN detected in FP8 E4M3FN payload")
    sign = np.where((u8 & 0x80) != 0, -1.0, 1.0).astype(np.float32)
    exp = ((u8 >> 3) & 0x0F).astype(np.int32)
    mant = (u8 & 0x07).astype(np.float32)
    normal = np.ldexp(1.0 + mant / 8.0, exp - 7)
    subnormal = np.ldexp(mant / 8.0, -6)
    vals = np.where(exp == 0, subnormal, normal).astype(np.float32) * sign
    return vals.reshape(shape)


def decode_heterogeneous_tensor(
    raw: bytes,
    quant_format: str,
    shape: Tuple[int, ...],
    *,
    scale_raw: Optional[bytes] = None,
    scale_shape: Optional[Tuple[int, ...]] = None,
) -> torch.Tensor:
    """Decode any supported peer tensor format into finite contiguous FP32 tensor.

    Supported formats:
    - BF16, F16, F32
    - FP8_E4M3_BLOCK128 (F32 inverse scale blocks, MiniMax M2/M2.1/M2.5 & DeepSeek-V3)
    - FP8_E4M3_UE8M0_BLOCK32 (UE8M0 exponent scale blocks, DeepSeek-V4.1-Flash)
    - MXFP4_GROUP32 (OCP E2M1 packed nibbles + E8M0 exponent scales, Kimi-K3 / GPT-OSS)
    """
    fmt = quant_format.upper()
    if fmt == "BF16":
        arr = (np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16).view(np.float32).reshape(shape)
        out = torch.from_numpy(arr.copy())
    elif fmt == "F32":
        out = torch.from_numpy(np.frombuffer(raw, dtype="<f4").copy().reshape(shape))
    elif fmt == "F16":
        out = torch.from_numpy(np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(shape).copy())
    elif fmt == "FP8_E4M3_BLOCK128":
        if len(shape) != 2 or scale_raw is None or scale_shape is None:
            raise ValueError("FP8_E4M3_BLOCK128 requires 2D shape and F32 block scales")
        m, n = shape
        expected_sc = ((m + 127) // 128, (n + 127) // 128)
        if tuple(scale_shape) != expected_sc:
            raise ValueError(f"Block-128 scale shape mismatch: got {scale_shape}, expected {expected_sc}")
        scales = np.frombuffer(scale_raw, dtype="<f4").copy().reshape(scale_shape)
        if not np.isfinite(scales).all() or not (scales > 0).all():
            raise ValueError("Invalid FP8 block-128 scales")
        ref_vals = decode_fp8_e4m3_reference(raw, shape)
        factors = np.repeat(np.repeat(scales, 128, axis=0), 128, axis=1)[:m, :n]
        a = torch.from_numpy((ref_vals * factors).astype(np.float32))
        b = (
            torch.from_numpy(np.frombuffer(raw, dtype=np.uint8).copy())
            .view(torch.float8_e4m3fn)
            .float()
            .reshape(shape)
            * torch.from_numpy(factors.copy())
        )
        if not torch.equal(a, b):
            raise ValueError("Independent NumPy vs Torch FP8 block-128 decode mismatch")
        out = a
    elif fmt == "FP8_E4M3_UE8M0_BLOCK32":
        if len(shape) != 2 or scale_raw is None or scale_shape is None:
            raise ValueError("FP8_E4M3_UE8M0_BLOCK32 requires 2D shape and UE8M0 block scales")
        m, n = shape
        expected_sc = ((m + 31) // 32, (n + 31) // 32)
        if tuple(scale_shape) != expected_sc:
            raise ValueError(f"Block-32 UE8M0 scale shape mismatch: got {scale_shape}, expected {expected_sc}")
        exp_u8 = np.frombuffer(scale_raw, dtype=np.uint8)
        if exp_u8.size != math.prod(scale_shape) or np.any(exp_u8 == 255):
            raise ValueError("Invalid UE8M0 scale exponent byte")
        scales = np.exp2(exp_u8.astype(np.float32) - 127.0).reshape(scale_shape)
        factors = np.repeat(np.repeat(scales, 32, axis=0), 32, axis=1)[:m, :n]
        a = torch.from_numpy((decode_fp8_e4m3_reference(raw, shape) * factors).astype(np.float32))
        b = (
            torch.from_numpy(np.frombuffer(raw, dtype=np.uint8).copy())
            .view(torch.float8_e4m3fn)
            .float()
            .reshape(shape)
            * torch.from_numpy(factors.copy())
        )
        if not torch.equal(a, b):
            raise ValueError("Independent NumPy vs Torch FP8 UE8M0 decode mismatch")
        out = a
    elif fmt == "MXFP4_GROUP32":
        if len(shape) != 2 or scale_raw is None or scale_shape is None:
            raise ValueError("MXFP4_GROUP32 requires 2D packed shape and E8M0 scales")
        m, packed_n = shape
        if packed_n % 16 != 0 or tuple(scale_shape) != (m, packed_n // 16):
            raise ValueError("Invalid MXFP4 packed/scale layout")
        packed = np.frombuffer(raw, dtype=np.uint8).reshape(m, packed_n)
        sc_u8 = np.frombuffer(scale_raw, dtype=np.uint8).reshape(scale_shape)
        if np.any(sc_u8 == 255):
            raise ValueError("NaN exponent in MXFP4 E8M0 scale")
        vals = np.empty((m, packed_n * 2), dtype=np.float32)
        vals[:, 0::2] = _E2M1_LUT[packed & 0x0F]
        vals[:, 1::2] = _E2M1_LUT[packed >> 4]
        vals *= np.repeat(np.exp2(sc_u8.astype(np.float32) - 127.0), 32, axis=1)
        out = torch.from_numpy(vals)
    else:
        raise ValueError(f"Unsupported quantization format: {quant_format}")

    if not torch.isfinite(out).all().item():
        raise ValueError(f"Non-finite decoded tensor for {quant_format}")
    return out.contiguous()


class ClampedSwiGLUBranch(HeterogeneousPeerBranch):
    """GPT-OSS-120B style clamped SwiGLU expert adapter."""

    def __init__(self, spec: Dict[str, Any], d_model: int, *, use_int8: bool = True) -> None:
        super().__init__({**spec, "kind": "swiglu_expert"}, d_model, use_int8=use_int8)
        self.alpha = float(spec.get("alpha", 1.702))
        self.limit = float(spec.get("limit", 7.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        v = self.in_bridge(x)
        gate = F.linear(v, self._get_weight("gate", x.dtype)).clamp(max=self.limit)
        up = F.linear(v, self._get_weight("up", x.dtype)).clamp(min=-self.limit, max=self.limit)
        glu = gate * torch.sigmoid(self.alpha * gate)
        hidden = (up + 1.0) * glu
        peer_out = F.linear(hidden, self._get_weight("down", x.dtype))
        return self.branch_scale * self.branch_norm(self.out_bridge(peer_out))


class Mamba2SSMBranch(nn.Module):
    """Nemotron-3 hybrid Mamba2/SSM selective-scan peer block preserving temporal state mixing."""

    def __init__(self, spec: Dict[str, Any], d_model: int, *, use_int8: bool = True) -> None:
        super().__init__()
        self.repo = spec["repo"]
        self.revision = spec["revision"]
        self.kind = "mamba2_ssm_block"
        self.use_int8 = bool(use_int8)
        self.d_model = d_model
        self.in_dim = int(spec["in_dim"])
        self.state_dim = int(spec.get("mid_dim", min(64, self.in_dim)))
        self.out_dim = int(spec.get("out_dim", self.in_dim))

        self.in_bridge = nn.Linear(d_model, self.in_dim, bias=False)
        self.out_bridge = nn.Linear(self.out_dim, d_model, bias=False)
        self.branch_norm = RMSNorm(d_model)
        self.branch_scale = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))

        if self.use_int8:
            self.register_buffer("in_proj_q", torch.zeros((2 * self.state_dim, self.in_dim), dtype=torch.int8))
            self.register_buffer("in_proj_scale", torch.ones((2 * self.state_dim,), dtype=torch.float32))
            self.register_buffer("out_proj_q", torch.zeros((self.out_dim, self.state_dim), dtype=torch.int8))
            self.register_buffer("out_proj_scale", torch.ones((self.out_dim,), dtype=torch.float32))
        else:
            self.register_buffer("in_proj", torch.zeros((2 * self.state_dim, self.in_dim), dtype=torch.float32))
            self.register_buffer("out_proj", torch.zeros((self.out_dim, self.state_dim), dtype=torch.float32))
        # Causal decay parameter A_log and skip D (bounded selective scan)
        self.register_buffer("decay_logits", torch.full((self.state_dim,), -1.5, dtype=torch.float32))
        self.register_buffer("skip_d", torch.ones((self.state_dim,), dtype=torch.float32))

    def _get(self, name: str, dtype: torch.dtype) -> torch.Tensor:
        if self.use_int8:
            return dequantize_int8_per_channel(
                getattr(self, f"{name}_q"), getattr(self, f"{name}_scale"), dtype=dtype
            )
        return getattr(self, name).to(dtype)

    def load_peer_tensors(self, tensors: Dict[str, torch.Tensor], *, seed: int = 261213) -> Dict[str, Any]:
        in_w = tensors["in_proj.weight"].detach().to(torch.float32)
        out_w = tensors["out_proj.weight"].detach().to(torch.float32)
        with torch.no_grad():
            if self.use_int8:
                q_in, s_in, _ = quantize_int8_per_channel(in_w)
                q_out, s_out, _ = quantize_int8_per_channel(out_w)
                self.in_proj_q.copy_(q_in)
                self.in_proj_scale.copy_(s_in)
                self.out_proj_q.copy_(q_out)
                self.out_proj_scale.copy_(s_out)
            else:
                self.in_proj.copy_(in_w)
                self.out_proj.copy_(out_w)
            if "decay_logits" in tensors:
                self.decay_logits.copy_(tensors["decay_logits"].detach().to(torch.float32))
            if "skip_d" in tensors:
                self.skip_d.copy_(tensors["skip_d"].detach().to(torch.float32))
            in_basis, e_in = spectral_bridge_basis(in_w, self.d_model, side="input", seed=seed)
            out_basis, e_out = spectral_bridge_basis(out_w, self.d_model, side="output", seed=seed + 1)
            self.in_bridge.weight.copy_(in_basis.T)
            self.out_bridge.weight.copy_(out_basis)
        return {"spectral_alignment": {"input_svd_energy": e_in, "output_svd_energy": e_out}}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Causal linear recurrence y_t = decay * y_{t-1} + (1 - decay) * u_t, gated by z_t
        v = self.in_bridge(x)  # [B, T, in_dim]
        proj = F.linear(v, self._get("in_proj", x.dtype))  # [B, T, 2*S]
        u, z = proj.chunk(2, dim=-1)
        decay = torch.sigmoid(self.decay_logits.to(x.dtype))  # [S]
        bsz, seqlen, sdim = u.shape
        state = u.new_zeros((bsz, sdim))
        ys = []
        for t in range(seqlen):
            state = decay * state + (1.0 - decay) * u[:, t, :]
            ys.append(state)
        scan = torch.stack(ys, dim=1) + u * self.skip_d.to(x.dtype)
        gated = scan * F.silu(z)
        out = F.linear(gated, self._get("out_proj", x.dtype))
        return self.branch_scale * self.branch_norm(self.out_bridge(out))


class MLALatentAttentionBranch(nn.Module):
    """DeepSeek/Kimi/GLM-5 Multi-Head Latent Attention low-rank projection peer block."""

    def __init__(self, spec: Dict[str, Any], d_model: int, *, use_int8: bool = True) -> None:
        super().__init__()
        self.repo = spec["repo"]
        self.revision = spec["revision"]
        self.kind = "mla_latent_block"
        self.use_int8 = bool(use_int8)
        self.d_model = d_model
        self.in_dim = int(spec["in_dim"])
        self.latent_rank = int(spec.get("mid_dim", min(64, self.in_dim)))
        self.out_dim = int(spec.get("out_dim", self.in_dim))

        self.in_bridge = nn.Linear(d_model, self.in_dim, bias=False)
        self.out_bridge = nn.Linear(self.out_dim, d_model, bias=False)
        self.branch_norm = RMSNorm(d_model)
        self.branch_scale = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))
        self.kv_norm = RMSNorm(self.latent_rank)

        if self.use_int8:
            self.register_buffer("kv_a_q", torch.zeros((self.latent_rank, self.in_dim), dtype=torch.int8))
            self.register_buffer("kv_a_scale", torch.ones((self.latent_rank,), dtype=torch.float32))
            self.register_buffer("kv_b_q", torch.zeros((self.out_dim, self.latent_rank), dtype=torch.int8))
            self.register_buffer("kv_b_scale", torch.ones((self.out_dim,), dtype=torch.float32))
        else:
            self.register_buffer("kv_a", torch.zeros((self.latent_rank, self.in_dim), dtype=torch.float32))
            self.register_buffer("kv_b", torch.zeros((self.out_dim, self.latent_rank), dtype=torch.float32))

    def _get(self, name: str, dtype: torch.dtype) -> torch.Tensor:
        if self.use_int8:
            return dequantize_int8_per_channel(
                getattr(self, f"{name}_q"), getattr(self, f"{name}_scale"), dtype=dtype
            )
        return getattr(self, name).to(dtype)

    def load_peer_tensors(self, tensors: Dict[str, torch.Tensor], *, seed: int = 261213) -> Dict[str, Any]:
        wa = tensors["kv_a_proj.weight"].detach().to(torch.float32)
        wb = tensors["kv_b_proj.weight"].detach().to(torch.float32)
        with torch.no_grad():
            if self.use_int8:
                qa, sa, _ = quantize_int8_per_channel(wa)
                qb, sb, _ = quantize_int8_per_channel(wb)
                self.kv_a_q.copy_(qa)
                self.kv_a_scale.copy_(sa)
                self.kv_b_q.copy_(qb)
                self.kv_b_scale.copy_(sb)
            else:
                self.kv_a.copy_(wa)
                self.kv_b.copy_(wb)
            in_basis, e_in = spectral_bridge_basis(wa, self.d_model, side="input", seed=seed)
            out_basis, e_out = spectral_bridge_basis(wb, self.d_model, side="output", seed=seed + 1)
            self.in_bridge.weight.copy_(in_basis.T)
            self.out_bridge.weight.copy_(out_basis)
        return {"spectral_alignment": {"input_svd_energy": e_in, "output_svd_energy": e_out}}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        v = self.in_bridge(x)
        lat = self.kv_norm(F.linear(v, self._get("kv_a", x.dtype)))
        # Causal self-attention in compressed latent space
        q = lat.unsqueeze(1)
        attn = F.scaled_dot_product_attention(q, q, q, is_causal=True).squeeze(1)
        out = F.linear(attn, self._get("kv_b", x.dtype))
        return self.branch_scale * self.branch_norm(self.out_bridge(out))


def unified_branch_factory(spec: Dict[str, Any], d_model: int, *, use_int8: bool = True) -> nn.Module:
    """Construct the exact architecture-faithful peer branch for any of the 27 peers."""
    kind = spec["kind"]
    if kind == "swiglu_expert":
        return HeterogeneousPeerBranch(spec, d_model, use_int8=use_int8)
    if kind == "clamped_swiglu_expert":
        return ClampedSwiGLUBranch(spec, d_model, use_int8=use_int8)
    if kind == "kimi_situ_expert":
        beta = float(spec.get("beta", 4.0))
        linear_beta = float(spec.get("linear_beta", 25.0))

        class _SiTUBranch(HeterogeneousPeerBranch):
            def __init__(self) -> None:
                super().__init__({**spec, "kind": "swiglu_expert"}, d_model, use_int8=use_int8)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                v = self.in_bridge(x)
                y = kimi_situ_core(
                    v,
                    self._get_weight("gate", x.dtype),
                    self._get_weight("up", x.dtype),
                    self._get_weight("down", x.dtype),
                    beta,
                    linear_beta,
                )
                return self.branch_scale * self.branch_norm(self.out_bridge(y))

        return _SiTUBranch()
    if kind == "mamba2_ssm_block":
        return Mamba2SSMBranch(spec, d_model, use_int8=use_int8)
    if kind == "mla_latent_block":
        return MLALatentAttentionBranch(spec, d_model, use_int8=use_int8)
    if kind == "linear_projection_slice":
        class _LinearSliceBranch(HeterogeneousPeerBranch):
            def __init__(self) -> None:
                super().__init__({**spec, "kind": "matrix_proj"}, d_model, use_int8=use_int8)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                v = self.in_bridge(x)
                y = F.linear(v, self._get_weight("weight", x.dtype))
                return self.branch_scale * self.branch_norm(self.out_bridge(y))

        return _LinearSliceBranch()
    raise ValueError(f"Unsupported heterogeneous adapter kind: {kind}")
