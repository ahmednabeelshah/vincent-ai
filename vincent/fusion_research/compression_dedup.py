"""Chunked exact tensor deduplication and low-information-loss mixed compression.

Realizes actual physical storage deduplication ONLY for bit-exact chunks in
matching semantic slots. Never auto-prunes approximate duplicates.
Implements group-wise INT8, packed 4-bit NormalFloat (NF4), and Low-Rank +
Quantized (LoQ) outlier-preserving compression with activation-distortion audits.
"""
from __future__ import annotations

import hashlib
import math
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch.nn import functional as F

# Standard 16-level NormalFloat-4 (NF4) quantiles in [-1, 1]
NF4_LEVELS = torch.tensor(
    [
        -1.0,
        -0.6961928009986877,
        -0.5250730514526367,
        -0.39491748809814453,
        -0.28444138169288635,
        -0.18477343022823334,
        -0.09105003625154495,
        0.0,
        0.07958029955625534,
        0.16093020141124725,
        0.24611230194568634,
        0.33791524171829224,
        0.44070982933044434,
        0.5626170039176941,
        0.7229568362236023,
        1.0,
    ],
    dtype=torch.float32,
)


class ChunkedTensorDeduplicator:
    """Content-addressed physical chunk store realizing exact lossless deduplication.

    Only chunks sharing the exact same semantic slot, dtype, and raw bytes are
    aliased to a single physical chunk entry. Every chunk hit is byte-verified
    against hash collisions.
    """

    def __init__(self, chunk_bytes: int = 1024 * 1024) -> None:
        if type(chunk_bytes) is not int or chunk_bytes < 64:
            raise ValueError("chunk_bytes must be an integer >= 64")
        self.chunk_bytes = chunk_bytes
        self.pool: Dict[str, bytes] = {}
        self.ref_counts: Dict[str, int] = {}
        self.records: Dict[str, Dict[str, Any]] = {}
        self.logical_bytes: int = 0
        self.physical_bytes: int = 0

    def register_tensor(self, tensor_id: str, tensor: torch.Tensor, semantic_slot: str) -> Dict[str, Any]:
        if not semantic_slot or not tensor_id:
            raise ValueError("tensor_id and semantic_slot are required")
        t = tensor.detach().cpu().contiguous()
        raw = bytes(t.view(torch.uint8).reshape(-1).numpy())
        dtype_str = str(t.dtype)
        shape = list(t.shape)

        chunk_keys: List[str] = []
        dedup_bytes = 0
        for offset in range(0, len(raw), self.chunk_bytes):
            chunk = raw[offset : offset + self.chunk_bytes]
            h = hashlib.sha256()
            h.update(f"{semantic_slot}|{dtype_str}|{len(chunk)}|".encode("utf-8"))
            h.update(chunk)
            key = h.hexdigest()
            self.logical_bytes += len(chunk)
            if key in self.pool:
                if self.pool[key] != chunk:
                    raise RuntimeError(f"Chunk SHA-256 collision on {semantic_slot}")
                self.ref_counts[key] += 1
                dedup_bytes += len(chunk)
            else:
                self.pool[key] = chunk
                self.ref_counts[key] = 1
                self.physical_bytes += len(chunk)
            chunk_keys.append(key)

        rec = {
            "tensor_id": tensor_id,
            "semantic_slot": semantic_slot,
            "shape": shape,
            "dtype": dtype_str,
            "total_bytes": len(raw),
            "dedup_bytes_saved": dedup_bytes,
            "chunk_keys": chunk_keys,
        }
        self.records[tensor_id] = rec
        return rec

    def reconstruct_tensor(self, tensor_id: str) -> torch.Tensor:
        rec = self.records[tensor_id]
        raw = b"".join(self.pool[k] for k in rec["chunk_keys"])
        dtype_map = {
            "torch.float32": torch.float32,
            "torch.float16": torch.float16,
            "torch.bfloat16": torch.bfloat16,
            "torch.int8": torch.int8,
            "torch.uint8": torch.uint8,
        }
        dt = dtype_map[rec["dtype"]]
        buf = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
        return buf.view(dt).reshape(rec["shape"]).clone()

    def summary(self) -> Dict[str, Any]:
        saved = self.logical_bytes - self.physical_bytes
        return {
            "tensors_stored": len(self.records),
            "unique_physical_chunks": len(self.pool),
            "logical_bytes": self.logical_bytes,
            "physical_bytes": self.physical_bytes,
            "physical_bytes_saved": saved,
            "dedup_ratio": (self.logical_bytes / max(self.physical_bytes, 1)) if self.logical_bytes else 1.0,
            "approximate_pruning_performed": False,
        }


def quantize_groupwise_int8(weight: torch.Tensor, group_size: int = 64) -> Dict[str, Any]:
    """Symmetric group-wise INT8 quantization for 2D matrices."""
    w = weight.detach().to(torch.float32).contiguous()
    if w.ndim != 2:
        raise ValueError("quantize_groupwise_int8 requires a 2D weight tensor")
    m, n = w.shape
    pad = (group_size - (n % group_size)) % group_size
    wp = F.pad(w, (0, pad)) if pad else w
    g = wp.view(m, -1, group_size)
    max_abs = g.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    scales = (max_abs / 127.0).squeeze(-1).contiguous()  # [m, n_groups]
    q = torch.clamp(torch.round(g / scales.unsqueeze(-1)), -127, 127).to(torch.int8).reshape(m, -1)[:, :n].contiguous()
    return {
        "format": "group_int8",
        "shape": [m, n],
        "group_size": group_size,
        "qweight": q,
        "scales": scales,
        "compressed_bytes": int(q.numel() + scales.numel() * 4),
    }


def dequantize_groupwise_int8(payload: Dict[str, Any], dtype: torch.dtype = torch.float32) -> torch.Tensor:
    q = payload["qweight"]
    scales = payload["scales"]
    m, n = payload["shape"]
    gs = payload["group_size"]
    pad = (gs - (n % gs)) % gs
    qp = F.pad(q, (0, pad)) if pad else q
    out = (qp.view(m, -1, gs).to(dtype) * scales.to(dtype).unsqueeze(-1)).reshape(m, -1)[:, :n]
    return out.contiguous()


def quantize_groupwise_nf4(weight: torch.Tensor, group_size: int = 64) -> Dict[str, Any]:
    """Packed 4-bit NormalFloat (NF4) group-wise quantization (2 values per uint8 byte)."""
    w = weight.detach().to(torch.float32).contiguous()
    if w.ndim != 2:
        raise ValueError("quantize_groupwise_nf4 requires a 2D weight tensor")
    if group_size % 2 != 0:
        raise ValueError("NF4 group_size must be even")
    m, n = w.shape
    pad = (group_size - (n % group_size)) % group_size
    wp = F.pad(w, (0, pad)) if pad else w
    g = wp.view(m, -1, group_size)
    absmax = g.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    normed = (g / absmax).clamp(-1.0, 1.0)
    levels = NF4_LEVELS.to(w.device)
    # Nearest NF4 bin index in [0, 15]
    idx = (normed.unsqueeze(-1) - levels).abs().argmin(dim=-1).to(torch.uint8).reshape(m, -1)
    # Pack pairs of 4-bit nibbles into uint8 bytes
    lo = idx[:, 0::2]
    hi = idx[:, 1::2]
    packed = (lo | (hi << 4)).contiguous()
    scales = absmax.squeeze(-1).contiguous()
    return {
        "format": "group_nf4",
        "shape": [m, n],
        "padded_cols": wp.shape[1],
        "group_size": group_size,
        "packed": packed,
        "scales": scales,
        "compressed_bytes": int(packed.numel() + scales.numel() * 4),
    }


def dequantize_groupwise_nf4(payload: Dict[str, Any], dtype: torch.dtype = torch.float32) -> torch.Tensor:
    packed = payload["packed"]
    scales = payload["scales"]
    m, n = payload["shape"]
    gs = payload["group_size"]
    levels = NF4_LEVELS.to(device=packed.device, dtype=dtype)
    lo = (packed & 0x0F).long()
    hi = (packed >> 4).long()
    idx = torch.empty((m, packed.shape[1] * 2), dtype=torch.long, device=packed.device)
    idx[:, 0::2] = lo
    idx[:, 1::2] = hi
    vals = levels[idx].view(m, -1, gs) * scales.to(dtype).unsqueeze(-1)
    return vals.reshape(m, -1)[:, :n].contiguous()


def compress_low_rank_plus_quantized(
    weight: torch.Tensor,
    *,
    rank: int = 8,
    quant_mode: str = "nf4",
    group_size: int = 64,
    seed: int = 261213,
) -> Dict[str, Any]:
    """LoQ (Low-Rank + Quantized) decomposition: W ≈ U_r @ V_r + Q(W - U_r @ V_r).

    Isolates high-magnitude singular outlier directions in FP16/FP32 low-rank factors
    before group-wise NF4/INT8 quantization to minimize functional information loss.
    """
    w = weight.detach().to(torch.float32).contiguous()
    if w.ndim != 2:
        raise ValueError("LoQ compression requires a 2D matrix")
    m, n = w.shape
    r = min(rank, m, n)
    if r > 0:
        torch.manual_seed(seed)
        q_dim = min(r + 6, m, n)
        u, s, v = torch.svd_lowrank(w, q=q_dim, niter=2)
        u_r = (u[:, :r] * s[:r].unsqueeze(0)).to(torch.float16).contiguous()  # [m, r]
        v_r = v[:, :r].T.to(torch.float16).contiguous()  # [r, n]
        low_rank_approx = u_r.float() @ v_r.float()
        residual = (w - low_rank_approx).contiguous()
    else:
        u_r = torch.empty((m, 0), dtype=torch.float16)
        v_r = torch.empty((0, n), dtype=torch.float16)
        residual = w

    if quant_mode == "nf4":
        q_res = quantize_groupwise_nf4(residual, group_size=group_size)
    elif quant_mode == "int8":
        q_res = quantize_groupwise_int8(residual, group_size=group_size)
    else:
        raise ValueError(f"Unsupported quant_mode: {quant_mode}")

    lr_bytes = int((u_r.numel() + v_r.numel()) * 2)
    fp32_bytes = int(w.numel() * 4)
    total_bytes = lr_bytes + q_res["compressed_bytes"]
    return {
        "format": f"loq_{quant_mode}",
        "rank": r,
        "u_fp16": u_r,
        "v_fp16": v_r,
        "residual_quant": q_res,
        "fp32_bytes": fp32_bytes,
        "compressed_bytes": total_bytes,
        "compression_ratio": fp32_bytes / max(total_bytes, 1),
    }


def decompress_low_rank_plus_quantized(payload: Dict[str, Any], dtype: torch.dtype = torch.float32) -> torch.Tensor:
    q_res = payload["residual_quant"]
    if q_res["format"] == "group_nf4":
        res = dequantize_groupwise_nf4(q_res, dtype=dtype)
    elif q_res["format"] == "group_int8":
        res = dequantize_groupwise_int8(q_res, dtype=dtype)
    else:
        raise ValueError(f"Unknown residual format: {q_res['format']}")
    if payload["rank"] > 0:
        lr = payload["u_fp16"].to(dtype) @ payload["v_fp16"].to(dtype)
        return (lr + res).contiguous()
    return res


def measure_compression_distortion(
    original: torch.Tensor,
    reconstructed: torch.Tensor,
    calibration_x: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    """Measure weight-space and functional activation-space distortion."""
    orig = original.detach().to(torch.float32)
    rec = reconstructed.detach().to(torch.float32)
    w_denom = float(torch.linalg.vector_norm(orig).item())
    w_rel_l2 = float(torch.linalg.vector_norm(orig - rec).item()) / max(w_denom, 1e-12)
    out = {
        "weight_rel_l2_error": w_rel_l2,
        "weight_max_abs_error": float((orig - rec).abs().max().item()),
    }
    if calibration_x is not None:
        x = calibration_x.detach().to(torch.float32)
        y_orig = F.linear(x, orig)
        y_rec = F.linear(x, rec)
        y_denom = float(torch.linalg.vector_norm(y_orig).item())
        out["activation_rel_l2_error"] = float(torch.linalg.vector_norm(y_orig - y_rec).item()) / max(y_denom, 1e-12)
        cos = F.cosine_similarity(y_orig.reshape(-1), y_rec.reshape(-1), dim=0).item()
        out["activation_cosine"] = float(cos)
    return out
