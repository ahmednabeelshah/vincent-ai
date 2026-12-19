# Vendored actual implementation. Source: vincent/neural_fusion/vincent_native/alignment_and_compression.py @ research/vincent-unified-native-20261219 (11b6371320d340593e0b06bd3ea1bd15edc9ce4b).
# Original SHA-256: 93243ada5661f8f48276e5dde7b982d067617cd8899c9608ad6d8ab701591af1. Import rewrites: none.
"""Mathematically justified tensor alignment, exact deduplication, and compression.

Strictly separates geometric metrics (exact bit equality, SVD subspace energy,
Grassmannian overlap, INT8 quantization error) from functional intelligence claims.
Never auto-prunes approximate duplicates.
"""
from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

from ..fusion_optimization import exact_equal, tensor_fingerprint


def exact_deduplicate_peers(payloads: Sequence[Any]) -> Dict[str, Any]:
    """Audit all peer tensors for bit-exact equality within matching semantic slots.

    Never removes approximate duplicates. Records exact byte savings only when
    slot schema and raw bits are provably identical.
    """
    seen: Dict[str, Tuple[str, Any, int]] = {}
    exact_matches: List[Dict[str, Any]] = []
    total_tensors = 0
    total_bytes = 0
    saved_bytes = 0

    for peer in payloads:
        for tname, tensor in peer.tensors.items():
            total_tensors += 1
            nbytes = int(tensor.numel() * tensor.element_size())
            total_bytes += nbytes
            semantic_slot = f"{peer.kind}:{tname}"
            fp = tensor_fingerprint(tensor.detach().cpu().contiguous(), semantic_slot)
            if fp in seen:
                prev_repo, prev_tensor, _ = seen[fp]
                if not exact_equal(prev_tensor, tensor):
                    raise RuntimeError(f"Fingerprint collision between {prev_repo} and {peer.repo}")
                saved_bytes += nbytes
                exact_matches.append(
                    {
                        "semantic_slot": semantic_slot,
                        "canonical_repo": prev_repo,
                        "duplicate_repo": peer.repo,
                        "fingerprint": fp,
                        "bytes": nbytes,
                    }
                )
            else:
                seen[fp] = (peer.repo, tensor, nbytes)

    return {
        "total_tensors_audited": total_tensors,
        "total_fp32_bytes": total_bytes,
        "exact_duplicate_count": len(exact_matches),
        "exact_duplicate_bytes_identified": saved_bytes,
        "physical_storage_savings_realized": 0,
        "exact_dedup_bytes_saved": 0,
        "exact_matches": exact_matches,
        "approximate_auto_pruning_performed": False,
    }


def spectral_bridge_basis(matrix, target_dim: int, *, side: str, seed: int = 261213):
    """Compute a deterministic SVD-aligned orthonormal bridge basis (target_dim x feat_dim)."""
    import torch

    if matrix.ndim != 2:
        raise ValueError("spectral_bridge_basis requires a 2D matrix")
    m, n = matrix.shape
    feat_dim = n if side == "input" else m
    r = min(target_dim, m, n)
    q = min(r + 8, m, n)

    torch.manual_seed(seed)
    w = matrix.detach().to(torch.float32)
    u, s, v = torch.svd_lowrank(w, q=q, niter=2)
    basis_full = v[:, :r].T if side == "input" else u[:, :r].T

    frob_sq = float((w * w).sum().item())
    captured_sq = float((s[:r] * s[:r]).sum().item())
    energy_ratio = min(1.0, captured_sq / frob_sq) if frob_sq > 0.0 else 0.0

    bridge = torch.zeros((target_dim, feat_dim), dtype=torch.float32)
    bridge[:r, :] = basis_full
    if r < target_dim:
        g = torch.Generator().manual_seed(seed + 17)
        rem = torch.randn((target_dim - r, feat_dim), generator=g, dtype=torch.float32)
        if r > 0:
            rem = rem - (rem @ basis_full.T) @ basis_full
        norms = rem.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        bridge[r:, :] = rem / norms

    return bridge.contiguous(), energy_ratio


def norm_spectral_bridge(norm_vec, target_dim: int, *, seed: int = 261213):
    """Build deterministic energy-weighted bridge for 1D peer normalization tensors."""
    import torch

    if norm_vec.ndim != 1:
        raise ValueError("norm_spectral_bridge requires a 1D tensor")
    h = norm_vec.shape[0]
    g = torch.Generator().manual_seed(seed)
    raw = torch.randn((target_dim, h), generator=g, dtype=torch.float32)
    profile = norm_vec.detach().to(torch.float32).abs()
    profile = profile / profile.mean().clamp_min(1e-6)
    weighted = raw * profile.unsqueeze(0)
    if target_dim <= h:
        q, _ = torch.linalg.qr(weighted.T, mode="reduced")
        bridge = q.T[:target_dim, :].contiguous()
    else:
        bridge = (weighted / weighted.norm(dim=-1, keepdim=True).clamp_min(1e-8)).contiguous()
    return bridge


def quantize_int8_per_channel(weight):
    """Symmetric per-output-channel INT8 quantization with measured reconstruction error."""
    import torch

    w = weight.detach().to(torch.float32).contiguous()
    if w.ndim == 2:
        max_abs = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-8)
        scale = (max_abs / 127.0).squeeze(1).contiguous()
        q = torch.clamp(torch.round(w / scale.unsqueeze(1)), -127, 127).to(torch.int8).contiguous()
        recon = q.to(torch.float32) * scale.unsqueeze(1)
    elif w.ndim == 1:
        max_abs = w.abs().amax().clamp_min(1e-8)
        scale = (max_abs / 127.0).reshape(1).contiguous()
        q = torch.clamp(torch.round(w / scale), -127, 127).to(torch.int8).contiguous()
        recon = q.to(torch.float32) * scale
    else:
        raise ValueError(f"Unsupported quantization rank: {w.ndim}")

    diff = w - recon
    denom = float(torch.linalg.vector_norm(w).item())
    rel_l2 = float(torch.linalg.vector_norm(diff).item()) / denom if denom > 0.0 else 0.0
    max_err = float(diff.abs().max().item()) if diff.numel() else 0.0
    return (
        q,
        scale,
        {
            "rel_l2_error": rel_l2,
            "max_abs_error": max_err,
            "fp32_bytes": w.numel() * 4,
            "int8_bytes": q.numel() + scale.numel() * 4,
        },
    )


def dequantize_int8_per_channel(q_weight, scale, dtype=None):
    """Exact dequantization matching quantize_int8_per_channel."""
    import torch

    out_dtype = dtype or torch.float32
    if q_weight.ndim == 2:
        return q_weight.to(out_dtype) * scale.to(out_dtype).unsqueeze(1)
    return q_weight.to(out_dtype) * scale.to(out_dtype)


def grassmann_subspace_audit(subspaces: Dict[str, Any]) -> Dict[str, Any]:
    """Measure pairwise subspace overlap (principal-angle mean cos^2) across peers."""
    import torch

    names = sorted(subspaces)
    if len(names) < 2:
        return {"pairs_checked": 0, "max_overlap": 0.0, "min_overlap": 0.0, "geometric_only": True}

    ortho = {}
    for name in names:
        mat = subspaces[name].detach().to(torch.float32)
        q, _ = torch.linalg.qr(mat, mode="reduced")
        ortho[name] = q

    overlaps = []
    max_pair = None
    max_val = -1.0
    min_val = 2.0
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = ortho[names[i]], ortho[names[j]]
            if a.shape[0] != b.shape[0]:
                continue
            s = torch.linalg.svdvals(a.T @ b)
            val = float((s * s).mean().item())
            overlaps.append(val)
            if val > max_val:
                max_val = val
                max_pair = [names[i], names[j]]
            if val < min_val:
                min_val = val

    return {
        "pairs_checked": len(overlaps),
        "mean_overlap": sum(overlaps) / len(overlaps) if overlaps else 0.0,
        "max_overlap": max_val if overlaps else 0.0,
        "min_overlap": min_val if overlaps else 0.0,
        "max_overlap_pair": max_pair,
        "geometric_only": True,
    }
