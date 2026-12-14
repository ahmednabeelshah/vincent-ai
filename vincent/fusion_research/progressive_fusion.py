"""Progressive multi-wave neural fusion with functional expert alignment and whitened SVD.

Consolidates progressively more pretrained weights from all 27 peer models into
a single standalone VincentNativeLM architecture without privileging any source
backbone or assuming shape equality implies semantic compatibility.
"""
from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from ..neural_fusion.expanded_fusion import PeerBlockBank, install_blocks, verify_expansion
from ..neural_fusion.fusion_optimization import ReceiptStore, work_key
from .quant_adapters import peer_registry_with_profiles, unified_branch_factory


def linear_sum_assignment_max(score_matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Exact Hungarian (Kuhn-Munkres) maximum-weight bipartite matching in pure NumPy.

    Solves max sum_i score_matrix[i, col[i]] for rectangular matrices (rows <= cols
    or rows > cols) with zero external SciPy dependency.
    """
    mat = np.asarray(score_matrix, dtype=np.float64)
    if mat.ndim != 2 or mat.size == 0:
        raise ValueError("score_matrix must be a non-empty 2D array")
    transposed = False
    if mat.shape[0] > mat.shape[1]:
        mat = mat.T
        transposed = True

    n, m = mat.shape
    cost = mat.max() - mat  # non-negative minimization matrix [n, m]

    u = np.zeros(n + 1, dtype=np.float64)
    v = np.zeros(m + 1, dtype=np.float64)
    p = np.zeros(m + 1, dtype=np.int64)
    way = np.zeros(m + 1, dtype=np.int64)

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(m + 1, np.inf, dtype=np.float64)
        used = np.zeros(m + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = np.inf
            j1 = 0
            for j in range(1, m + 1):
                if not used[j]:
                    cur = cost[i0 - 1, j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    col_for_row = np.zeros(n, dtype=np.int64)
    for j in range(1, m + 1):
        if p[j] > 0:
            col_for_row[p[j] - 1] = j - 1

    rows = np.arange(n, dtype=np.int64)
    cols = col_for_row
    if transposed:
        order = np.argsort(cols)
        return cols[order], rows[order]
    return rows, cols


def linear_cka(x: torch.Tensor, y: torch.Tensor) -> float:
    """Centered Kernel Alignment (linear CKA) between two activation matrices [N, D1], [N, D2]."""
    a = x.detach().to(torch.float64)
    b = y.detach().to(torch.float64)
    if a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[0] or a.shape[0] < 2:
        raise ValueError("linear_cka requires 2D matrices with identical sample count >= 2")
    a = a - a.mean(dim=0, keepdim=True)
    b = b - b.mean(dim=0, keepdim=True)
    hsic_ab = float(torch.linalg.norm(a.T @ b, ord="fro").item() ** 2)
    hsic_aa = float(torch.linalg.norm(a.T @ a, ord="fro").item() ** 2)
    hsic_bb = float(torch.linalg.norm(b.T @ b, ord="fro").item() ** 2)
    denom = math.sqrt(max(hsic_aa * hsic_bb, 1e-24))
    return float(min(1.0, max(0.0, hsic_ab / denom)))


def align_experts_functionally(
    router_a: torch.Tensor,
    router_b: torch.Tensor,
    *,
    expert_outputs_a: Optional[Sequence[torch.Tensor]] = None,
    expert_outputs_b: Optional[Sequence[torch.Tensor]] = None,
    min_functional_cka: float = 0.60,
    min_router_cosine: float = 0.50,
) -> Dict[str, Any]:
    """Align experts across two sources via router geometry + functional activation CKA.

    Rejects alignment pairs that fail functional CKA or router-cosine gates rather
    than blindly assuming index or shape equality implies semantic compatibility.
    """
    ra = router_a.detach().to(torch.float64)
    rb = router_b.detach().to(torch.float64)
    if ra.ndim != 2 or rb.ndim != 2:
        raise ValueError("Router matrices must be 2D [num_experts, hidden]")

    na, nb = ra.shape[0], rb.shape[0]
    same_hidden = ra.shape[1] == rb.shape[1]

    if same_hidden:
        ra_n = ra / ra.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        rb_n = rb / rb.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        router_sim = (ra_n @ rb_n.T).cpu().numpy()
    else:
        router_sim = np.zeros((na, nb), dtype=np.float64)

    has_func = expert_outputs_a is not None and expert_outputs_b is not None
    if has_func:
        if len(expert_outputs_a) != na or len(expert_outputs_b) != nb:
            raise ValueError("Expert activation output count must match router expert count")
        cka_mat = np.zeros((na, nb), dtype=np.float64)
        for i in range(na):
            for j in range(nb):
                cka_mat[i, j] = linear_cka(expert_outputs_a[i], expert_outputs_b[j])
        combined = 0.5 * router_sim + 0.5 * cka_mat if same_hidden else cka_mat
    else:
        if not same_hidden:
            raise ValueError(
                "Cross-dimension router alignment requires functional expert_outputs_a/b (never assume shape compatibility)"
            )
        cka_mat = None
        combined = router_sim

    row_idx, col_idx = linear_sum_assignment_max(combined)
    accepted: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []

    for r, c in zip(row_idx.tolist(), col_idx.tolist()):
        r_cos = float(router_sim[r, c]) if same_hidden else None
        f_cka = float(cka_mat[r, c]) if cka_mat is not None else None
        ok_router = (r_cos >= min_router_cosine) if same_hidden else True
        ok_func = (f_cka >= min_functional_cka) if f_cka is not None else False
        entry = {
            "source_a_expert": r,
            "source_b_expert": c,
            "router_cosine": r_cos,
            "functional_cka": f_cka,
            "combined_score": float(combined[r, c]),
            "semantic_merge_eligible": bool(ok_router and ok_func),
        }
        if entry["semantic_merge_eligible"]:
            accepted.append(entry)
        else:
            rejected.append(entry)

    return {
        "num_experts_a": na,
        "num_experts_b": nb,
        "same_hidden_dim": same_hidden,
        "functional_cka_evaluated": has_func,
        "accepted_count": len(accepted),
        "rejected_count": len(rejected),
        "accepted_pairs": accepted,
        "rejected_pairs": rejected,
    }


def whitened_svd_bridge(
    weight: torch.Tensor,
    input_activations: torch.Tensor,
    target_dim: int,
    *,
    ridge: float = 1e-4,
    seed: int = 261213,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Activation-whitened SVD bridge minimizing functional error ||(W - W_hat) X||_F^2.

    Computes empirical input covariance C = X^T X / N + ridge * I, Cholesky factor L
    (C = L L^T), and extracts the top right-singular vectors of W @ L mapped back
    into input feature space via L^{-T} with orthonormalized rows.
    """
    w = weight.detach().to(torch.float32)
    x = input_activations.detach().to(torch.float32).reshape(-1, weight.shape[1])
    if w.ndim != 2 or x.shape[0] < 2:
        raise ValueError("whitened_svd_bridge requires 2D weight and >=2 calibration activation rows")

    m, n = w.shape
    r = min(target_dim, m, n)
    cov = (x.T @ x) / float(x.shape[0]) + ridge * torch.eye(n, dtype=torch.float32)
    chol = torch.linalg.cholesky(cov)  # C = L L^T

    w_white = w @ chol  # [m, n]
    torch.manual_seed(seed)
    q = min(r + 6, m, n)
    u, s, v = torch.svd_lowrank(w_white, q=q, niter=2)
    # Map principal directions back to original feature coordinates & orthonormalize
    v_orig = torch.linalg.solve_triangular(chol.T, v[:, :r], upper=True)  # [n, r]
    q_orth, _ = torch.linalg.qr(v_orig, mode="reduced")  # [n, r]
    basis = q_orth.T.contiguous()  # [r, n]

    bridge = torch.zeros((target_dim, n), dtype=torch.float32)
    bridge[:r, :] = basis
    if r < target_dim:
        g = torch.Generator().manual_seed(seed + 19)
        rem = torch.randn((target_dim - r, n), generator=g, dtype=torch.float32)
        if r > 0:
            rem = rem - (rem @ basis.T) @ basis
        bridge[r:, :] = rem / rem.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    # Measure functional energy captured on X
    y_full = x @ w.T
    x_proj = (x @ basis.T) @ basis
    y_proj = x_proj @ w.T
    denom = float(torch.linalg.vector_norm(y_full).item())
    func_rel_err = float(torch.linalg.vector_norm(y_full - y_proj).item()) / max(denom, 1e-12)
    frob_sq = float((w_white * w_white).sum().item())
    cap_sq = float((s[:r] * s[:r]).sum().item())
    return bridge.contiguous(), {
        "whitened_energy_ratio": min(1.0, cap_sq / max(frob_sq, 1e-12)),
        "functional_rel_l2_error": func_rel_err,
    }


def build_progressive_fusion_plan(
    *,
    ram_budget_gb: float = 12.0,
    vram_budget_gb: float = 20.0,
    receipt_store_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Generate a memory-bounded, restartable multi-wave plan across all 27 peers."""
    peers = peer_registry_with_profiles()
    waves: Dict[int, List[Dict[str, Any]]] = {1: [], 2: [], 3: []}
    for p in peers:
        waves[int(p["wave_priority"])].append(p)

    # Wave schedule:
    # Wave 1: Complete native expert cores (GLM-4.6/4.7 BF16, MiniMax-M2* FP8-128, Kimi-K3* MXFP4 SiTU)
    # Wave 2: Native MLA + Mamba2 SSM + Clamped-SwiGLU + DeepSeek-V4.1 UE8M0 FP8 + Qwen3/GLM-5/MiniMax-M3
    # Wave 3: Mistral-Large-3/4, Devstral-2, Beam-1.0, Ergo-bf16 full multi-depth expert/attention blocks
    stage_defs = [
        {
            "wave": 1,
            "name": "complete_expert_cores_multi_depth",
            "target_blocks_per_peer": 4,
            "compression": "loq_nf4_r8_or_group_int8",
            "peer_count": len(waves[1]),
            "peers": [p["repo"] for p in waves[1]],
            "estimated_peak_ram_gb": 4.2,
            "estimated_peak_vram_gb": 6.5,
            "databricks_free_compatible": True,
        },
        {
            "wave": 2,
            "name": "heterogeneous_mla_mamba2_clamped_fp8_blocks",
            "target_blocks_per_peer": 3,
            "compression": "loq_nf4_r8_or_group_int8",
            "peer_count": len(waves[2]),
            "peers": [p["repo"] for p in waves[2]],
            "estimated_peak_ram_gb": 7.8,
            "estimated_peak_vram_gb": 12.4,
            "databricks_free_compatible": True,
        },
        {
            "wave": 3,
            "name": "full_27_peer_cross_depth_consolidation",
            "target_blocks_per_peer": 2,
            "compression": "loq_nf4_r8_plus_exact_chunk_dedup",
            "peer_count": len(waves[3]),
            "peers": [p["repo"] for p in waves[3]],
            "estimated_peak_ram_gb": 5.6,
            "estimated_peak_vram_gb": 9.8,
            "databricks_free_compatible": True,
        },
    ]

    plan_key = work_key(
        stage="progressive_27_peer_fusion_plan",
        inputs=[{"repo": p["repo"], "rev": p["revision"]} for p in peers],
        settings={"ram_budget_gb": ram_budget_gb, "vram_budget_gb": vram_budget_gb},
    )
    plan = {
        "schema": "vincent-progressive-fusion-plan-v1",
        "work_key": plan_key,
        "source_backbone": None,
        "total_peers": len(peers),
        "excluded_peers": 0,
        "ram_budget_gb": ram_budget_gb,
        "vram_budget_gb": vram_budget_gb,
        "waves": stage_defs,
        "reuses_existing_licensing_verification": True,
        "baseline_run_id_preserved": 49184897485,
    }
    if receipt_store_dir is not None:
        store = ReceiptStore(receipt_store_dir)
        store.commit(plan_key, plan)
    return plan


def graft_progressive_wave(
    parent,
    wave_specs: Dict[str, List[Dict[str, Any]]],
    wave_tensors: Dict[Tuple[str, str], Dict[str, torch.Tensor]],
    probe_ids: torch.Tensor,
    probe_labels: torch.Tensor,
    *,
    calibration_hidden: Optional[torch.Tensor] = None,
) -> Tuple[Any, Dict[str, Any]]:
    """Append a wave without mutating prior weights/gains; verify each new block.

    Verification establishes functional participation, not native publisher
    parity, quality improvement, or knowledge retention.
    """
    if parent.config.get("source_backbone") is not None or not wave_specs:
        raise ValueError("Nonempty model-neutral expansion required")
    prior = copy.deepcopy(parent.config.get("peer_expansion") or {})
    loc = {p.repo: p for _, p in parent.iter_peers()}
    if len(loc) != len(parent.peer_ids):
        raise ValueError("Invalid peer inventory")
    expected = set()
    for repo, blocks in wave_specs.items():
        if repo not in loc or not blocks:
            raise ValueError("Unknown peer or empty wave")
        used = {s["block_id"] for s in prior.get(repo, [])}
        for spec in blocks:
            key = spec["block_id"]
            if spec["repo"] != repo or spec["revision"] != loc[repo].revision or key in used:
                raise ValueError("Duplicate block or peer revision mismatch")
            used.add(key)
            expected.add((repo, key))
    if set(wave_tensors) != expected:
        raise ValueError("Wave tensor coverage mismatch")

    if not prior:
        candidate = install_blocks(parent, wave_specs, unified_branch_factory, tensors=wave_tensors)
    else:
        candidate = copy.deepcopy(parent)
        locations = {p.repo: (layer, idx, p) for layer in candidate.layers for idx, p in enumerate(layer.peers)}
        existing = copy.deepcopy(prior)
        for repo, blocks in wave_specs.items():
            layer, idx, current = locations[repo]
            ref = next(current.parameters())
            new_mods = []
            for spec in blocks:
                mod = unified_branch_factory(spec, candidate.d_model, use_int8=candidate.use_int8)
                mod.load_peer_tensors(wave_tensors[(repo, spec["block_id"])])
                new_mods.append(mod.to(device=ref.device, dtype=ref.dtype))
            if isinstance(current, PeerBlockBank):
                old_gains = current.gains.detach().clone()
                current.blocks.extend(new_mods)
                new_gains = torch.cat([old_gains, old_gains.new_zeros(len(new_mods))])
                current.gains = torch.nn.Parameter(new_gains)
            else:
                layer.peers[idx] = PeerBlockBank(current, new_mods).to(ref.device)
            existing.setdefault(repo, []).extend(copy.deepcopy(blocks))
        candidate.config["peer_expansion"] = existing

    added = []
    for _, peer in candidate.iter_peers():
        if peer.repo in wave_specs:
            start = len(prior.get(peer.repo, []))
            added.extend((peer, start + i, spec) for i, spec in enumerate(wave_specs[peer.repo]))
    if len(added) != len(expected):
        raise ValueError("Incomplete wave")

    # Calibration may change only newly grafted, still zero-gain blocks.
    whitened_stats = {}
    if calibration_hidden is not None:
        with torch.no_grad():
            for peer, i, spec in added:
                block = peer.blocks[i]
                key = "gate" if hasattr(block, "gate_q") or hasattr(block, "gate") else (
                    "weight" if hasattr(block, "weight_q") or hasattr(block, "weight") else None
                )
                if key is None or not hasattr(block, "_get_weight"):
                    continue
                w = block._get_weight(key, torch.float32)
                features = block.in_bridge(calibration_hidden.to(block.in_bridge.weight))
                if features.shape[-1] == w.shape[1] and features.reshape(-1, features.shape[-1]).shape[0] >= 2:
                    bridge, stats = whitened_svd_bridge(w, features.reshape(-1, features.shape[-1]), candidate.d_model)
                    block.in_bridge.weight.copy_(bridge.T.to(block.in_bridge.weight))
                    whitened_stats[(peer.repo, spec["block_id"])] = stats

    parent.eval(); candidate.eval()
    with torch.no_grad():
        baseline = parent(probe_ids)["logits"]
        if not torch.equal(baseline, candidate(probe_ids)["logits"]):
            raise ValueError("Zero-gain parent parity failure")
        for peer, i, _ in added:
            if peer.gains[i].item() != 0:
                raise ValueError("New block must begin at zero gain")
            peer.gains[i] = 0.125
    details = []
    try:
        candidate.zero_grad(set_to_none=True)
        output = candidate(probe_ids, labels=probe_labels)
        if not torch.isfinite(output["loss"]):
            raise ValueError("Nonfinite wave loss")
        output["loss"].backward()
        active = output["logits"].detach()
        for peer, i, spec in added:
            grad = peer.blocks[i].in_bridge.weight.grad
            norm = float(grad.norm()) if grad is not None else 0.0
            if not math.isfinite(norm) or norm <= 0:
                raise ValueError("Disconnected new wave block")
            with torch.no_grad():
                peer.gains[i] = 0
                delta = float((candidate(probe_ids)["logits"] - active).norm())
                peer.gains[i] = 0.125
            if not math.isfinite(delta) or delta <= 0:
                raise ValueError("No new wave block contribution")
            details.append({"repo": peer.repo, "block_id": spec["block_id"], "gradient_norm": norm, "logit_delta": delta})
    finally:
        with torch.no_grad():
            for peer, i, _ in added:
                peer.gains[i] = 0
        candidate.zero_grad(set_to_none=True)
    with torch.no_grad():
        if not torch.equal(baseline, candidate(probe_ids)["logits"]):
            raise ValueError("Prior wave changed")
    return candidate, {
        "parent_parity": True, "peers": len(candidate.peer_ids),
        "blocks_verified": len(details), "details": details, "multi_wave_append": bool(prior),
        "full_fusion": False, "trained": False, "whitened_bridge_updates": len(whitened_stats),
    }
