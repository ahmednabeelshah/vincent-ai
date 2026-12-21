"""Mechanistic root-cause diagnostics for all four focus areas.

All measurements run on train/dev splits only (never tuning on held-out test).
"""
from __future__ import annotations

import math
import statistics
from typing import Dict, List, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from .fixture import (
    ANSWER_OFFSET,
    DOMAINS,
    RETENTION_DOMAIN,
    clone_frozen_parent,
    forward_last_logits,
    make_multi_panel,
    make_panel,
    seq_task_loss,
)
from .modules import AdaptivePeerBlockBank, flatten_grads


def diagnose_lm_head_bottleneck(
    parent: nn.Module,
    train_codes: torch.Tensor,
    dev_codes: torch.Tensor,
) -> Dict[str, object]:
    """Measure readout gradient dominance, embed/head alignment, effective rank, and linear-probe ceiling."""
    m = clone_frozen_parent(parent)
    m.requires_grad_(True)
    mx, my, _, _ = make_multi_panel(train_codes[:64])
    loss = seq_task_loss(m, mx, my)
    loss.backward()

    head_g = float(m.lm_head.weight.grad.norm().item()) if m.lm_head.weight.grad is not None else 0.0
    body_g_sq = 0.0
    layer_norms: Dict[str, float] = {"lm_head": head_g}
    for idx, layer in enumerate(m.layers):
        l_sq = sum(
            float(p.grad.square().sum().item())
            for p in layer.parameters()
            if p.grad is not None
        )
        layer_norms[f"layer_{idx}"] = math.sqrt(l_sq)
        body_g_sq += l_sq
    body_g = math.sqrt(max(body_g_sq, 1e-12))
    emb_g = float(m.embed.weight.grad.norm().item()) if m.embed.weight.grad is not None else 0.0
    layer_norms["embed"] = emb_g

    with torch.no_grad():
        ans_head = m.lm_head.weight[ANSWER_OFFSET : ANSWER_OFFSET + 4].float()
        ans_emb = m.embed.weight[ANSWER_OFFSET : ANSWER_OFFSET + 4].float()
        cos_diag = F.cosine_similarity(ans_head, ans_emb, dim=-1).mean().item()
        sv = torch.linalg.svdvals(ans_head)
        p_sv = (sv.square() / sv.square().sum().clamp_min(1e-12))
        eff_rank = float(torch.exp(-(p_sv * p_sv.clamp_min(1e-12).log()).sum()).item())

        # Fraction of task hidden variance lying inside rowspace(lm_head[32:36])
        dx, dy, _, _ = make_multi_panel(dev_codes)
        h_dev = m(dx)["hidden"][:, -1, :].float()
        _, _, vh = torch.linalg.svd(ans_head, full_matrices=False)
        proj = h_dev @ vh.T @ vh
        var_ratio = float(proj.square().sum().item() / h_dev.square().sum().clamp_min(1e-12).item())

    # Frozen-trunk optimal linear probe ceiling on dev (trained on train only!)
    with torch.no_grad():
        tx_all, ty_all, _, _ = make_multi_panel(train_codes)
        dx_all, dy_all, _, _ = make_multi_panel(dev_codes)
        h_tr = m(tx_all)["hidden"][:, -1, :].detach()
        h_dv = m(dx_all)["hidden"][:, -1, :].detach()
    probe = nn.Linear(h_tr.shape[-1], 4)
    opt = torch.optim.AdamW(probe.parameters(), lr=0.05)
    t_idx = ty_all - ANSWER_OFFSET
    d_idx = dy_all - ANSWER_OFFSET
    for _ in range(250):
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(probe(h_tr), t_idx).backward()
        opt.step()
    with torch.no_grad():
        probe_dev_acc = float((probe(h_dv).argmax(dim=-1) == d_idx).float().mean().item())
        parent_dev_acc = float(
            (forward_last_logits(m, dx_all)[:, ANSWER_OFFSET : ANSWER_OFFSET + 4].argmax(dim=-1) == d_idx)
            .float()
            .mean()
            .item()
        )

    return {
        "head_to_body_grad_ratio": head_g / max(body_g, 1e-12),
        "layer_grad_norms": layer_norms,
        "embed_head_answer_cosine": float(cos_diag),
        "answer_head_effective_rank": eff_rank,
        "task_hidden_variance_in_answer_head_subspace": var_ratio,
        "frozen_trunk_linear_probe_dev_acc": probe_dev_acc,
        "frozen_parent_dev_acc": parent_dev_acc,
        "readout_headroom_pp": 100.0 * (probe_dev_acc - parent_dev_acc),
    }


def diagnose_gradient_interference(
    model: nn.Module,
    params: Sequence[nn.Parameter],
    train_codes: torch.Tensor,
    ret_ce_codes: torch.Tensor,
) -> Dict[str, object]:
    """Measure cross-domain & task-vs-retention gradient cosine matrix, norms, and SGCA projection loss."""
    model.eval()
    vecs: List[torch.Tensor] = []
    norms: Dict[str, float] = {}
    names = list(DOMAINS) + ["retention"]
    for idx in range(len(DOMAINS) + 1):
        codes = ret_ce_codes[:64] if idx == RETENTION_DOMAIN else train_codes[:64]
        x, y, _ = make_panel(codes, idx)
        loss = seq_task_loss(model, x, y)
        grads = torch.autograd.grad(loss, params, allow_unused=True)
        flat = torch.cat(
            [torch.zeros_like(p).reshape(-1) if g is None else g.detach().reshape(-1) for p, g in zip(params, grads)]
        )
        vecs.append(flat)
        norms[names[idx]] = float(flat.norm().item())

    k = len(vecs)
    cos_mat: List[List[float]] = []
    conflict_pairs = 0
    total_pairs = 0
    for i in range(k):
        row: List[float] = []
        ni = max(float(vecs[i].norm().item()), 1e-12)
        for j in range(k):
            nj = max(float(vecs[j].norm().item()), 1e-12)
            c = float(torch.dot(vecs[i], vecs[j]).item() / (ni * nj))
            row.append(c)
            if i < j:
                total_pairs += 1
                if c < 0.0:
                    conflict_pairs += 1
        cos_mat.append(row)

    # Combined task gradient vs retention gradient + SGCA asymmetric PCGrad destruction ratio
    g_task = sum(vecs[: len(DOMAINS)]) / len(DOMAINS)
    g_ret = vecs[-1]
    t_n = max(float(g_task.norm().item()), 1e-12)
    r_n = max(float(g_ret.norm().item()), 1e-12)
    dot = float(torch.dot(g_task, g_ret).item())
    sgca_coef = min(dot, 0.0) / (r_n * r_n)
    g_sgca = (g_task - sgca_coef * g_ret) + g_ret
    sgca_task_alignment = float(torch.dot(g_sgca, g_task).item() / (t_n * t_n))
    ret_over_task_norm = r_n / t_n
    dom_norms = [norms[d] for d in DOMAINS]
    dom_shares = {d: norms[d] / max(sum(dom_norms), 1e-12) for d in DOMAINS}

    return {
        "names": names,
        "cosine_matrix": cos_mat,
        "pair_conflict_fraction": conflict_pairs / max(total_pairs, 1),
        "grad_norms": norms,
        "domain_grad_shares": dom_shares,
        "task_vs_retention_cosine": dot / (t_n * r_n),
        "retention_to_task_norm_ratio": ret_over_task_norm,
        "sgca_asym_pcgrad_task_alignment": sgca_task_alignment,
    }


def diagnose_adaptive_weighting(
    model: nn.Module,
    dev_codes: torch.Tensor,
) -> Dict[str, object]:
    """Measure gate utilization, saturation, routing entropy, and domain specialization purity."""
    banks: List[AdaptivePeerBlockBank] = [m for m in model.modules() if isinstance(m, AdaptivePeerBlockBank)]
    if not banks:
        return {"num_banks": 0}
    model.eval()
    purities: List[float] = []
    entropies: List[float] = []
    sat_fracs: List[float] = []
    mean_abs_gains: List[float] = []
    active_counts: List[float] = []

    with torch.no_grad():
        for b_idx, bank in enumerate(banks):
            dom_means: List[torch.Tensor] = []
            for d in range(len(DOMAINS)):
                dx, _, _ = make_panel(dev_codes, d)
                _ = model(dx)
                g = bank.last_gates
                if g is None:
                    continue
                g_last = g[:, -1, :].float()  # [N, num_blocks]
                dom_means.append(g_last.mean(dim=0))
                if bank.routing_mode == "contextual_sparse_top1":
                    p = g_last.clamp_min(1e-8)
                else:
                    p = g_last.abs() / g_last.abs().sum(dim=-1, keepdim=True).clamp_min(1e-8)
                nz = p.clamp_min(1e-8)
                ent = float((-(nz * nz.log()).sum(dim=-1)).mean().item() / math.log(g_last.shape[-1]))
                entropies.append(ent)
                mean_abs_gains.append(float(g_last.abs().mean().item()))
                if bank.routing_mode in ("static_orig", "contextual_orig"):
                    cap = 0.25 * 0.90
                    sat_fracs.append(float((g_last.abs() >= cap).float().mean().item()))
                elif bank.routing_mode == "contextual_unbounded":
                    cap = (bank.unbounded_scale + 0.1) * 0.90
                    sat_fracs.append(float((g_last.abs() >= cap).float().mean().item()))
                else:
                    sat_fracs.append(0.0)
                active_counts.append(float(bank.last_active_blocks))
            if len(dom_means) == len(DOMAINS):
                # Specialization purity: fraction of domains whose mean top-activated block matches domain idx
                mat = torch.stack(dom_means)  # [4, 4]
                purity = float((mat.argmax(dim=-1) == torch.arange(len(DOMAINS))).float().mean().item())
                purities.append(purity)

    return {
        "num_banks": len(banks),
        "mean_abs_gain": statistics.mean(mean_abs_gains) if mean_abs_gains else 0.0,
        "gate_entropy_norm": statistics.mean(entropies) if entropies else 0.0,
        "saturation_fraction": statistics.mean(sat_fracs) if sat_fracs else 0.0,
        "specialization_purity": statistics.mean(purities) if purities else 0.0,
        "active_blocks_eval": statistics.mean(active_counts) if active_counts else 0.0,
    }
