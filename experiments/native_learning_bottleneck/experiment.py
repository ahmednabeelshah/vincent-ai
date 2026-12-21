"""Five-seed CPU investigation of Vincent native learning bottlenecks.

Studies:
  A. LM-head bottleneck (exact 528 trainable params across all arms)
  B. Gradient propagation & interference (exact 528 trainable params)
  C. Adaptive neural weighting on specialized PeerBlockBank (exact 192 params
     for matched arms + unmatched CooperativeMoELayer reference)
  D. Native reasoning & computational knowledge acquisition (exact 528 params)
  E. Pre-declared combined native candidate (exact 528 params)

All experiments run deterministically on CPU with group-disjoint splits and
immutable parent weights. Zero private data, GPU, paid compute, or checkpoints.
"""
from __future__ import annotations

import copy
import json
import math
import os
import platform
import resource
import statistics
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from experiments.deepseek_cooperation.engine import CooperativeMoELayer
from .diagnostics import (
    diagnose_adaptive_weighting,
    diagnose_gradient_interference,
    diagnose_lm_head_bottleneck,
)
from .fixture import (
    ANSWER_OFFSET,
    BATCH_SIZE,
    DOMAINS,
    DONOR_STEPS,
    D_MODEL,
    LR,
    PARENT_STEPS,
    RETENTION_DOMAIN,
    SEEDS,
    TRAIN_STEPS,
    assert_parent_untouched,
    clone_frozen_parent,
    count_trainable,
    create_native_model,
    evaluate_all_domains,
    evaluate_all_domains_scratch,
    evaluate_panel,
    forward_last_logits,
    group_keys,
    make_group_disjoint_splits,
    make_multi_panel,
    make_panel,
    measure_latency_ms,
    measure_scratch_latency_ms,
    paired_group_bootstrap_ci95,
    paired_t_ci95,
    scratch_task_loss,
    seq_task_loss,
    snapshot_state,
    split_digest,
    split_retention_anchors,
    train_plain,
    trainable_params,
)
from .modules import (
    AdaptivePeerBlockBank,
    DeltaRMSNorm,
    LowRankLinear,
    combine_gradients,
    compute_retention_nullspace_projector,
    compute_retention_sensitivity_mask,
    fold_model_and_verify,
    unflatten_grads,
)

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)

RESULTS_PATH = Path(
    os.environ.get(
        "NLB_RESULTS_PATH",
        "docs/research_intelligence/ANTIGRAVITY_NATIVE_LEARNING_RESULTS_20261221.json",
    )
)
RECEIPT_PATH = Path(
    os.environ.get(
        "NLB_RECEIPT_PATH",
        "docs/research_intelligence/receipts/antigravity-native-learning-20261221.json",
    )
)


# ---------------------------------------------------------------------------
# Model adapter builders (all leave original parent buffers untouched)
# ---------------------------------------------------------------------------

def _wrap_body_single_l1(parent: nn.Module, rank: int, seed: int) -> Tuple[nn.Module, List[str], List[bool]]:
    m = clone_frozen_parent(parent)
    m.layers[1].attn.o_proj = LowRankLinear(m.layers[1].attn.o_proj, rank=rank, seed=seed)
    return m, ["layers.1.attn.o_proj.weight"], [False, False]


def _wrap_body_dist_l0_l1(parent: nn.Module, seed: int) -> Tuple[nn.Module, List[str], List[bool]]:
    m = clone_frozen_parent(parent)
    m.layers[0].attn.o_proj = LowRankLinear(m.layers[0].attn.o_proj, rank=5, seed=seed)
    m.layers[1].attn.o_proj = LowRankLinear(m.layers[1].attn.o_proj, rank=6, seed=seed + 1)
    return m, ["layers.0.attn.o_proj.weight", "layers.1.attn.o_proj.weight"], [False, False, False, False]


def _wrap_head_only(parent: nn.Module, rank: int, seed: int) -> Tuple[nn.Module, List[str], List[bool]]:
    m = clone_frozen_parent(parent)
    m.lm_head = LowRankLinear(m.lm_head, rank=rank, seed=seed)
    return m, ["lm_head.weight"], [True, True]


def _wrap_split_body_head(
    parent: nn.Module,
    seed: int,
    *,
    ret_proj: Optional[torch.Tensor] = None,
) -> Tuple[nn.Module, List[str], List[bool]]:
    """Exact 528 params: l1.o_proj r=5 (240) + lm_head r=3 (264) + final_norm delta (24)."""
    m = clone_frozen_parent(parent)
    m.layers[1].attn.o_proj = LowRankLinear(m.layers[1].attn.o_proj, rank=5, seed=seed)
    m.final_norm = DeltaRMSNorm(m.final_norm)
    m.lm_head = LowRankLinear(m.lm_head, rank=3, seed=seed + 2, input_projector=ret_proj)
    # Parameter traversal order: l1.o_proj (A,B), final_norm (delta), lm_head (A,B)
    readout_mask = [False, False, True, True, True]
    allowed = ["layers.1.attn.o_proj.weight", "final_norm.weight", "lm_head.weight"]
    return m, allowed, readout_mask


def _wrap_mlp_bridge_r3(parent: nn.Module, seed: int) -> Tuple[nn.Module, List[str], List[bool]]:
    """Exact 528 params: rank-3 low-rank adapters on peer 0 in/out bridges in layers 0 and 1."""
    m = clone_frozen_parent(parent)
    allowed: List[str] = []
    mask: List[bool] = []
    for l_idx in (0, 1):
        peer = m.layers[l_idx].peers[0]
        peer.in_bridge = LowRankLinear(peer.in_bridge, rank=3, seed=seed + l_idx * 10)
        peer.out_bridge = LowRankLinear(peer.out_bridge, rank=3, seed=seed + l_idx * 10 + 1)
        allowed.extend(
            [f"layers.{l_idx}.peers.0.in_bridge.weight", f"layers.{l_idx}.peers.0.out_bridge.weight"]
        )
        mask.extend([False, False, False, False])
    return m, allowed, mask


def _wrap_adaptive_bank(
    parent: nn.Module,
    specialists: Sequence[nn.Module],
    mode: str,
) -> Tuple[nn.Module, List[str]]:
    """Install real frozen specialist peer branches inside AdaptivePeerBlockBank on l0.p0 & l1.p0."""
    m = clone_frozen_parent(parent)
    for l_idx in (0, 1):
        base_peer = m.layers[l_idx].peers[0]
        blocks = [copy.deepcopy(spec.layers[l_idx].peers[0]) for spec in specialists]
        m.layers[l_idx].peers[0] = AdaptivePeerBlockBank(base_peer, blocks, width=D_MODEL, mode=mode)
    return m, []


def _wrap_cooperation_ref(parent: nn.Module, seed: int) -> Tuple[nn.Module, List[str]]:
    """Wrap layer 1 with the repository's existing CooperativeMoELayer (unmatched reference)."""
    m = clone_frozen_parent(parent)
    coop = CooperativeMoELayer(
        m.layers[1],
        workspace=12,
        rank=4,
        gate_hidden=8,
        seed=seed,
        mode="full",
    )
    m.layers[1] = coop
    return m, []


# ---------------------------------------------------------------------------
# Generic controlled training loop
# ---------------------------------------------------------------------------

def _train_arm(
    model: nn.Module,
    train_data: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ret_ce: Tuple[torch.Tensor, torch.Tensor],
    ret_kl: Tuple[torch.Tensor, torch.Tensor],
    old_ret_probs: torch.Tensor,
    *,
    seed: int,
    steps: int = TRAIN_STEPS,
    lr: float = LR,
    grad_mode: str = "plain_sum",
    balance_readout: bool = False,
    readout_mask: Optional[Sequence[bool]] = None,
    task_balance: bool = False,
    use_scratch: bool = False,
    teacher_logits: Optional[torch.Tensor] = None,
    kd_alpha: float = 0.0,
    sensitivity_mask: Optional[torch.Tensor] = None,
    dev_codes: Optional[torch.Tensor] = None,
    ret_ce_scratch: Optional[torch.Tensor] = None,
) -> Dict[str, object]:
    params = trainable_params(model)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    gen = torch.Generator().manual_seed(seed)

    tx, ty, ts, td = train_data
    ax, ay = ret_ce
    kx, _ = ret_kl
    n_tx, n_ax, n_kx = tx.shape[0], ax.shape[0], kx.shape[0]

    cosines: List[float] = []
    conflicts = 0
    retained_ratios: List[float] = []
    ro_body_ratios: List[float] = []
    dom_losses = torch.ones(len(DOMAINS), dtype=torch.float32)
    curve: List[Dict[str, object]] = []
    t0 = time.process_time()

    rmask = readout_mask if (balance_readout and readout_mask is not None and len(readout_mask) == len(params)) else None

    model.train()
    for step in range(steps):
        ix = torch.randint(n_tx, (BATCH_SIZE,), generator=gen)
        ai = torch.randint(n_ax, (BATCH_SIZE,), generator=gen)
        ki = torch.randint(n_kx, (BATCH_SIZE,), generator=gen)
        bx, by, bs, bd = tx[ix], ty[ix], ts[ix], td[ix]

        opt.zero_grad(set_to_none=True)

        # Primary task loss
        if use_scratch:
            task_loss = scratch_task_loss(model, bx, bs, by, scratch_weight=0.35)
        elif task_balance:
            # Inverse-loss dynamic domain balancing strictly on the current training minibatch.
            losses_d: List[torch.Tensor] = []
            present: List[int] = []
            for d_idx in range(len(DOMAINS)):
                dm = bd == d_idx
                if bool(dm.any()):
                    ld = seq_task_loss(model, bx[dm], by[dm])
                    losses_d.append(ld)
                    present.append(d_idx)
                    dom_losses[d_idx] = 0.85 * dom_losses[d_idx] + 0.15 * float(ld.detach().item())
            w_vals = torch.tensor([float(dom_losses[d_idx].item()) for d_idx in present], dtype=torch.float32)
            w_vals = (w_vals / w_vals.mean().clamp_min(1e-6)).clamp(0.5, 2.5)
            w_vals = w_vals / w_vals.sum()
            task_loss = sum(w * ld for w, ld in zip(w_vals.tolist(), losses_d))
        else:
            task_loss = seq_task_loss(model, bx, by)

        # Functional logit distillation (answer tokens 32..35 only, zero Procrustes MSE!)
        if teacher_logits is not None and kd_alpha > 0.0:
            stu_ans = forward_last_logits(model, bx)[:, ANSWER_OFFSET : ANSWER_OFFSET + 4]
            tch_probs = F.softmax(teacher_logits[ix], dim=-1)
            kd_loss = F.kl_div(F.log_softmax(stu_ans, dim=-1), tch_probs, reduction="batchmean")
            task_loss = (1.0 - kd_alpha) * task_loss + kd_alpha * kd_loss

        if not torch.isfinite(task_loss):
            raise RuntimeError(f"Nonfinite task loss at step {step}")

        tg = torch.autograd.grad(task_loss, params, allow_unused=True)
        tg_clean = [torch.zeros_like(p) if g is None else g for p, g in zip(params, tg)]

        if grad_mode == "no_retention":
            rg_clean = None
        else:
            if use_scratch and ret_ce_scratch is not None:
                # Pos 2 emits a scratch token (56..59); applying parent's answer-token KL at pos 2
                # would directly fight the scratch protocol. Anchor retention via scratch CE instead.
                ret_loss = scratch_task_loss(model, ax[ai], ret_ce_scratch[ai], ay[ai], scratch_weight=0.35)
            else:
                ce_ret = seq_task_loss(model, ax[ai], ay[ai])
                kl_ret = F.kl_div(
                    forward_last_logits(model, kx[ki]).log_softmax(dim=-1),
                    old_ret_probs[ki],
                    reduction="batchmean",
                )
                ret_loss = ce_ret + kl_ret
            rg = torch.autograd.grad(ret_loss, params, allow_unused=True)
            rg_clean = [torch.zeros_like(p) if g is None else g for p, g in zip(params, rg)]

        combined, stats = combine_gradients(
            grad_mode,
            tg_clean,
            rg_clean,
            sensitivity_mask=sensitivity_mask,
            params=params,
            readout_mask=rmask,
        )
        if grad_mode != "no_retention":
            cosines.append(stats["cosine"])
            conflicts += int(stats["conflict"])
            retained_ratios.append(stats["signal_retained_ratio"])
        if "readout_to_body_grad_ratio" in stats:
            ro_body_ratios.append(stats["readout_to_body_grad_ratio"])

        for p, g in zip(params, combined):
            if not torch.isfinite(g).all():
                raise RuntimeError(f"Nonfinite gradient at step {step}")
            p.grad = g.detach()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

        # Lightweight dev-only curve checkpointing (never reads test!)
        if dev_codes is not None and (step + 1) in (55, 110, 165, steps):
            snap = evaluate_all_domains_scratch(model, dev_codes) if use_scratch else evaluate_all_domains(model, dev_codes)
            curve.append(
                {
                    "step": step + 1,
                    "macro_reasoning": snap["macro_reasoning"],
                    "retention_reasoning": snap["retention_reasoning"],
                    "per_domain": {d: snap["per_domain"][d]["reasoning"] for d in DOMAINS},
                }
            )
            model.train()

    model.eval()
    return {
        "steps": steps,
        "trainable_params": count_trainable(model),
        "cpu_s": float(time.process_time() - t0),
        "mean_grad_cosine": statistics.mean(cosines) if cosines else None,
        "conflict_steps": conflicts,
        "grad_steps": len(cosines),
        "mean_signal_retained_ratio": statistics.mean(retained_ratios) if retained_ratios else None,
        "mean_readout_to_body_grad_ratio": statistics.mean(ro_body_ratios) if ro_body_ratios else None,
        "dev_curve": curve,
    }


def _train_specialists(
    parent: nn.Module,
    train_codes: torch.Tensor,
    dev_codes: torch.Tensor,
    test_codes: torch.Tensor,
    seed: int,
) -> Tuple[List[nn.Module], Dict[str, object]]:
    """Independently train 4 domain specialists (peer bridges/scales only, both layers)."""
    specialists: List[nn.Module] = []
    fit_stats: List[Dict[str, float]] = []
    for k in range(len(DOMAINS)):
        spec = clone_frozen_parent(parent)
        for l_idx in (0, 1):
            spec.layers[l_idx].peers[0].requires_grad_(True)
        tx, ty, _ = make_panel(train_codes, k)
        fit_stats.append(train_plain(spec, tx, ty, seed=seed + 500 + k, steps=DONOR_STEPS, lr=0.01))
        spec.requires_grad_(False)
        spec.eval()
        specialists.append(spec)

    oracle_test: List[List[float]] = []
    margins: List[float] = []
    for k in range(len(DOMAINS)):
        row: List[float] = []
        for j in range(len(DOMAINS)):
            x, y, _ = make_panel(test_codes, j)
            row.append(float(evaluate_panel(specialists[k], x, y)["reasoning"]))
        oracle_test.append(row)
        own = row[k]
        other_mean = statistics.mean(row[j] for j in range(len(DOMAINS)) if j != k)
        margins.append(own - other_mean)

    return specialists, {
        "oracle_test_matrix": oracle_test,
        "own_minus_other_margins": margins,
        "fit_stats": fit_stats,
        "qualified_min_margin_10pp": all(m >= 0.10 for m in margins),
    }


@torch.no_grad()
def _build_teacher_answer_logits(
    specialists: Sequence[nn.Module],
    train_data: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    """Compute strictly train-only oracle answer logits (tokens 32..35) for functional KD."""
    tx, _, _, td = train_data
    out = torch.zeros((tx.shape[0], 4), dtype=torch.float32)
    for k, spec in enumerate(specialists):
        mask = td == k
        if bool(mask.any()):
            z = forward_last_logits(spec, tx[mask])[:, ANSWER_OFFSET : ANSWER_OFFSET + 4]
            out[mask] = z.detach()
    return out


def _measure_step0_block_grad(parent: nn.Module, specialists: Sequence[nn.Module], train_codes: torch.Tensor, mode: str) -> Dict[str, float]:
    """Check whether step-0 gradients flow into underlying specialist blocks or hit a gains=0 saddle point."""
    m, _ = _wrap_adaptive_bank(parent, specialists, mode)
    # Temporarily enable grad on specialist block 0 of layer 1 to measure dead-start Jacobian.
    bank = m.layers[1].peers[0]
    blk_params = [p for p in bank.blocks[0].parameters()]
    for p in blk_params:
        p.requires_grad_(True)
    tx, ty, _ = make_panel(train_codes[:32], 0)
    loss = seq_task_loss(m, tx, ty)
    loss.backward()
    blk_norm = math.sqrt(sum(float(p.grad.square().sum().item()) for p in blk_params if p.grad is not None))
    ctrl_norm = float(bank.weight_controller.grad.norm().item()) if bank.weight_controller.grad is not None else 0.0
    return {"step0_block_grad_norm": blk_norm, "step0_controller_grad_norm": ctrl_norm}


def _record_arm(
    name: str,
    model: nn.Module,
    parent_state: Dict[str, torch.Tensor],
    train_info: Dict[str, object],
    test_codes: torch.Tensor,
    sample_x: torch.Tensor,
    *,
    allowed_changed_keys: Sequence[str] = (),
    verify_fold: bool = False,
    record_adaptive: bool = False,
    dev_codes: Optional[torch.Tensor] = None,
    donor_dependent_at_inference: bool = False,
    use_scratch_eval: bool = False,
) -> Dict[str, object]:
    ev = evaluate_all_domains_scratch(model, test_codes) if use_scratch_eval else evaluate_all_domains(model, test_codes)
    lat_fn = measure_scratch_latency_ms if use_scratch_eval else measure_latency_ms
    latency_ms = lat_fn(model, sample_x)
    fold_info: Optional[Dict[str, object]] = None
    if verify_fold:
        folded, fold_info = fold_model_and_verify(
            model,
            parent_state,
            sample_x[:8],
            allowed_changed_keys=allowed_changed_keys,
        )
        latency_ms = lat_fn(folded, sample_x)
    adaptive_info = diagnose_adaptive_weighting(model, dev_codes) if (record_adaptive and dev_codes is not None) else None

    return {
        "arm": name,
        "trainable_params": train_info["trainable_params"],
        "cpu_s": train_info["cpu_s"],
        "latency_ms": latency_ms,
        "donor_dependent_at_inference": donor_dependent_at_inference,
        "macro_reasoning": ev["macro_reasoning"],
        "macro_exact": ev["macro_exact"],
        "macro_ce": ev["macro_ce"],
        "prior_entropy": ev["prior_entropy"],
        "retention_reasoning": ev["retention_reasoning"],
        "retention_exact": ev["retention_exact"],
        "retention_ce": ev["retention_ce"],
        "per_domain": ev["per_domain"],
        "reasoning_bits_by_domain": ev["reasoning_bits_by_domain"],
        "exact_bits_by_domain": ev["exact_bits_by_domain"],
        "retention_bits": ev["retention_bits"],
        "mean_grad_cosine": train_info["mean_grad_cosine"],
        "conflict_steps": train_info["conflict_steps"],
        "grad_steps": train_info["grad_steps"],
        "mean_signal_retained_ratio": train_info["mean_signal_retained_ratio"],
        "mean_readout_to_body_grad_ratio": train_info["mean_readout_to_body_grad_ratio"],
        "dev_curve": train_info["dev_curve"],
        "fold": fold_info,
        "adaptive": adaptive_info,
    }


def run_seed(seed: int) -> Dict[str, object]:
    tr, dv, te = make_group_disjoint_splits()
    ret_ce_codes, ret_kl_codes = split_retention_anchors(tr)

    train_data = make_multi_panel(tr)
    ax, ay, a_s = make_panel(ret_ce_codes, RETENTION_DOMAIN)
    kx, ky, _ = make_panel(ret_kl_codes, RETENTION_DOMAIN)
    rx_tr, ry_tr, _ = make_panel(tr, RETENTION_DOMAIN)

    # Pretrain immutable native parent on retention task only.
    parent = create_native_model(seed)
    pre_stats = train_plain(parent, rx_tr, ry_tr, seed=seed + 100, steps=PARENT_STEPS, lr=LR)
    parent.requires_grad_(False)
    parent.eval()
    parent_state = snapshot_state(parent)

    with torch.no_grad():
        old_ret_probs = forward_last_logits(parent, kx).softmax(dim=-1)

    sample_x, _, _ = make_panel(te[:16], 0)
    lm_diag = diagnose_lm_head_bottleneck(parent, tr, dv)

    # Nullspace projector computed strictly from retention-train hidden states.
    ret_null_proj, ret_null_info = compute_retention_nullspace_projector(parent, rx_tr)

    # Train 4 domain specialists (used in Study C, Study D KD, and Study E).
    specialists, spec_diag = _train_specialists(parent, tr, dv, te, seed)
    teacher_logits = _build_teacher_answer_logits(specialists, train_data)

    # Measure initial gradient interference on the distributed body adapter.
    m_diag, _, _ = _wrap_body_dist_l0_l1(parent, seed + 10)
    grad_diag = diagnose_gradient_interference(m_diag, trainable_params(m_diag), tr, ret_ce_codes)

    arms: Dict[str, Dict[str, object]] = {}

    # Baseline (frozen parent, 0 steps)
    base_ev = evaluate_all_domains(parent, te)
    arms["native_baseline"] = {
        "arm": "native_baseline",
        "trainable_params": 0,
        "cpu_s": 0.0,
        "latency_ms": measure_latency_ms(parent, sample_x),
        "donor_dependent_at_inference": False,
        "macro_reasoning": base_ev["macro_reasoning"],
        "macro_exact": base_ev["macro_exact"],
        "macro_ce": base_ev["macro_ce"],
        "prior_entropy": base_ev["prior_entropy"],
        "retention_reasoning": base_ev["retention_reasoning"],
        "retention_exact": base_ev["retention_exact"],
        "retention_ce": base_ev["retention_ce"],
        "per_domain": base_ev["per_domain"],
        "reasoning_bits_by_domain": base_ev["reasoning_bits_by_domain"],
        "exact_bits_by_domain": base_ev["exact_bits_by_domain"],
        "retention_bits": base_ev["retention_bits"],
        "mean_grad_cosine": None,
        "conflict_steps": 0,
        "grad_steps": 0,
        "mean_signal_retained_ratio": None,
        "mean_readout_to_body_grad_ratio": None,
        "dev_curve": [],
        "fold": None,
        "adaptive": None,
    }

    # --- Study A: LM-Head Bottleneck (all exact 528 params) ---
    study_a_specs = [
        ("a_body_only_r11", lambda: _wrap_body_single_l1(parent, 11, seed + 11), False),
        ("a_head_only_r6_naive", lambda: _wrap_head_only(parent, 6, seed + 12), False),
        ("a_split_body_head_naive", lambda: _wrap_split_body_head(parent, seed + 13), False),
        ("a_split_body_head_bal_only", lambda: _wrap_split_body_head(parent, seed + 13), True),
        ("a_split_body_head_nullspace_bal", lambda: _wrap_split_body_head(parent, seed + 13, ret_proj=ret_null_proj), True),
        ("a_dist_body_only_l0_l1", lambda: _wrap_body_dist_l0_l1(parent, seed + 14), False),
    ]
    for name, builder, bal in study_a_specs:
        m, allowed, rmask = builder()
        assert count_trainable(m) == 528, f"{name} param mismatch: {count_trainable(m)}"
        info = _train_arm(
            m, train_data, (ax, ay), (kx, ky), old_ret_probs,
            seed=seed + 1000, grad_mode="plain_sum", balance_readout=bal, readout_mask=rmask,
        )
        arms[name] = _record_arm(name, m, parent_state, info, te, sample_x, allowed_changed_keys=allowed, verify_fold=True)

    # --- Study B: Gradient Propagation & Interference (all exact 528 params) ---
    m_sens, allowed_sens, _ = _wrap_body_dist_l0_l1(parent, seed + 14)
    sens_mask = compute_retention_sensitivity_mask(m_sens, trainable_params(m_sens), ax, ay, strength=4.0)
    study_b_specs = [
        ("b_no_retention", "no_retention", False, None),
        ("b_plain_sum", "plain_sum", False, None),
        ("b_sgca_asym_pcgrad", "sgca_asym_pcgrad", False, None),
        ("b_norm_matched_dual_cone", "norm_matched_dual_cone", False, None),
        ("b_sensitivity_orthogonal_mask", "sensitivity_orthogonal_mask", False, sens_mask),
        ("b_task_balanced_dual_cone", "norm_matched_dual_cone", True, None),
    ]
    for name, gmode, tbal, smask in study_b_specs:
        m, allowed, _ = _wrap_body_dist_l0_l1(parent, seed + 14)
        assert count_trainable(m) == 528
        info = _train_arm(
            m, train_data, (ax, ay), (kx, ky), old_ret_probs,
            seed=seed + 2000, grad_mode=gmode, task_balance=tbal, sensitivity_mask=smask,
        )
        arms[name] = _record_arm(name, m, parent_state, info, te, sample_x, allowed_changed_keys=allowed, verify_fold=True)

    # --- Study C: Adaptive Neural Weighting (matched 192 params + cooperation ref) ---
    step0_grads: Dict[str, Dict[str, float]] = {}
    m_c_nat, allowed_cnat, _ = _wrap_body_single_l1(parent, 4, seed + 30)
    assert count_trainable(m_c_nat) == 192
    info_cnat = _train_arm(m_c_nat, train_data, (ax, ay), (kx, ky), old_ret_probs, seed=seed + 3000, grad_mode="plain_sum")
    arms["c_native_only_r4"] = _record_arm(
        "c_native_only_r4", m_c_nat, parent_state, info_cnat, te, sample_x,
        allowed_changed_keys=allowed_cnat, verify_fold=True,
    )

    for mode in ("static_orig", "contextual_orig", "contextual_unbounded", "contextual_sparse_top1"):
        name = f"c_wc_{mode}"
        step0_grads[name] = _measure_step0_block_grad(parent, specialists, tr, mode)
        m_c, _ = _wrap_adaptive_bank(parent, specialists, mode)
        assert count_trainable(m_c) == 192, f"{name} param mismatch: {count_trainable(m_c)}"
        info_c = _train_arm(m_c, train_data, (ax, ay), (kx, ky), old_ret_probs, seed=seed + 3000, grad_mode="plain_sum")
        arms[name] = _record_arm(
            name, m_c, parent_state, info_c, te, sample_x,
            verify_fold=False, record_adaptive=True, dev_codes=dv, donor_dependent_at_inference=True,
        )

    m_coop, _ = _wrap_cooperation_ref(parent, seed + 35)
    info_coop = _train_arm(m_coop, train_data, (ax, ay), (kx, ky), old_ret_probs, seed=seed + 3000, grad_mode="plain_sum")
    arms["c_cooperation_ref"] = _record_arm(
        "c_cooperation_ref", m_coop, parent_state, info_coop, te, sample_x,
        verify_fold=False, donor_dependent_at_inference=True,
    )

    # --- Study D: Native Reasoning & Computational Knowledge Acquisition (exact 528 params) ---
    study_d_specs = [
        ("d_native_single_l1", lambda: _wrap_body_single_l1(parent, 11, seed + 41), False, False, None, 0.0),
        ("d_native_dist_l0_l1", lambda: _wrap_body_dist_l0_l1(parent, seed + 42), False, False, None, 0.0),
        ("d_native_mlp_bridge", lambda: _wrap_mlp_bridge_r3(parent, seed + 43), False, False, None, 0.0),
        ("d_native_task_balanced", lambda: _wrap_body_dist_l0_l1(parent, seed + 42), True, False, None, 0.0),
        ("d_native_two_step_scratch", lambda: _wrap_body_dist_l0_l1(parent, seed + 42), False, True, None, 0.0),
        ("d_teacher_logit_kd", lambda: _wrap_body_dist_l0_l1(parent, seed + 42), False, False, teacher_logits, 0.5),
    ]
    for name, builder, tbal, uscr, tlog, kda in study_d_specs:
        m, allowed, _ = builder()
        assert count_trainable(m) == 528, f"{name} param mismatch: {count_trainable(m)}"
        info = _train_arm(
            m, train_data, (ax, ay), (kx, ky), old_ret_probs,
            seed=seed + 4000, grad_mode="plain_sum", task_balance=tbal,
            use_scratch=uscr, teacher_logits=tlog, kd_alpha=kda, dev_codes=dv,
            ret_ce_scratch=a_s if uscr else None,
        )
        arms[name] = _record_arm(
            name, m, parent_state, info, te, sample_x,
            allowed_changed_keys=allowed, verify_fold=True, use_scratch_eval=uscr,
        )

    # --- Study E: Pre-declared Combined Corrected Native Candidate (exact 528 params) ---
    m_e, allowed_e, rmask_e = _wrap_split_body_head(parent, seed + 50, ret_proj=ret_null_proj)
    assert count_trainable(m_e) == 528
    info_e = _train_arm(
        m_e, train_data, (ax, ay), (kx, ky), old_ret_probs,
        seed=seed + 5000, grad_mode="norm_matched_dual_cone", balance_readout=True,
        readout_mask=rmask_e, task_balance=True, teacher_logits=teacher_logits, kd_alpha=0.5, dev_codes=dv,
    )
    arms["e_combined_corrected"] = _record_arm(
        "e_combined_corrected", m_e, parent_state, info_e, te, sample_x,
        allowed_changed_keys=allowed_e, verify_fold=True,
    )

    # Confirm original parent state dictionary was never mutated.
    assert_parent_untouched(parent_state, parent.state_dict())

    return {
        "seed": seed,
        "parent_pretrain": pre_stats,
        "lm_head_diagnostics": lm_diag,
        "nullspace_projector": ret_null_info,
        "gradient_interference_diagnostics": grad_diag,
        "specialist_diagnostics": spec_diag,
        "adaptive_step0_gradients": step0_grads,
        "arms": arms,
    }


def _evaluate_comparison(
    seed_records: Sequence[Dict[str, object]],
    cand: str,
    ctrl: str,
    test_codes: torch.Tensor,
) -> Dict[str, object]:
    r_deltas = [float(sr["arms"][cand]["macro_reasoning"]) - float(sr["arms"][ctrl]["macro_reasoning"]) for sr in seed_records]
    e_deltas = [float(sr["arms"][cand]["macro_exact"]) - float(sr["arms"][ctrl]["macro_exact"]) for sr in seed_records]
    c_ret = statistics.mean(float(sr["arms"][cand]["retention_reasoning"]) for sr in seed_records)
    k_ret = statistics.mean(float(sr["arms"][ctrl]["retention_reasoning"]) for sr in seed_records)
    t_ci = paired_t_ci95(r_deltas)
    b_ci = paired_group_bootstrap_ci95(
        [sr["arms"][cand]["reasoning_bits_by_domain"] for sr in seed_records],
        [sr["arms"][ctrl]["reasoning_bits_by_domain"] for sr in seed_records],
        test_codes,
    )
    ret_ratio = c_ret / max(k_ret, 1e-6)
    exact_delta = statistics.mean(e_deltas)

    checks = {
        "gain_ge_3pp": t_ci["mean"] >= 0.03,
        "t_ci_lower_gt_0": t_ci["lower"] > 0.0,
        "group_boot_lower_gt_0": b_ci["lower"] > 0.0,
        "positive_seeds_ge_4": t_ci["positive_seeds"] >= 4,
        "retention_ge_95pct_ctrl": ret_ratio >= 0.95,
        "exact_reg_le_1pp": exact_delta >= -0.01,
    }
    if all(checks.values()):
        verdict = "ACCEPTED"
    elif t_ci["mean"] > 0.0 and t_ci["lower"] <= 0.0:
        verdict = "INCONCLUSIVE"
    else:
        verdict = "REJECTED"

    return {
        "candidate": cand,
        "control": ctrl,
        "reasoning_deltas": r_deltas,
        "paired_t_ci95": t_ci,
        "group_bootstrap_ci95": b_ci,
        "exact_delta_mean": exact_delta,
        "retention_ratio_vs_ctrl": ret_ratio,
        "checks": checks,
        "verdict": verdict,
    }


def _aggregate_arms(seed_records: Sequence[Dict[str, object]]) -> Dict[str, Dict[str, object]]:
    arm_names = list(seed_records[0]["arms"].keys())
    out: Dict[str, Dict[str, object]] = {}
    for name in arm_names:
        rows = [sr["arms"][name] for sr in seed_records]
        per_dom = {
            d: statistics.mean(float(r["per_domain"][d]["reasoning"]) for r in rows)
            for d in DOMAINS
        }
        cos_vals = [float(r["mean_grad_cosine"]) for r in rows if r["mean_grad_cosine"] is not None]
        sig_vals = [float(r["mean_signal_retained_ratio"]) for r in rows if r["mean_signal_retained_ratio"] is not None]
        ro_vals = [float(r["mean_readout_to_body_grad_ratio"]) for r in rows if r["mean_readout_to_body_grad_ratio"] is not None]
        fold_errs = [float(r["fold"]["max_abs_logit_error"]) for r in rows if r["fold"] is not None]
        adaptive_rows = [r["adaptive"] for r in rows if r["adaptive"] is not None]
        out[name] = {
            "trainable_params": rows[0]["trainable_params"],
            "donor_dependent_at_inference": rows[0]["donor_dependent_at_inference"],
            "macro_reasoning_mean": statistics.mean(float(r["macro_reasoning"]) for r in rows),
            "macro_reasoning_sd": statistics.stdev(float(r["macro_reasoning"]) for r in rows),
            "macro_exact_mean": statistics.mean(float(r["macro_exact"]) for r in rows),
            "macro_ce_mean": statistics.mean(float(r["macro_ce"]) for r in rows),
            "prior_entropy_mean": statistics.mean(float(r["prior_entropy"]) for r in rows),
            "retention_reasoning_mean": statistics.mean(float(r["retention_reasoning"]) for r in rows),
            "retention_exact_mean": statistics.mean(float(r["retention_exact"]) for r in rows),
            "retention_ce_mean": statistics.mean(float(r["retention_ce"]) for r in rows),
            "per_domain_reasoning_mean": per_dom,
            "cpu_s_mean": statistics.mean(float(r["cpu_s"]) for r in rows),
            "latency_ms_median": statistics.median(float(r["latency_ms"]) for r in rows),
            "mean_grad_cosine": statistics.mean(cos_vals) if cos_vals else None,
            "mean_signal_retained_ratio": statistics.mean(sig_vals) if sig_vals else None,
            "mean_readout_to_body_grad_ratio": statistics.mean(ro_vals) if ro_vals else None,
            "fold_max_abs_logit_error": max(fold_errs) if fold_errs else None,
            "adaptive_summary": (
                {
                    "mean_abs_gain": statistics.mean(a["mean_abs_gain"] for a in adaptive_rows),
                    "gate_entropy_norm": statistics.mean(a["gate_entropy_norm"] for a in adaptive_rows),
                    "saturation_fraction": statistics.mean(a["saturation_fraction"] for a in adaptive_rows),
                    "specialization_purity": statistics.mean(a["specialization_purity"] for a in adaptive_rows),
                    "active_blocks_eval": statistics.mean(a["active_blocks_eval"] for a in adaptive_rows),
                }
                if adaptive_rows
                else None
            ),
        }
    return out


def _strip_bits(seed_records: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    """Keep compact summary per seed in top-level JSON while storing full bits cleanly."""
    return list(seed_records)


def main() -> None:
    t_wall = time.perf_counter()
    t_cpu = time.process_time()
    tr, dv, te = make_group_disjoint_splits()
    s_digest = split_digest(tr, dv, te)

    seed_records = [run_seed(seed) for seed in SEEDS]
    agg = _aggregate_arms(seed_records)

    comparisons = [
        # Study A: LM-head bottleneck
        _evaluate_comparison(seed_records, "a_head_only_r6_naive", "a_body_only_r11", te),
        _evaluate_comparison(seed_records, "a_split_body_head_naive", "a_body_only_r11", te),
        _evaluate_comparison(seed_records, "a_split_body_head_bal_only", "a_body_only_r11", te),
        _evaluate_comparison(seed_records, "a_split_body_head_nullspace_bal", "a_body_only_r11", te),
        _evaluate_comparison(seed_records, "a_split_body_head_nullspace_bal", "a_split_body_head_naive", te),
        _evaluate_comparison(seed_records, "a_dist_body_only_l0_l1", "a_body_only_r11", te),
        # Study B: Gradient propagation & interference
        _evaluate_comparison(seed_records, "b_sgca_asym_pcgrad", "b_plain_sum", te),
        _evaluate_comparison(seed_records, "b_norm_matched_dual_cone", "b_plain_sum", te),
        _evaluate_comparison(seed_records, "b_norm_matched_dual_cone", "b_sgca_asym_pcgrad", te),
        _evaluate_comparison(seed_records, "b_sensitivity_orthogonal_mask", "b_plain_sum", te),
        _evaluate_comparison(seed_records, "b_task_balanced_dual_cone", "b_plain_sum", te),
        # Study C: Adaptive neural weighting
        _evaluate_comparison(seed_records, "c_wc_static_orig", "c_native_only_r4", te),
        _evaluate_comparison(seed_records, "c_wc_contextual_orig", "c_native_only_r4", te),
        _evaluate_comparison(seed_records, "c_wc_contextual_unbounded", "c_native_only_r4", te),
        _evaluate_comparison(seed_records, "c_wc_contextual_sparse_top1", "c_native_only_r4", te),
        _evaluate_comparison(seed_records, "c_wc_contextual_sparse_top1", "c_wc_contextual_orig", te),
        # Study D: Native reasoning & computational knowledge acquisition
        _evaluate_comparison(seed_records, "d_native_dist_l0_l1", "d_native_single_l1", te),
        _evaluate_comparison(seed_records, "d_native_mlp_bridge", "d_native_single_l1", te),
        _evaluate_comparison(seed_records, "d_native_task_balanced", "d_native_dist_l0_l1", te),
        _evaluate_comparison(seed_records, "d_native_two_step_scratch", "d_native_dist_l0_l1", te),
        _evaluate_comparison(seed_records, "d_teacher_logit_kd", "d_native_dist_l0_l1", te),
        # Study E: Combined corrected candidate
        _evaluate_comparison(seed_records, "e_combined_corrected", "native_baseline", te),
        _evaluate_comparison(seed_records, "e_combined_corrected", "a_body_only_r11", te),
        _evaluate_comparison(seed_records, "e_combined_corrected", "d_native_dist_l0_l1", te),
        _evaluate_comparison(seed_records, "e_combined_corrected", "b_plain_sum", te),
    ]

    # Aggregate mechanistic diagnostics
    diag_summary = {
        "lm_head": {
            "head_to_body_grad_ratio_mean": statistics.mean(sr["lm_head_diagnostics"]["head_to_body_grad_ratio"] for sr in seed_records),
            "embed_head_answer_cosine_mean": statistics.mean(sr["lm_head_diagnostics"]["embed_head_answer_cosine"] for sr in seed_records),
            "answer_head_effective_rank_mean": statistics.mean(sr["lm_head_diagnostics"]["answer_head_effective_rank"] for sr in seed_records),
            "task_hidden_var_in_head_subspace_mean": statistics.mean(sr["lm_head_diagnostics"]["task_hidden_variance_in_answer_head_subspace"] for sr in seed_records),
            "frozen_trunk_probe_dev_acc_mean": statistics.mean(sr["lm_head_diagnostics"]["frozen_trunk_linear_probe_dev_acc"] for sr in seed_records),
            "frozen_parent_dev_acc_mean": statistics.mean(sr["lm_head_diagnostics"]["frozen_parent_dev_acc"] for sr in seed_records),
            "readout_headroom_pp_mean": statistics.mean(sr["lm_head_diagnostics"]["readout_headroom_pp"] for sr in seed_records),
        },
        "gradient_interference": {
            "pair_conflict_fraction_mean": statistics.mean(sr["gradient_interference_diagnostics"]["pair_conflict_fraction"] for sr in seed_records),
            "task_vs_retention_cosine_mean": statistics.mean(sr["gradient_interference_diagnostics"]["task_vs_retention_cosine"] for sr in seed_records),
            "retention_to_task_norm_ratio_mean": statistics.mean(sr["gradient_interference_diagnostics"]["retention_to_task_norm_ratio"] for sr in seed_records),
            "sgca_asym_pcgrad_task_alignment_mean": statistics.mean(sr["gradient_interference_diagnostics"]["sgca_asym_pcgrad_task_alignment"] for sr in seed_records),
            "domain_grad_shares_mean": {
                d: statistics.mean(sr["gradient_interference_diagnostics"]["domain_grad_shares"][d] for sr in seed_records)
                for d in DOMAINS
            },
        },
        "adaptive_step0_gradients": {
            mode: {
                "step0_block_grad_norm_mean": statistics.mean(sr["adaptive_step0_gradients"][mode]["step0_block_grad_norm"] for sr in seed_records),
                "step0_controller_grad_norm_mean": statistics.mean(sr["adaptive_step0_gradients"][mode]["step0_controller_grad_norm"] for sr in seed_records),
            }
            for mode in ("c_wc_static_orig", "c_wc_contextual_orig", "c_wc_contextual_unbounded", "c_wc_contextual_sparse_top1")
        },
        "nullspace_projector": {
            "removed_rank_mean": statistics.mean(sr["nullspace_projector"]["removed_rank"] for sr in seed_records),
            "variance_captured_mean": statistics.mean(sr["nullspace_projector"]["variance_captured"] for sr in seed_records),
        },
        "specialists_qualified_seeds": sum(1 for sr in seed_records if sr["specialist_diagnostics"]["qualified_min_margin_10pp"]),
    }

    wall_s = time.perf_counter() - t_wall
    cpu_s = time.process_time() - t_cpu
    peak_rss_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    results = {
        "schema": "antigravity-native-learning-bottleneck-v1",
        "branch": "research/antigravity-native-learning",
        "compute_scope": "PUBLIC_SYNTHETIC_CPU_ONLY",
        "actual_model": False,
        "gpu_used": False,
        "paid_compute": False,
        "private_checkpoint_accessed": False,
        "databricks_submissions": 0,
        "seeds": list(SEEDS),
        "domains": list(DOMAINS),
        "split_sha256": s_digest,
        "split_sizes": {"train": int(tr.numel()), "dev": int(dv.numel()), "test": int(te.numel())},
        "diagnostics_summary": diag_summary,
        "arm_aggregates": agg,
        "comparisons": comparisons,
        "seed_records": _strip_bits(seed_records),
        "runtime": {
            "wall_s": wall_s,
            "cpu_s": cpu_s,
            "peak_rss_kib": peak_rss_kib,
            "torch_version": torch.__version__,
            "python_version": platform.python_version(),
        },
    }

    receipt = {
        "schema": "antigravity-native-learning-receipt-v1",
        "branch": "research/antigravity-native-learning",
        "source_sha": os.environ.get("GITHUB_SHA", "local"),
        "workflow_run_id": os.environ.get("GITHUB_RUN_ID", ""),
        "workflow_attempt": os.environ.get("GITHUB_RUN_ATTEMPT", ""),
        "runner_os": os.environ.get("RUNNER_OS", platform.system()),
        "runner_arch": os.environ.get("RUNNER_ARCH", platform.machine()),
        "cpu_profile": os.environ.get("VINCENT_CPU_PROFILE", ""),
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu_used": False,
        "paid_compute": False,
        "private_checkpoint_accessed": False,
        "databricks_submissions": 0,
        "actual_model": False,
        "seeds": list(SEEDS),
        "split_sha256": s_digest,
        "wall_s": wall_s,
        "cpu_s": cpu_s,
        "peak_rss_kib": peak_rss_kib,
        "diagnostics_summary": diag_summary,
        "verdicts": {f"{c['candidate']}__vs__{c['control']}": c["verdict"] for c in comparisons},
    }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RECEIPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, indent=2) + "\n")
    RECEIPT_PATH.write_text(json.dumps(receipt, indent=2) + "\n")

    print(f"Completed 5-seed investigation in {wall_s:.2f}s wall / {cpu_s:.2f}s CPU / {peak_rss_kib} KiB RSS")
    print("\n=== ARM AGGREGATES ===")
    for name, a in agg.items():
        dom_str = "/".join(f"{100*a['per_domain_reasoning_mean'][d]:.1f}" for d in DOMAINS)
        print(
            f"{name:34s} p={a['trainable_params']:4d} reason={100*a['macro_reasoning_mean']:5.2f}% "
            f"exact={100*a['macro_exact_mean']:5.2f}% ret={100*a['retention_reasoning_mean']:5.2f}% "
            f"dom=[{dom_str}] lat={a['latency_ms_median']:.3f}ms"
        )
    print("\n=== COMPARISONS ===")
    for c in comparisons:
        tc = c["paired_t_ci95"]
        bc = c["group_bootstrap_ci95"]
        print(
            f"{c['candidate']:32s} vs {c['control']:24s} "
            f"delta={100*tc['mean']:+6.2f}pp t95=[{100*tc['lower']:+5.2f},{100*tc['upper']:+5.2f}] "
            f"b95=[{100*bc['lower']:+5.2f},{100*bc['upper']:+5.2f}] pos={tc['positive_seeds']}/5 "
            f"ret_r={c['retention_ratio_vs_ctrl']:.3f} -> {c['verdict']}"
        )


if __name__ == "__main__":
    main()
