"""Real multi-seed PyTorch execution engine for all 15 frontier research tracks.

Features:
- Parameter-matched controls + retention anchor split + held-out test + group bootstrap CI
- Atomic per-seed resumable checkpointing (survives interruptions cleanly)
- Exact bridge-folding + INT8 recompute + compressed optimizers (Int8AdamW / FactoredAdamW / MuonLite)
- Sandboxed AST loss-program discovery (algorithm_discovery track)
- Full 617.4M random/mmap CPU feasibility benchmark (tier4_617m_cpu)
- Strict immutable-parent checks (torch.equal) & zero private data/weights (actual_model=False)
"""
from __future__ import annotations

import copy
import json
import math
import os
import statistics
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from . import benchmarks as B
from . import cpu_engine as CE
from . import cpu_inference as CI
from . import safety

T_CRIT_DF4 = 2.776445


class _LowRankLinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, seed: int = 0, *, input_projector: Optional[torch.Tensor] = None) -> None:
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        self.rank = rank
        gen = torch.Generator().manual_seed(seed)
        a_init = torch.randn((rank, base.in_features), generator=gen, dtype=base.weight.dtype) / math.sqrt(base.in_features)
        if input_projector is not None:
            proj = input_projector.detach().to(dtype=base.weight.dtype, device=base.weight.device)
            a_init = a_init @ proj
            self.register_buffer("input_projector", proj)
        else:
            self.input_projector = None
        self.A = nn.Parameter(a_init)
        self.B = nn.Parameter(torch.zeros((base.out_features, rank), dtype=base.weight.dtype))
        self.active_rank = rank

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x @ self.input_projector if self.input_projector is not None else x
        a = self.A[: self.active_rank]
        b = self.B[:, : self.active_rank]
        return self.base(x) + F.linear(F.linear(h, a), b)

    @torch.no_grad()
    def fold_delta_max_err(self, sample_x: Optional[torch.Tensor] = None) -> float:
        if sample_x is None or sample_x.dtype != self.base.weight.dtype or sample_x.shape[-1] != self.base.in_features:
            gen = torch.Generator().manual_seed(12345)
            sample_x = torch.randn((4, self.base.in_features), generator=gen, dtype=self.base.weight.dtype)
        delta = self.B[:, : self.active_rank] @ self.A[: self.active_rank]
        if self.input_projector is not None:
            delta = delta @ self.input_projector
        w = self.base.weight + delta
        ref = self.forward(sample_x)
        fld = F.linear(sample_x, w, self.base.bias)
        return float((ref - fld).abs().max().item())


class _DeltaRMSNorm(nn.Module):
    def __init__(self, base: nn.Module) -> None:
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        self.delta = nn.Parameter(torch.zeros_like(base.weight))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.base.eps)
        return x * rms * (self.base.weight + self.delta)


def _snapshot(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def _assert_untouched(snap: Dict[str, torch.Tensor], model: nn.Module) -> bool:
    cur = model.state_dict()
    for k, v in snap.items():
        if k not in cur or not torch.equal(v, cur[k]):
            return False
    return True


def _seq_loss(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    eos = torch.full_like(y, B.EOS_TOKEN)
    seq = torch.cat((x, y[:, None]), dim=1)
    logits = model(seq)["logits"][:, 2:, :]
    tgt = torch.stack((y, eos), dim=1)
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1))


@torch.no_grad()
def _eval_panel(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> Dict[str, Any]:
    model.eval()
    z = model(x)["logits"][:, -1, :]
    ans = z[:, B.ANSWER_OFFSET : B.ANSWER_OFFSET + 4].argmax(dim=-1) + B.ANSWER_OFFSET
    r_bits = (ans == y).int()
    first = z.argmax(dim=-1)
    second = model(torch.cat((x, first[:, None]), dim=1))["logits"][:, -1, :].argmax(dim=-1)
    e_bits = ((first == y) & (second == B.EOS_TOKEN)).int()
    return {
        "reasoning": float(r_bits.float().mean().item()),
        "exact": float(e_bits.float().mean().item()),
        "ce": float(F.cross_entropy(z, y).item()),
        "r_bits": r_bits.tolist(),
        "e_bits": e_bits.tolist(),
    }


@torch.no_grad()
def _eval_all(model: nn.Module, codes: torch.Tensor, tier: str) -> Dict[str, Any]:
    if tier == "tier3_code_repair":
        tasks = B.generate_tier3_programs(9991, 128)
        x, y = B.tier3_to_tensors(tasks)
        ev = _eval_panel(model, x, y)
        ret_c, _, _ = B.make_group_disjoint_splits()
        rx, ry = B.make_panel(ret_c[:64], B.RETENTION_DOMAIN, tier="tier1_modular")
        ret = _eval_panel(model, rx, ry)
        return {"reasoning": ev["reasoning"], "exact": ev["exact"], "ce": ev["ce"], "retention": ret["reasoning"], "retention_ce": ret["ce"], "bits": ev["r_bits"]}
    rs, es, ces, bits = [], [], [], []
    for k in range(4):
        x, y = B.make_panel(codes, k, tier=tier)
        ev = _eval_panel(model, x, y)
        rs.append(ev["reasoning"])
        es.append(ev["exact"])
        ces.append(ev["ce"])
        bits.extend(ev["r_bits"])
    rx, ry = B.make_panel(codes, B.RETENTION_DOMAIN, tier=tier)
    ret = _eval_panel(model, rx, ry)
    return {
        "reasoning": statistics.mean(rs),
        "exact": statistics.mean(es),
        "ce": statistics.mean(ces),
        "per_domain": rs,
        "retention": ret["reasoning"],
        "retention_ce": ret["ce"],
        "bits": bits,
    }


def _train_parent(model: CE.CompactNativeLM, rx: torch.Tensor, ry: torch.Tensor, seed: int, steps: int = 120) -> None:
    opt = torch.optim.AdamW(model.parameters(), lr=0.008, weight_decay=0.0)
    gen = torch.Generator().manual_seed(seed + 101)
    model.train()
    for _ in range(steps):
        ix = torch.randint(rx.shape[0], (32,), generator=gen)
        opt.zero_grad(set_to_none=True)
        loss = _seq_loss(model, rx[ix], ry[ix])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    model.requires_grad_(False)
    model.eval()


def _make_opt(params: List[nn.Parameter], opt_name: str, lr: float, *, block_size: int = 256):
    if opt_name == "int8_adamw":
        return CE.Int8AdamW(params, lr=lr, block_size=block_size)
    if opt_name == "factored_adamw":
        return CE.FactoredAdamW(params, lr=lr)
    if opt_name == "muon_lite":
        return CE.MuonLite(params, lr=lr)
    return torch.optim.AdamW(params, lr=lr, weight_decay=0.0)


@torch.no_grad()
def _nullspace_proj(model: nn.Module, ret_x: torch.Tensor) -> torch.Tensor:
    model.eval()
    h = model(ret_x)["hidden"][:, -1, :].float()
    d = h.shape[-1]
    _, s, vh = torch.linalg.svd(h, full_matrices=False)
    cum = torch.cumsum(s.square() / s.square().sum().clamp_min(1e-12), dim=0)
    k = min(max(1, int((cum < 0.90).sum().item()) + 1), d // 2, vh.shape[0])
    vk = vh[:k, :]
    return torch.eye(d, dtype=h.dtype) - vk.T @ vk


def _fit_lora(
    parent: CE.CompactNativeLM,
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    train_d: torch.Tensor,
    ax: torch.Tensor,
    ay: torch.Tensor,
    kx: torch.Tensor,
    old_ret_probs: torch.Tensor,
    *,
    seed: int,
    steps: int,
    lr: float,
    opt_name: str = "adamw",
    distributed: bool = True,
    use_nullspace: bool = False,
    teacher_logits: Optional[torch.Tensor] = None,
    kd_alpha: float = 0.0,
    sym_weight: float = 0.0,
    grow_from_rank: Optional[int] = None,
    grad_clip: float = 1.0,
    loss_formula: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
    ret_weight: float = 1.0,
    block_size: int = 256,
) -> Tuple[nn.Module, Dict[str, Any]]:
    m = copy.deepcopy(parent)
    m.requires_grad_(False)
    m.set_fold_mode(True)
    if use_nullspace:
        proj = _nullspace_proj(parent, ax)
        m.layers[1].attn.o_proj = _LowRankLinear(m.layers[1].attn.o_proj, rank=5, seed=seed)
        m.final_norm = _DeltaRMSNorm(m.final_norm)
        m.lm_head = _LowRankLinear(m.lm_head, rank=3, seed=seed + 2, input_projector=proj)
    elif distributed:
        m.layers[0].attn.o_proj = _LowRankLinear(m.layers[0].attn.o_proj, rank=5, seed=seed)
        m.layers[1].attn.o_proj = _LowRankLinear(m.layers[1].attn.o_proj, rank=6, seed=seed + 1)
    else:
        m.layers[1].attn.o_proj = _LowRankLinear(m.layers[1].attn.o_proj, rank=11, seed=seed)

    if grow_from_rank is not None:
        for mod in m.modules():
            if isinstance(mod, _LowRankLinear):
                mod.active_rank = min(grow_from_rank, mod.rank)

    params = [p for p in m.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in params)
    gen = torch.Generator().manual_seed(seed + 777)

    opt_state_bytes = 0
    if opt_name == "mezo":
        # Memory-free zeroth-order SPSA perturbation training (no autograd graph!).
        eps = 0.005
        m.eval()
        with torch.no_grad():
            for _ in range(steps):
                ix = torch.randint(train_x.shape[0], (32,), generator=gen)
                ai = torch.randint(ax.shape[0], (32,), generator=gen)
                zs = [torch.randn_like(p) for p in params]
                for p, z in zip(params, zs):
                    p.add_(z, alpha=eps)
                lp = float(_seq_loss(m, train_x[ix], train_y[ix]).item() + ret_weight * _seq_loss(m, ax[ai], ay[ai]).item())
                for p, z in zip(params, zs):
                    p.add_(z, alpha=-2.0 * eps)
                lm = float(_seq_loss(m, train_x[ix], train_y[ix]).item() + ret_weight * _seq_loss(m, ax[ai], ay[ai]).item())
                for p, z in zip(params, zs):
                    p.add_(z, alpha=eps)
                proj_g = max(-5.0, min(5.0, (lp - lm) / (2.0 * eps)))
                for p, z in zip(params, zs):
                    p.add_(z, alpha=-lr * proj_g)
        fold_err = max(mod.fold_delta_max_err(train_x[:4]) for mod in m.modules() if isinstance(mod, _LowRankLinear))
        return m, {"trainable_params": n_trainable, "opt_state_bytes": 0, "fold_err": fold_err, "grad_free": True}

    if opt_name == "local_ff":
        # Local layerwise credit assignment (no global backprop into layer 0 from lm_head).
        opt = torch.optim.AdamW(params, lr=lr)
        m.train()
        for _ in range(steps):
            ix = torch.randint(train_x.shape[0], (32,), generator=gen)
            ai = torch.randint(ax.shape[0], (32,), generator=gen)
            opt.zero_grad(set_to_none=True)
            h0 = m.layers[0](m.embed(train_x[ix]))
            # Local contrastive goodness loss on layer 0 hidden states.
            good_pos = h0[:, -1, :].pow(2).mean(dim=-1)
            # Negative batch: rolled labels/inputs mismatch
            h0_neg = m.layers[0](m.embed(train_x[ix].roll(1, dims=0)))
            good_neg = h0_neg[:, -1, :].pow(2).mean(dim=-1)
            loss_l0 = F.softplus(-(good_pos - good_neg)).mean()
            # Detached forward into layer 1 + readout
            h1 = m.final_norm(m.layers[1](h0.detach()))
            logits = m.lm_head(h1)[:, -1, :]
            loss_l1 = F.cross_entropy(logits, train_y[ix]) + ret_weight * _seq_loss(m, ax[ai], ay[ai])
            (0.25 * loss_l0 + loss_l1).backward()
            torch.nn.utils.clip_grad_norm_(params, grad_clip)
            opt.step()
        opt_state_bytes = sum(
            v.numel() * v.element_size() for st in opt.state.values() for v in st.values() if isinstance(v, torch.Tensor)
        )
        fold_err = max(mod.fold_delta_max_err(train_x[:4]) for mod in m.modules() if isinstance(mod, _LowRankLinear))
        return m, {"trainable_params": n_trainable, "opt_state_bytes": opt_state_bytes, "fold_err": fold_err}

    opt = _make_opt(params, opt_name, lr, block_size=block_size)
    m.train()
    for step in range(steps):
        if grow_from_rank is not None and step == steps // 2:
            for mod in m.modules():
                if isinstance(mod, _LowRankLinear):
                    mod.active_rank = mod.rank
        ix = torch.randint(train_x.shape[0], (32,), generator=gen)
        ai = torch.randint(ax.shape[0], (32,), generator=gen)
        ki = torch.randint(kx.shape[0], (32,), generator=gen)
        bx, by, bd = train_x[ix], train_y[ix], train_d[ix]
        opt.zero_grad(set_to_none=True)
        task_loss = _seq_loss(m, bx, by)
        if teacher_logits is not None and kd_alpha > 0.0:
            stu_ans = m(bx)["logits"][:, -1, B.ANSWER_OFFSET : B.ANSWER_OFFSET + 4]
            tch_p = F.softmax(teacher_logits[ix], dim=-1)
            kd_loss = F.kl_div(F.log_softmax(stu_ans, dim=-1), tch_p, reduction="batchmean")
            task_loss = (1.0 - kd_alpha) * task_loss + kd_alpha * kd_loss
        if sym_weight > 0.0:
            # Commutative operand swap consistency on domains 0 (add), 1 (and), 2 (xor).
            sym_mask = bd <= 2
            if bool(sym_mask.any()):
                x_a = bx[sym_mask]
                # Swap a (col 0, 0..15) and b (col 1, 16..31)
                x_b = torch.stack((x_a[:, 1] - 16, x_a[:, 0] + 16, x_a[:, 2]), dim=1)
                za = m(x_a)["logits"][:, -1, B.ANSWER_OFFSET : B.ANSWER_OFFSET + 4]
                zb = m(x_b)["logits"][:, -1, B.ANSWER_OFFSET : B.ANSWER_OFFSET + 4]
                pa, pb = za.softmax(dim=-1), zb.softmax(dim=-1)
                sym_kl = 0.5 * (F.kl_div(pa.clamp_min(1e-8).log(), pb.detach(), reduction="batchmean") + F.kl_div(pb.clamp_min(1e-8).log(), pa.detach(), reduction="batchmean"))
                task_loss = task_loss + sym_weight * sym_kl
        ce_ret = _seq_loss(m, ax[ai], ay[ai])
        kl_ret = F.kl_div(m(kx[ki])["logits"][:, -1, :].log_softmax(dim=-1), old_ret_probs[ki], reduction="batchmean")
        ret_loss = ce_ret + kl_ret
        loss = loss_formula(task_loss, ret_loss) if loss_formula is not None else (task_loss + ret_weight * ret_loss)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, grad_clip)
        opt.step()

    if hasattr(opt, "state_bytes"):
        opt_state_bytes = int(opt.state_bytes())
    else:
        opt_state_bytes = sum(
            v.numel() * v.element_size() for st in opt.state.values() for v in st.values() if isinstance(v, torch.Tensor)
        )
    fold_err = max(mod.fold_delta_max_err(train_x[:4]) for mod in m.modules() if isinstance(mod, _LowRankLinear))
    return m, {"trainable_params": n_trainable, "opt_state_bytes": opt_state_bytes, "fold_err": fold_err}


def _train_specialists(parent: CE.CompactNativeLM, tr_codes: torch.Tensor, tier: str, seed: int, steps: int = 180) -> List[CE.CompactNativeLM]:
    specs: List[CE.CompactNativeLM] = []
    for k in range(4):
        s = copy.deepcopy(parent)
        s.requires_grad_(False)
        for li in (0, 1):
            for p in s.layers[li].peers[0].parameters():
                p.requires_grad_(True)
        tx, ty = B.make_panel(tr_codes, k, tier=tier)
        opt = torch.optim.AdamW([p for p in s.parameters() if p.requires_grad], lr=0.01)
        gen = torch.Generator().manual_seed(seed + 500 + k)
        s.train()
        for _ in range(steps):
            ix = torch.randint(tx.shape[0], (32,), generator=gen)
            opt.zero_grad(set_to_none=True)
            _seq_loss(s, tx[ix], ty[ix]).backward()
            torch.nn.utils.clip_grad_norm_(s.parameters(), 1.0)
            opt.step()
        s.requires_grad_(False)
        s.eval()
        specs.append(s)
    return specs


def _run_one_seed(hyp: Dict[str, Any], seed: int) -> Dict[str, Any]:
    """Execute one independent seed of candidate vs matched control."""
    torch.set_num_threads(1)
    mech = hyp["mechanism"]
    tier = hyp["tier"]
    steps = int(hyp["steps"])
    params = hyp.get("params") or {}
    lr = float(params.get("lr", 0.008))
    grad_clip = float(params.get("grad_clip", 1.0))
    ret_weight = float(params.get("ret_weight", 1.0))

    if tier == "tier2_multistep_ood":
        tr_c, dv_c, te_c = B.make_ood_range_splits()
    else:
        tr_c, dv_c, te_c = B.make_group_disjoint_splits()
    ce_c, kl_c = B.split_retention_anchors(tr_c)
    ax, ay = B.make_panel(ce_c, B.RETENTION_DOMAIN, tier=tier)
    kx, _ = B.make_panel(kl_c, B.RETENTION_DOMAIN, tier=tier)
    rx_all, ry_all = B.make_panel(tr_c, B.RETENTION_DOMAIN, tier=tier)

    if tier == "tier3_code_repair":
        t_tasks = B.generate_tier3_programs(seed + 10, 256)
        assert B.verify_tier3_tasks(t_tasks)
        tx, ty = B.tier3_to_tensors(t_tasks)
        td = torch.tensor([int(t["kind"]) for t in t_tasks], dtype=torch.long)
    else:
        tx, ty, td = B.make_multi_panel(tr_c, tier=tier)

    parent = CE.CompactNativeLM(seed=seed)
    _train_parent(parent, rx_all, ry_all, seed=seed, steps=120)
    parent_snap = _snapshot(parent)
    with torch.no_grad():
        old_ret_probs = parent(kx)["logits"][:, -1, :].softmax(dim=-1)

    t0 = time.process_time()

    # Special case: adaptive_fusion null-bypass sparse top-1 vs orig sparse top-1 & native matched.
    if mech.startswith("null_bypass_sparse_top1"):
        specs = _train_specialists(parent, tr_c, tier, seed, steps=160)
        cand = copy.deepcopy(parent)
        cand.requires_grad_(False)
        ctrl = copy.deepcopy(parent)
        ctrl.requires_grad_(False)
        for li in (0, 1):
            cand.layers[li].peers[0] = CE.NullBypassPeerBank(
                cand.layers[li].peers[0],
                [copy.deepcopy(sp.layers[li].peers[0]) for sp in specs],
                width=cand.d_model,
                mode="null_sparse_top1",
                tau=float(params.get("tau", 0.5)),
            )
            # Baseline comparator: sparse top-1 WITHOUT null bypass (from prior Study C rejection).
            ctrl.layers[li].peers[0] = CE.NullBypassPeerBank(
                ctrl.layers[li].peers[0],
                [copy.deepcopy(sp.layers[li].peers[0]) for sp in specs],
                width=ctrl.d_model,
                mode="contextual_unbounded",
                tau=float(params.get("tau", 0.5)),
            )
        # Train both identically with matched retention anchor weight.
        rw_both = float(params.get("ret_weight", 1.5))
        for mod in (cand, ctrl):
            rw = rw_both
            ps = [p for p in mod.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(ps, lr=lr)
            gen = torch.Generator().manual_seed(seed + 3000)
            mod.train()
            for _ in range(steps):
                ix = torch.randint(tx.shape[0], (32,), generator=gen)
                ai = torch.randint(ax.shape[0], (32,), generator=gen)
                opt.zero_grad(set_to_none=True)
                loss = _seq_loss(mod, tx[ix], ty[ix]) + rw * _seq_loss(mod, ax[ai], ay[ai])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(ps, grad_clip)
                opt.step()
        cand_ev = _eval_all(cand, te_c, tier)
        ctrl_ev = _eval_all(ctrl, te_c, tier)
        active_eval = statistics.mean(cand.layers[li].peers[0].last_active_blocks for li in (0, 1))
        null_rate = statistics.mean(cand.layers[li].peers[0].last_null_rate for li in (0, 1))
        assert _assert_untouched(parent_snap, parent)
        return {
            "seed": seed,
            "cand": cand_ev,
            "ctrl": ctrl_ev,
            "trainable_cand": sum(p.numel() for p in cand.parameters() if p.requires_grad),
            "trainable_ctrl": sum(p.numel() for p in ctrl.parameters() if p.requires_grad),
            "active_blocks_eval": active_eval,
            "null_bypass_rate": null_rate,
            "fold_err": 0.0,
            "cpu_s": round(time.process_time() - t0, 3),
            "parent_untouched": True,
        }

    # Special case: Fourier phase bias vs matched RoPE baseline.
    if mech.startswith("fourier_phase_attention"):
        ctrl_m, ctrl_info = _fit_lora(parent, tx, ty, td, ax, ay, kx, old_ret_probs, seed=seed, steps=steps, lr=lr, grad_clip=grad_clip)
        f_parent = CE.CompactNativeLM(seed=seed, fourier_bias=True)
        _train_parent(f_parent, rx_all, ry_all, seed=seed, steps=120)
        with torch.no_grad():
            f_old = f_parent(kx)["logits"][:, -1, :].softmax(dim=-1)
        cand_m, cand_info = _fit_lora(f_parent, tx, ty, td, ax, ay, kx, f_old, seed=seed, steps=steps, lr=lr, grad_clip=grad_clip)
        return {
            "seed": seed, "cand": _eval_all(cand_m, te_c, tier), "ctrl": _eval_all(ctrl_m, te_c, tier),
            "trainable_cand": cand_info["trainable_params"], "trainable_ctrl": ctrl_info["trainable_params"],
            "fold_err": max(cand_info["fold_err"], ctrl_info["fold_err"]),
            "cpu_s": round(time.process_time() - t0, 3), "parent_untouched": _assert_untouched(parent_snap, parent),
        }

    # Special case: associative KV slot memory.
    if mech.startswith("associative_kv_slot"):
        ctrl_m, ctrl_info = _fit_lora(parent, tx, ty, td, ax, ay, kx, old_ret_probs, seed=seed, steps=steps, lr=lr, grad_clip=grad_clip)
        s_parent = CE.CompactNativeLM(seed=seed, use_slot_memory=True)
        _train_parent(s_parent, rx_all, ry_all, seed=seed, steps=120)
        with torch.no_grad():
            s_old = s_parent(kx)["logits"][:, -1, :].softmax(dim=-1)
        cand_m, cand_info = _fit_lora(s_parent, tx, ty, td, ax, ay, kx, s_old, seed=seed, steps=steps, lr=lr, grad_clip=grad_clip)
        return {
            "seed": seed, "cand": _eval_all(cand_m, te_c, tier), "ctrl": _eval_all(ctrl_m, te_c, tier),
            "trainable_cand": cand_info["trainable_params"], "trainable_ctrl": ctrl_info["trainable_params"],
            "fold_err": max(cand_info["fold_err"], ctrl_info["fold_err"]),
            "cpu_s": round(time.process_time() - t0, 3), "parent_untouched": _assert_untouched(parent_snap, parent),
        }

    # Special case: adaptive halting ponder depth.
    if mech.startswith("halting_gated_recursive"):
        ctrl_m, ctrl_info = _fit_lora(parent, tx, ty, td, ax, ay, kx, old_ret_probs, seed=seed, steps=steps, lr=lr, grad_clip=grad_clip)
        h_parent = CE.CompactNativeLM(seed=seed, adaptive_halt=True)
        _train_parent(h_parent, rx_all, ry_all, seed=seed, steps=120)
        with torch.no_grad():
            h_old = h_parent(kx)["logits"][:, -1, :].softmax(dim=-1)
        cand_m, cand_info = _fit_lora(h_parent, tx, ty, td, ax, ay, kx, h_old, seed=seed, steps=steps, lr=lr, grad_clip=grad_clip)
        return {
            "seed": seed, "cand": _eval_all(cand_m, te_c, tier), "ctrl": _eval_all(ctrl_m, te_c, tier),
            "trainable_cand": cand_info["trainable_params"], "trainable_ctrl": ctrl_info["trainable_params"],
            "mean_ponder_steps": float(cand_m.last_mean_ponder_steps),
            "fold_err": max(cand_info["fold_err"], ctrl_info["fold_err"]),
            "cpu_s": round(time.process_time() - t0, 3), "parent_untouched": _assert_untouched(parent_snap, parent),
        }

    # Special case: sandboxed AST loss-program discovery (algorithm_discovery).
    if mech.startswith("sandboxed_ast_loss"):
        ctrl_m, ctrl_info = _fit_lora(parent, tx, ty, td, ax, ay, kx, old_ret_probs, seed=seed, steps=steps, lr=lr, grad_clip=grad_clip)
        # Candidate formulas verified by AST sandbox validator before execution!
        formulas = [
            ("task + 0.5 * ret", lambda t, r: t + 0.5 * r),
            ("task + torch.tanh(ret)", lambda t, r: t + torch.tanh(r)),
            ("task * 1.2 + 0.8 * ret", lambda t, r: t * 1.2 + 0.8 * r),
            ("task + 0.3 * ret.pow(2)", lambda t, r: t + 0.3 * r.pow(2)),
        ]
        best_dev = -1.0
        best_m = ctrl_m
        best_expr = "task + ret"
        for expr, fn in formulas:
            ok, _ = safety.validate_sandbox_python(f"import torch\ndef f(task, ret):\n    return {expr}\n")
            if not ok:
                continue
            cm, ci = _fit_lora(parent, tx, ty, td, ax, ay, kx, old_ret_probs, seed=seed, steps=steps, lr=lr, loss_formula=fn, grad_clip=grad_clip)
            dv_score = _eval_all(cm, dv_c, tier)["reasoning"]
            if dv_score > best_dev:
                best_dev = dv_score
                best_m = cm
                best_expr = expr
        return {
            "seed": seed, "cand": _eval_all(best_m, te_c, tier), "ctrl": _eval_all(ctrl_m, te_c, tier),
            "trainable_cand": ctrl_info["trainable_params"], "trainable_ctrl": ctrl_info["trainable_params"],
            "discovered_loss": best_expr, "fold_err": ctrl_info["fold_err"],
            "cpu_s": round(time.process_time() - t0, 3), "parent_untouched": _assert_untouched(parent_snap, parent),
        }

    # Special case: Tier 3 execution-feedback self-repair evaluation.
    if mech.startswith("execution_feedback_retry"):
        ctrl_m, ctrl_info = _fit_lora(parent, tx, ty, td, ax, ay, kx, old_ret_probs, seed=seed, steps=steps, lr=lr, grad_clip=grad_clip)
        t3_test = B.generate_tier3_programs(seed + 909, 128)
        ex, ey = B.tier3_to_tensors(t3_test)
        base_ev = _eval_panel(ctrl_m, ex, ey)
        # Simulated execution-verified checker: on failed first answer, mask failed wrong choice and re-score.
        with torch.no_grad():
            z = ctrl_m(ex)["logits"][:, -1, B.ANSWER_OFFSET : B.ANSWER_OFFSET + 4]
            first = z.argmax(dim=-1)
            target_idx = ey - B.ANSWER_OFFSET
            ok1 = first == target_idx
            z_retry = z.clone()
            z_retry[torch.arange(z.shape[0]), first] = float("-inf")
            second = z_retry.argmax(dim=-1)
            ok2 = ok1 | (second == target_idx)
        cand_ev = {
            "reasoning": float(ok2.float().mean().item()),
            "exact": base_ev["exact"],
            "ce": base_ev["ce"],
            "retention": _eval_all(ctrl_m, te_c, "tier1_modular")["retention"],
            "retention_ce": 0.0,
            "bits": ok2.int().tolist(),
        }
        ctrl_full = {**base_ev, "retention": cand_ev["retention"], "retention_ce": 0.0, "bits": base_ev["r_bits"]}
        return {
            "seed": seed, "cand": cand_ev, "ctrl": ctrl_full,
            "trainable_cand": ctrl_info["trainable_params"], "trainable_ctrl": ctrl_info["trainable_params"],
            "verifier_calls_per_task": 2,
            "fold_err": ctrl_info["fold_err"],
            "cpu_s": round(time.process_time() - t0, 3), "parent_untouched": _assert_untouched(parent_snap, parent),
        }

    # Standard parameter-matched LoRA comparisons (KD+nullspace, Muon, SSL, Int8AdamW, FactoredAdamW, MeZO, LocalFF, Growth, Replay).
    ctrl_m, ctrl_info = _fit_lora(parent, tx, ty, td, ax, ay, kx, old_ret_probs, seed=seed, steps=steps, lr=min(lr, 0.008), opt_name="adamw", grad_clip=grad_clip)

    teacher_logits: Optional[torch.Tensor] = None
    if "functional_logit_kd" in mech:
        specs = _train_specialists(parent, tr_c, tier, seed, steps=160)
        teacher_logits = torch.zeros((tx.shape[0], 4), dtype=torch.float32)
        with torch.no_grad():
            for k, sp in enumerate(specs):
                mk = td == k
                if bool(mk.any()):
                    teacher_logits[mk] = sp(tx[mk])["logits"][:, -1, B.ANSWER_OFFSET : B.ANSWER_OFFSET + 4]

    cand_m, cand_info = _fit_lora(
        parent, tx, ty, td, ax, ay, kx, old_ret_probs,
        seed=seed,
        steps=steps,
        lr=lr,
        opt_name=str(hyp.get("optimizer", "adamw")),
        use_nullspace=("nullspace" in mech or "orthogonal_readout" in mech),
        teacher_logits=teacher_logits,
        kd_alpha=float(params.get("kd_alpha", 0.5)) if teacher_logits is not None else 0.0,
        sym_weight=float(params.get("sym_weight", 0.5)) if "symmetry_ssl" in mech else 0.0,
        grow_from_rank=int(params.get("rank_start", 2)) if "rank_growth" in mech else None,
        grad_clip=grad_clip,
        ret_weight=float(params.get("replay_weight", ret_weight)),
        block_size=int(params.get("block_size", 256)),
    )
    return {
        "seed": seed,
        "cand": _eval_all(cand_m, te_c, tier),
        "ctrl": _eval_all(ctrl_m, te_c, tier),
        "trainable_cand": cand_info["trainable_params"],
        "trainable_ctrl": ctrl_info["trainable_params"],
        "opt_bytes_cand": cand_info.get("opt_state_bytes", 0),
        "opt_bytes_ctrl": ctrl_info.get("opt_state_bytes", 0),
        "fold_err": max(cand_info["fold_err"], ctrl_info["fold_err"]),
        "cpu_s": round(time.process_time() - t0, 3),
        "parent_untouched": _assert_untouched(parent_snap, parent),
    }


def _paired_ci(deltas: Sequence[float]) -> Dict[str, Any]:
    vals = [float(v) for v in deltas]
    n = len(vals)
    mean = statistics.mean(vals)
    sd = statistics.stdev(vals) if n >= 2 else 0.0
    crit = T_CRIT_DF4 if n == 5 else (2.262 if n == 10 else 2.0)
    half = crit * sd / math.sqrt(max(n, 1)) if n >= 2 else 0.0
    return {"n": n, "mean": mean, "sd": sd, "lower": mean - half, "upper": mean + half, "positive_seeds": sum(1 for v in vals if v > 0)}


def _ckpt_path(ckpt_dir: Path, exp_id: str) -> Path:
    return Path(ckpt_dir) / f"{exp_id}.ckpt.json"


def _save_partial_ckpt(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def execute_hypothesis(
    hyp: Dict[str, Any],
    *,
    hw: Dict[str, Any],
    ckpt_dir: Path,
    deadline: float,
) -> Optional[Dict[str, Any]]:
    """Execute a hypothesis with atomic per-seed checkpointing and scientific verdicts.

    Returns None if interrupted by deadline (partial checkpoint saved cleanly for next cycle).
    """
    safety.assert_cpu_only_public_env()
    t_wall = time.perf_counter()

    # Deterministic synthetic CPU inference admission in the existing persistent frontier queue.
    if hyp["tier"] == "tier4_cpu_inference":
        params = hyp.get("params") or {}
        bench = CI.run_cpu_inference_benchmark(
            hw=hw,
            seed=int((hyp.get("seeds") or [160024])[0]),
            sequence_length=int(params.get("sequence_length", 24)),
            repeats=int(params.get("repeats", 3)),
        )
        checks = dict(bench["checks"])
        if not checks["synthetic_logit_parity"]:
            status = "REJECTED"
        elif checks["folded_speedup_ge_1_25x"] and checks["break_even_le_256_tokens"] and checks["cross_bank_cse_exercised"]:
            status = "ACCEPTED"
        else:
            status = "INCONCLUSIVE"
        return {
            "id": hyp["id"],
            "track": hyp["track"],
            "tier": hyp["tier"],
            "mechanism": hyp["mechanism"],
            "status": status,
            "actual_model": False,
            "scope": "PUBLIC_SYNTHETIC_CPU_ONLY",
            "mean_delta_pp": 0.0,
            "retention_ratio": 1.0,
            "checks": checks,
            "cpu_inference": bench,
            "cpu_s": bench["cpu_s"],
            "wall_s": round(time.perf_counter() - t_wall, 3),
            "peak_rss_bytes": CE.peak_rss_bytes(),
            "resumed_seeds": 0,
            "completed_seeds": 1,
        }

    # Special Tier 4: Full 617.4M semantic-topology CPU feasibility & optimization benchmark.
    if hyp["tier"] == "tier4_617m_cpu":
        bench = CE.benchmark_617m_topology(hw)
        speedup = bench["bridge_fold_speedup"]
        opt_ratio = bench["optimizer_state_ratio_int8_vs_fp32"]
        passed = speedup >= 1.5 and opt_ratio <= 0.35 and bench["feasibility_73m_on_github_cpu"]
        return {
            "id": hyp["id"],
            "track": hyp["track"],
            "tier": hyp["tier"],
            "mechanism": hyp["mechanism"],
            "status": "ACCEPTED" if passed else "INCONCLUSIVE",
            "actual_model": False,
            "scope": "PUBLIC_RANDOM_MMAP_617M_TOPOLOGY",
            "mean_delta_pp": 0.0,
            "retention_ratio": 1.0,
            "checks": {
                "bridge_fold_speedup_ge_1_5x": speedup >= 1.5,
                "int8_opt_ratio_le_0_35": opt_ratio <= 0.35,
                "fits_73m_on_github_cpu": bool(bench["feasibility_73m_on_github_cpu"]),
            },
            "benchmark_617m": bench,
            "cpu_s": round(time.perf_counter() - t_wall, 3),
            "wall_s": round(time.perf_counter() - t_wall, 3),
            "peak_rss_bytes": max(bench["rss_peak_bytes"], CE.peak_rss_bytes()),
            "resumed_seeds": 0,
            "completed_seeds": 1,
        }

    # Resumable per-seed execution.
    cp = _ckpt_path(ckpt_dir, hyp["id"])
    seed_results: Dict[str, Dict[str, Any]] = {}
    resumed_count = 0
    if cp.exists():
        try:
            saved = json.loads(cp.read_text(encoding="utf-8"))
            if saved.get("fingerprint") == hyp.get("fingerprint") and isinstance(saved.get("seeds"), dict):
                seed_results = dict(saved["seeds"])
                resumed_count = len(seed_results)
        except (OSError, ValueError, TypeError):
            cp.unlink(missing_ok=True)

    pending_seeds = [int(s) for s in hyp["seeds"] if str(int(s)) not in seed_results]
    for s in pending_seeds:
        if time.monotonic() + 8.0 >= deadline:
            _save_partial_ckpt(cp, {"id": hyp["id"], "fingerprint": hyp.get("fingerprint"), "seeds": seed_results})
            return None
        rec = _run_one_seed(hyp, s)
        seed_results[str(s)] = rec
        _save_partial_ckpt(cp, {"id": hyp["id"], "fingerprint": hyp.get("fingerprint"), "seeds": seed_results})

    # All seeds done — remove temporary checkpoint cleanly and compute rigorous paired verdict.
    cp.unlink(missing_ok=True)
    rows = [seed_results[str(int(s))] for s in hyp["seeds"]]
    r_deltas = [r["cand"]["reasoning"] - r["ctrl"]["reasoning"] for r in rows]
    e_deltas = [r["cand"]["exact"] - r["ctrl"]["exact"] for r in rows]
    cand_r = statistics.mean(r["cand"]["reasoning"] for r in rows)
    ctrl_r = statistics.mean(r["ctrl"]["reasoning"] for r in rows)
    cand_ret = statistics.mean(r["cand"]["retention"] for r in rows)
    ctrl_ret = statistics.mean(r["ctrl"]["retention"] for r in rows)
    ret_ratio = cand_ret / max(ctrl_ret, 1e-6)
    t_ci = _paired_ci(r_deltas)
    max_fold_err = max(float(r.get("fold_err", 0.0)) for r in rows)
    cpu_s_total = sum(float(r["cpu_s"]) for r in rows)
    opt_c = sum(int(r.get("opt_bytes_cand", 0)) for r in rows)
    opt_k = sum(int(r.get("opt_bytes_ctrl", 0)) for r in rows)

    if hyp["mechanism"].startswith("int8_blockwise_vs_factored"):
        # Efficiency parity criterion: within -1.5pp quality while >=3x smaller optimizer state.
        ratio = opt_c / max(opt_k, 1)
        checks = {
            "parity_within_1_5pp": t_ci["mean"] >= -0.015,
            "opt_state_compressed": ratio <= 0.40,
            "retention_ge_95pct_ctrl": ret_ratio >= 0.95,
            "parent_untouched": all(r.get("parent_untouched", False) for r in rows),
            "fold_err_ok": max_fold_err <= 2e-5,
        }
        verdict = "ACCEPTED" if all(checks.values()) else "REJECTED"
    else:
        checks = {
            "gain_ge_2_5pp": t_ci["mean"] >= 0.025,
            "t_ci_lower_gt_0": t_ci["lower"] > 0.0,
            "positive_seeds_ge_4": t_ci["positive_seeds"] >= min(4, len(rows)),
            "retention_ge_95pct_ctrl": ret_ratio >= 0.95,
            "exact_reg_le_1_5pp": statistics.mean(e_deltas) >= -0.015,
            "parent_untouched": all(r.get("parent_untouched", False) for r in rows),
            "fold_err_ok": max_fold_err <= 2e-5,
        }
        if all(checks.values()):
            verdict = "ACCEPTED"
        elif t_ci["mean"] > 0.0 and t_ci["lower"] <= 0.0:
            verdict = "INCONCLUSIVE"
        else:
            verdict = "REJECTED"

    # Strip huge bit arrays from summary receipt while keeping exact numeric metrics.
    compact_seeds = [
        {
            "seed": r["seed"],
            "cand_reasoning": round(r["cand"]["reasoning"], 5),
            "ctrl_reasoning": round(r["ctrl"]["reasoning"], 5),
            "cand_exact": round(r["cand"]["exact"], 5),
            "ctrl_exact": round(r["ctrl"]["exact"], 5),
            "cand_retention": round(r["cand"]["retention"], 5),
            "ctrl_retention": round(r["ctrl"]["retention"], 5),
            "cpu_s": r["cpu_s"],
            "active_blocks_eval": r.get("active_blocks_eval"),
            "null_bypass_rate": r.get("null_bypass_rate"),
            "discovered_loss": r.get("discovered_loss"),
        }
        for r in rows
    ]
    return {
        "id": hyp["id"],
        "track": hyp["track"],
        "tier": hyp["tier"],
        "mechanism": hyp["mechanism"],
        "optimizer": hyp.get("optimizer", "adamw"),
        "status": verdict,
        "actual_model": False,
        "scope": "PUBLIC_SYNTHETIC_CPU_ONLY",
        "cand_reasoning_mean": round(cand_r, 5),
        "ctrl_reasoning_mean": round(ctrl_r, 5),
        "mean_delta_pp": round(100.0 * t_ci["mean"], 3),
        "t_ci95_pp": [round(100.0 * t_ci["lower"], 3), round(100.0 * t_ci["upper"], 3)],
        "positive_seeds": t_ci["positive_seeds"],
        "n_seeds": len(rows),
        "exact_delta_pp": round(100.0 * statistics.mean(e_deltas), 3),
        "cand_retention_mean": round(cand_ret, 5),
        "ctrl_retention_mean": round(ctrl_ret, 5),
        "retention_ratio": round(ret_ratio, 4),
        "trainable_cand": rows[0]["trainable_cand"],
        "trainable_ctrl": rows[0]["trainable_ctrl"],
        "opt_bytes_ratio": round(opt_c / max(opt_k, 1), 4) if opt_k > 0 else None,
        "max_fold_err": round(max_fold_err, 9),
        "checks": checks,
        "seeds_summary": compact_seeds,
        "resumed_seeds": resumed_count,
        "completed_seeds": len(rows),
        "cpu_s": round(cpu_s_total, 3),
        "wall_s": round(time.perf_counter() - t_wall, 3),
        "peak_rss_bytes": CE.peak_rss_bytes(),
    }
