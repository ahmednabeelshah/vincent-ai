"""Verification helpers for the low memory step: saved tensor profile (the memory bottleneck), gradient, loss and optimizer parity against the
unmodified full batch step, and peak memory per variant. Used by tests/test_learning_control_lowmem.py (small model) and by
experiments/learning_control/lowmem_verify.py (full size fixture on a GitHub runner). CPU only."""
from __future__ import annotations

import collections
import json
import resource
import time
from typing import Dict, List, Optional

import torch

from . import control as C
from . import lowmem as LM
from . import mechanisms as M

GIB = 2 ** 30


def rss_gib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576


class FakeEnc:
    """Stands in for ControlEncoder: returns one fixed padded batch so reference and low memory steps see the same tensors."""

    def __init__(self, x, y, w, lp, letter_ids, answer_weight=1.0):
        self.t = (x, y, w, lp)
        self.letter_ids, self.answer_weight = list(letter_ids), answer_weight

    def batch(self, tasks, rotations):
        return self.t


def make_batch(B: int, T: int, vocab: int, seed: int = 0, answer_weight: float = 1.0):
    """Right padded batch with unequal prompt and response lengths, a letter plus end token in the response of most rows, and a few rows
    without a letter (lp = -1), so token counts, row counts and padding all differ between rows (the hard case for exact accumulation)."""
    g = torch.Generator().manual_seed(seed)
    pad, end = 0, 1
    letters = [10, 11, 12, 13]
    x = torch.full((B, T), pad, dtype=torch.long)
    y = torch.full((B, T), -100, dtype=torch.long)
    w = torch.zeros((B, T))
    lp = torch.full((B,), -1, dtype=torch.long)
    for i in range(B):
        n = int(torch.randint(T // 2, T + 1, (1,), generator=g))
        p = int(torch.randint(T // 8 + 1, max(T // 4 + 2, T // 8 + 3), (1,), generator=g))
        row = torch.randint(20, vocab, (n,), generator=g)
        x[i, :n] = row
        y[i, p:n] = row[p:]
        w[i, :n] = 1.0
        if i % 5 != 4 and n - p >= 4:
            pos = n - 2
            x[i, pos] = letters[int(torch.randint(0, 4, (1,), generator=g))]
            x[i, pos + 1] = end
            y[i, pos], y[i, pos + 1] = x[i, pos], end
            lp[i] = pos
            if answer_weight != 1.0:
                w[i, pos] = answer_weight
    return x, y, w, lp, letters


def flat_grads(params) -> torch.Tensor:
    return torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1) for p in params])


def grad_stats(a: torch.Tensor, b: torch.Tensor) -> Dict[str, float]:
    d = (a - b).abs()
    na = float(a.norm())
    a64, b64 = a.double(), b.double()
    return {"max_abs_diff": float(d.max()), "rel_l2": float((a64 - b64).norm() / max(float(a64.norm()), 1e-30)),
            "cosine": float(torch.dot(a64, b64) / max(float(a64.norm() * b64.norm()), 1e-30)), "ref_l2": na, "ref_max_abs": float(a.abs().max())}


def make_trainable(ctl: torch.nn.Module) -> List[torch.nn.Parameter]:
    ctl.requires_grad_(False)
    for p in ctl.parameters():
        p.requires_grad_(True)
    return [p for p in ctl.parameters() if p.requires_grad]


def parity(ctl: torch.nn.Module, B: int, T: int, vocab: int, *, micro_bs: int, aux_mode: str = "exact", branch_mode: str = "recompute",
           choice_aux: float = 0.5, answer_weight: float = 1.0, seed: int = 0, lr: float = 5e-4) -> Dict:
    """Reference: unmodified ControlTrainer step on the full batch. Candidate: LowMemTrainer. Same weights, same batch."""
    x, y, w, lp, letters = make_batch(B, T, vocab, seed, answer_weight)
    enc = FakeEnc(x, y, w, lp, letters, answer_weight)
    params = make_trainable(ctl)
    snap = [p.detach().clone() for p in params]
    ctl.train()
    LM.disable(ctl)
    for p in params:
        p.grad = None
    ref_tr = C.ControlTrainer(ctl, enc, lr=lr, bs=B, choice_aux=choice_aux)
    ref_loss = ref_tr._backward([None] * B, [0] * B)
    ref_g = flat_grads(params).clone()
    for p in params:
        p.grad = None
    ref_tr.step([None] * B, 100)                       # full step: clip, lr schedule, AdamW
    ref_after = torch.cat([p.detach().reshape(-1) for p in params]).clone()
    with torch.no_grad():
        for p, s in zip(params, snap):
            p.copy_(s)
    lm_tr = LM.LowMemTrainer(ctl, enc, lr=lr, bs=B, choice_aux=choice_aux, micro_bs=micro_bs, aux_mode=aux_mode, branch_mode=branch_mode)
    for p in params:
        p.grad = None
    lm_loss = lm_tr._backward([None] * B, [0] * B)
    lm_g = flat_grads(params).clone()
    for p in params:
        p.grad = None
    lm_tr.step([None] * B, 100)
    lm_after = torch.cat([p.detach().reshape(-1) for p in params]).clone()
    LM.disable(ctl)
    with torch.no_grad():
        for p, s in zip(params, snap):
            p.copy_(s)
    start = torch.cat([s.reshape(-1) for s in snap])
    upd_ref, upd_lm = ref_after - start, lm_after - start
    out = {"B": B, "T": T, "micro_bs": micro_bs, "aux_mode": aux_mode, "branch_mode": branch_mode, "choice_aux": choice_aux, "answer_weight": answer_weight,
           "loss_ref": ref_loss, "loss_lowmem": lm_loss, "loss_abs_diff": abs(ref_loss - lm_loss),
           "grad": grad_stats(ref_g, lm_g),
           "param_after_step_max_abs_diff": float((ref_after - lm_after).abs().max()), "lr": lr,
           "update_rel_l2": float((upd_ref - upd_lm).norm() / max(float(upd_ref.norm()), 1e-30)),
           "n_params": int(ref_g.numel()), "branches_changed": lm_tr.branches_changed}
    return out


def saved_profile(ctl: torch.nn.Module, x, y, mode: str) -> Dict:
    """Bytes of unique storages saved for backward (the calib.py method), split into dequantized frozen weights and everything else."""
    LM.disable(ctl)
    LM.enable(ctl, mode)
    q_shapes = set()
    for mod in ctl.modules():
        for _, b in mod.named_buffers(recurse=False):
            if b.dtype == torch.int8:
                q_shapes.add(tuple(b.shape))
    own = {p.data_ptr() for p in ctl.parameters()} | {b.data_ptr() for b in ctl.buffers()}
    seen: Dict[int, int] = {}
    cats = collections.Counter()
    cnt = collections.Counter()

    def pack(t):
        if t.numel() == 0 or t.data_ptr() in own:
            return t
        st = t.untyped_storage()
        k = st.data_ptr()
        if k in seen:
            return t
        seen[k] = st.nbytes()
        dq = t.dtype == torch.float32 and (tuple(t.shape) in q_shapes or (t.dim() == 2 and tuple(reversed(tuple(t.shape))) in q_shapes))
        c = "dequantized_frozen_weight_fp32" if dq else "activation_or_other"
        cats[c] += st.nbytes()
        cnt[c] += 1
        return t

    ctl.train()
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        loss = ctl(x, labels=y)["loss"]
    del loss
    LM.disable(ctl)
    return {"mode": mode, "saved_GiB": {k: round(v / GIB, 4) for k, v in cats.items()}, "saved_count": dict(cnt),
            "total_saved_GiB": round(sum(cats.values()) / GIB, 4)}


def measure_step(ctl: torch.nn.Module, B: int, T: int, vocab: int, *, micro_bs: Optional[int], branch_mode: str, reps: int = 3, lr: float = 5e-4) -> Dict:
    """Seconds per optimizer step and peak RSS of the whole process (call in a fresh process for a clean peak)."""
    x, y, w, lp, letters = make_batch(B, T, vocab, 0)
    enc = FakeEnc(x, y, w, lp, letters)
    params = make_trainable(ctl)
    base = rss_gib()
    if micro_bs is None:
        LM.disable(ctl)
        tr = C.ControlTrainer(ctl, enc, lr=lr, bs=B, choice_aux=0.5)
    else:
        tr = LM.LowMemTrainer(ctl, enc, lr=lr, bs=B, choice_aux=0.5, micro_bs=micro_bs, aux_mode="exact", branch_mode=branch_mode)
    ts = []
    for _ in range(reps):
        t0 = time.time()
        tr.step([None] * B, 100)
        ts.append(round(time.time() - t0, 2))
    return {"B": B, "T": T, "micro_bs": micro_bs, "branch_mode": branch_mode if micro_bs is not None else "off", "rss_before_step_GiB": round(base, 2),
            "peak_rss_GiB": round(rss_gib(), 2), "step_seconds": ts, "trainable_params": int(sum(p.numel() for p in params))}
