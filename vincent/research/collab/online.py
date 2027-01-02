"""Online (teacher-free) collaborative distillation among peers trained simultaneously.

Notation: K peers with next-token logits z_k (per token), p_k^T = softmax(z_k / T), CE_k = -log p_k(y), sg = stop-grad.
All KL terms are multiplied by T^2 so their gradient scale is T-independent (Hinton et al. 2015).

DML (Zhang et al. 2018), `vincent.training.algos.dml_loss`:
    L_k = CE_k + alpha/(K-1) * sum_{j!=k} KL(sg p_j || p_k)
Tempered, asymmetric DML (`dml_asym_loss`):
    L_k = CE_k + alpha(t) T^2 * sum_{j!=k} w_kj KL(sg p_j^T || p_k^T) / sum_{j!=k} 1,
    w_kj,t = sigmoid((CE_k,t - CE_j,t) / tau)   (per token, detached)
  => peer k imitates peer j mainly on tokens where j assigns the gold token more probability than k does, so a better
  peer is not dragged towards a worse one; alpha(t) ramps linearly from 0 over the first `ramp` fraction of training.
KDCL (Guo et al. 2020), `kdcl_loss`: an ensemble teacher z_t built from all peers (detached),
    naive:    z_t = mean_k z_k
    minlogit: z_t[c] = min_k (z_k[c] - z_k[y]) (per class, after centring each peer at its gold logit; the gold class
              gets 0 and every competitor its least-confusing value: the ensemble most confident in y)
    L = sum_k CE_k + lambda T^2 KL(p_t^T || p_k^T).
ONE (Lan et al. 2018), `ONEModel` / `one_loss`: shared low layers, m branches (upper layers + head) and a gate
g = softmax(W h_shared) per token; teacher z_e = sum_i g_i z_i;
    L = sum_i CE(z_i) + CE(z_e) + T^2 sum_i KL(sg p_e^T || p_i^T).
  The gate is trained only through CE(z_e). Any branch can be exported as a stand-alone TinyLM of the peer's size.
Bidirectional large<->small (`bidirectional_loss`):
    L_L = CE_L + beta  T^2 KL(sg p_S^T || p_L^T)      (teacher also learns from student; beta << alpha)
    L_S = CE_S + alpha T^2 KL(sg p_L^T || p_S^T)
  beta=0 is ordinary online KD (teacher trained concurrently on labels only).
"""
from __future__ import annotations

import copy
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from vincent.training import algos
from vincent.training.tinylm import TinyLM

from .common import ce_tokens, kl_tokens, masked_mean


def dml_loss(models: Sequence[nn.Module], ids, mask, alpha: float = 1.0) -> torch.Tensor:
    return algos.dml_loss(models, ids, mask, alpha=alpha)[0]


def dml_asym_loss(models: Sequence[nn.Module], ids, mask, alpha: float = 1.0, T: float = 2.0, tau: float = 0.5,
                  progress: float = 1.0, ramp: float = 0.3) -> torch.Tensor:
    m = mask[:, 1:]
    outs = [mod(ids)[:, :-1] for mod in models]
    ces = [ce_tokens(z, ids, mask) for z in outs]
    a = alpha * min(1.0, progress / ramp) if ramp > 0 else alpha
    total = 0.0
    for k, zk in enumerate(outs):
        kl = 0.0
        for j, zj in enumerate(outs):
            if j == k:
                continue
            w = torch.sigmoid((ces[k] - ces[j]).detach() / tau)
            kl = kl + masked_mean(w * kl_tokens(zj.detach(), zk, T), m)
        total = total + masked_mean(ces[k], m) + a * T * T * kl / max(1, len(outs) - 1)
    return total


def kdcl_teacher(logits: Sequence[torch.Tensor], gold: torch.Tensor, mode: str = "minlogit") -> torch.Tensor:
    """Ensemble teacher logits [B, T, V] from peer logits (detached). gold: [B, T] target ids."""
    Z = torch.stack([z.detach() for z in logits])                       # [K,B,T,V]
    if mode == "naive":
        return Z.mean(0)
    if mode == "minlogit":
        zy = Z.gather(-1, gold[None, ..., None].expand(Z.shape[0], *gold.shape, 1))
        return (Z - zy).min(0).values
    raise ValueError(mode)


def kdcl_loss(models: Sequence[nn.Module], ids, mask, lam: float = 1.0, T: float = 2.0, mode: str = "minlogit") -> torch.Tensor:
    m = mask[:, 1:]
    outs = [mod(ids)[:, :-1] for mod in models]
    zt = kdcl_teacher(outs, ids[:, 1:], mode)
    return sum(masked_mean(ce_tokens(z, ids, mask), m) + lam * T * T * masked_mean(kl_tokens(zt, z, T), m) for z in outs)


class ONEModel(nn.Module):
    """ONE: shared embeddings + blocks[:split] of one TinyLM; m branches = blocks[split:] + final norm + head, each
    taken from an independently initialised TinyLM (seed+i) so branches start diverse."""

    def __init__(self, base: TinyLM, m: int = 3, split: int = 1, seed: int = 0):
        super().__init__()
        self.c, self.split = base.c, split
        self.emb, self.pos = base.emb, base.pos
        self.shared = nn.ModuleList(base.blocks[:split])
        self.branches = nn.ModuleList()
        for i in range(m):
            donor = TinyLM(base.c, seed=seed * 101 + 17 + i)
            self.branches.append(nn.ModuleDict({"blocks": nn.ModuleList(donor.blocks[split:]), "nf": donor.nf, "head": donor.head}))
        torch.manual_seed(seed)
        self.gate = nn.Linear(base.c.d, m)

    def forward(self, ids) -> Tuple[List[torch.Tensor], torch.Tensor]:
        T = ids.shape[1]
        h = self.emb(ids) + self.pos(torch.arange(T, device=ids.device))
        for b in self.shared:
            h = b(h)
        outs = []
        for br in self.branches:
            x = h
            for b in br["blocks"]:
                x = b(x)
            outs.append(br["head"](br["nf"](x)))
        g = F.softmax(self.gate(h), -1)                                  # [B,T,m]
        ens = (torch.stack(outs, -1) * g[..., None, :]).sum(-1)
        return outs, ens

    def export_branch(self, i: int) -> TinyLM:
        """Stand-alone TinyLM = shared trunk + branch i (deployment cost of ONE peer = one model)."""
        m = TinyLM(self.c)
        m.emb.load_state_dict(self.emb.state_dict())
        m.pos.load_state_dict(self.pos.state_dict())
        for k, b in enumerate(self.shared):
            m.blocks[k].load_state_dict(b.state_dict())
        br = self.branches[i]
        for k, b in enumerate(br["blocks"]):
            m.blocks[self.split + k].load_state_dict(b.state_dict())
        m.nf.load_state_dict(br["nf"].state_dict())
        m.head.load_state_dict(br["head"].state_dict())
        return m.eval()


class ONEEnsemble(nn.Module):
    """Gated-ensemble view of a ONEModel for decoding."""

    def __init__(self, one: ONEModel):
        super().__init__()
        self.one = one

    def forward(self, ids):
        return self.one(ids)[1]


def one_loss(model: ONEModel, ids, mask, T: float = 2.0, lam: float = 1.0) -> torch.Tensor:
    m = mask[:, 1:]
    outs, ens = model(ids)
    outs, ens = [z[:, :-1] for z in outs], ens[:, :-1]
    loss = masked_mean(ce_tokens(ens, ids, mask), m)
    for z in outs:
        loss = loss + masked_mean(ce_tokens(z, ids, mask), m) + lam * T * T * masked_mean(kl_tokens(ens.detach(), z, T), m)
    return loss


def bidirectional_loss(large: nn.Module, small: nn.Module, ids, mask, alpha: float = 1.0, beta: float = 0.2,
                       T: float = 2.0) -> Tuple[torch.Tensor, Dict[str, float]]:
    m = mask[:, 1:]
    zl, zs = large(ids)[:, :-1], small(ids)[:, :-1]
    cl, cs = masked_mean(ce_tokens(zl, ids, mask), m), masked_mean(ce_tokens(zs, ids, mask), m)
    loss = cl + cs + alpha * T * T * masked_mean(kl_tokens(zl.detach(), zs, T), m)
    if beta:
        loss = loss + beta * T * T * masked_mean(kl_tokens(zs.detach(), zl, T), m)
    return loss, {"ce_large": float(cl.detach()), "ce_small": float(cs.detach())}


def kd_from_frozen(teacher: nn.Module, student: nn.Module, ids, mask, alpha: float = 1.0, T: float = 2.0) -> torch.Tensor:
    m = mask[:, 1:]
    with torch.no_grad():
        zt = teacher(ids)[:, :-1]
    zs = student(ids)[:, :-1]
    return masked_mean(ce_tokens(zs, ids, mask), m) + alpha * T * T * masked_mean(kl_tokens(zt, zs, T), m)


def clone(m: nn.Module) -> nn.Module:
    return copy.deepcopy(m)
