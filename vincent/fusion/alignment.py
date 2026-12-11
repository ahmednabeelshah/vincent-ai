"""Hidden-state alignment between two models with different tokenizers and widths.

1. Run both models on shared text and keep positions where both have read exactly the
   same character prefix (token boundaries coincide), so paired states describe the
   same context.
2. Per layer pair: linear CKA (representation similarity, invariant to rotation and
   isotropic scale) and held-out R^2 of a ridge least-squares projection (linear
   predictability).
3. Choose a layer correspondence by dynamic programming over monotone (order-preserving)
   matchings of receiver layers to donor layers.
4. Fit projections for the chosen pairs: closed-form ridge least squares and a small
   learned MLP; the linear map initialises fusion projections.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn

from vincent.fusion.adapters import FusionMember
from vincent.fusion.tokenization import encode_batch, exact_boundary_pairs


@torch.no_grad()
def collect_hidden_states(member: FusionMember, texts: Sequence[str]):
    """Returns ``(hidden_states, ends)``; ``hidden_states[k]`` is (B, T, d), k=0 embeddings."""
    enc = encode_batch(member.tokenizer, texts)
    was = member.model.training
    member.model.eval()
    _, hs = member.adapter.run(member.model, enc.ids, return_hidden=True)
    member.model.train(was)
    return [h.float() for h in hs], enc.ends


@torch.no_grad()
def paired_states(a: FusionMember, b: FusionMember, texts: Sequence[str]):
    """Hidden states of both models at shared token boundaries.

    Returns ``(Xa, Xb)``: lists over layers (embedding + each block) of (N, d) matrices.
    """
    hsa, ea = collect_hidden_states(a, texts)
    hsb, eb = collect_hidden_states(b, texts)
    pairs = exact_boundary_pairs(ea, eb)
    if not pairs:
        raise ValueError("no shared token boundaries between the two tokenizations")
    bi = torch.tensor([p[0] for p in pairs])
    ia = torch.tensor([p[1] for p in pairs])
    ib = torch.tensor([p[2] for p in pairs])
    return [h[bi, ia] for h in hsa], [h[bi, ib] for h in hsb]


def linear_cka(x: torch.Tensor, y: torch.Tensor) -> float:
    x = x.double() - x.double().mean(0)
    y = y.double() - y.double().mean(0)
    hsic = (y.T @ x).norm() ** 2
    den = (x.T @ x).norm() * (y.T @ y).norm()
    return float(hsic / den) if den > 0 else 0.0


def fit_linear(x: torch.Tensor, y: torch.Tensor, ridge: float = 1e-3) -> Tuple[torch.Tensor, torch.Tensor]:
    """Ridge least squares ``y ~ x @ W.T + b``; returns ``(W, b)`` with W of shape (dy, dx)."""
    x, y = x.double(), y.double()
    mx, my = x.mean(0), y.mean(0)
    xc, yc = x - mx, y - my
    lam = ridge * xc.pow(2).sum(0).mean().clamp(min=1e-12)
    a = xc.T @ xc + lam * torch.eye(x.shape[1], dtype=x.dtype)
    w = torch.linalg.solve(a, xc.T @ yc).T
    b = my - mx @ w.T
    return w.float(), b.float()


def r2_score(pred: torch.Tensor, y: torch.Tensor) -> float:
    ss_res = (y - pred).pow(2).sum()
    ss_tot = (y - y.mean(0)).pow(2).sum()
    return float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0


def _split(n: int, frac: float = 0.75, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g)
    k = max(1, int(n * frac))
    return perm[:k], perm[k:]


def linear_predictability(x: torch.Tensor, y: torch.Tensor, ridge: float = 1e-3, seed: int = 0) -> float:
    tr, te = _split(x.shape[0], seed=seed)
    w, b = fit_linear(x[tr], y[tr], ridge)
    return r2_score(x[te] @ w.T + b, y[te])


class MLPProjection(nn.Module):
    def __init__(self, d_in: int, d_out: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.Linear(hidden, d_out))

    def forward(self, x):
        return self.net(x)


def fit_mlp(x: torch.Tensor, y: torch.Tensor, hidden: int = 128, steps: int = 300, lr: float = 3e-3,
            seed: int = 0) -> Tuple[MLPProjection, float, float]:
    """Learn an MLP projection; returns (module, train R^2, held-out R^2). Inputs/targets standardised."""
    torch.manual_seed(seed)
    tr, te = _split(x.shape[0], seed=seed)
    mx, sx = x[tr].mean(0), x[tr].std(0).clamp(min=1e-6)
    my, sy = y[tr].mean(0), y[tr].std(0).clamp(min=1e-6)
    m = MLPProjection(x.shape[1], y.shape[1], hidden)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    xs, ys = (x - mx) / sx, (y - my) / sy
    for _ in range(steps):
        loss = (m(xs[tr]) - ys[tr]).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        p_tr, p_te = m(xs[tr]) * sy + my, m(xs[te]) * sy + my
    return m, r2_score(p_tr, y[tr]), r2_score(p_te, y[te])


def monotone_layer_matching(score: np.ndarray) -> Tuple[List[int], float]:
    """Assign each receiver layer i (rows) a donor layer f(i) (cols), f non-decreasing,
    maximising sum_i score[i, f(i)]. O(R * D) dynamic programme with prefix maxima."""
    R, D = score.shape
    best = np.full((R, D), -np.inf)
    arg = np.zeros((R, D), dtype=np.int64)
    best[0] = score[0]
    for i in range(1, R):
        run_val, run_arg = -np.inf, 0
        for j in range(D):
            if best[i - 1, j] > run_val:
                run_val, run_arg = best[i - 1, j], j
            best[i, j] = run_val + score[i, j]
            arg[i, j] = run_arg
    j = int(np.argmax(best[-1]))
    total = float(best[-1, j])
    path = [j]
    for i in range(R - 1, 0, -1):
        j = int(arg[i, j])
        path.append(j)
    return path[::-1], total


@dataclass
class AlignmentResult:
    cka: np.ndarray                 # (Lr, Ld) over block outputs
    r2_donor_to_recv: np.ndarray    # held-out linear R^2, donor layer -> receiver layer
    r2_recv_to_donor: np.ndarray
    matching: List[int]             # receiver layer i -> donor layer matching[i]
    matching_score: float
    n_pairs: int
    projections: Dict[int, Dict[str, torch.Tensor]]   # receiver layer -> {"donor_to_recv": (W,b), "recv_to_donor": (W,b)}
    mlp_r2: Dict[int, Dict[str, float]]

    def to_dict(self) -> Dict[str, Any]:
        return {"cka": np.round(self.cka, 4).tolist(),
                "r2_donor_to_recv": np.round(self.r2_donor_to_recv, 4).tolist(),
                "r2_recv_to_donor": np.round(self.r2_recv_to_donor, 4).tolist(),
                "matching_recv_to_donor": self.matching, "matching_score": round(self.matching_score, 4),
                "n_paired_positions": self.n_pairs, "mlp_r2": self.mlp_r2}


def align_models(receiver: FusionMember, donor: FusionMember, texts: Sequence[str], ridge: float = 1e-2,
                 mlp_steps: int = 200, score: str = "cka") -> AlignmentResult:
    xr, xd = paired_states(receiver, donor, texts)
    xr, xd = xr[1:], xd[1:]     # block outputs only
    R, D = len(xr), len(xd)
    cka = np.zeros((R, D))
    r2_dr = np.zeros((R, D))
    r2_rd = np.zeros((R, D))
    for i in range(R):
        for j in range(D):
            cka[i, j] = linear_cka(xr[i], xd[j])
            r2_dr[i, j] = linear_predictability(xd[j], xr[i], ridge)
            r2_rd[i, j] = linear_predictability(xr[i], xd[j], ridge)
    mat = cka if score == "cka" else r2_dr
    matching, total = monotone_layer_matching(mat)
    projections, mlp_r2 = {}, {}
    for i, j in enumerate(matching):
        xdn = xd[j] * torch.rsqrt(xd[j].pow(2).mean(-1, keepdim=True) + 1e-6)
        projections[i] = {"donor_to_recv": fit_linear(xd[j], xr[i], ridge), "recv_to_donor": fit_linear(xr[i], xd[j], ridge),
                          "donor_norm_to_recv": fit_linear(xdn, xr[i], ridge)}
        if mlp_steps:
            _, tr, te = fit_mlp(xd[j], xr[i], steps=mlp_steps)
            mlp_r2[i] = {"donor_layer": j, "linear_heldout": round(float(r2_dr[i, j]), 4),
                         "mlp_train": round(tr, 4), "mlp_heldout": round(te, 4)}
    return AlignmentResult(cka=cka, r2_donor_to_recv=r2_dr, r2_recv_to_donor=r2_rd, matching=matching,
                           matching_score=total, n_pairs=int(xr[0].shape[0]), projections=projections, mlp_r2=mlp_r2)
