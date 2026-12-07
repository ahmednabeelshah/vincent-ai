"""Data-aware and searched model merging on state dicts of compatible models (same architecture, same base).

Complements `vincent.training.merge` (SLERP / TIES / DARE / task arithmetic, which are data-free) with three methods
that look at data or at a validation score.

Fisher merging  (Matena & Raffel 2022)
    Model i is read as a diagonal Gaussian posterior N(theta_i, F_i^-1) with F_i the diagonal empirical Fisher
        F_i = E_x[(d/dtheta log p(y|x; theta_i))^2].
    The mode of the product of these posteriors (weights lambda_i) is, per parameter k,
        theta*_k = sum_i lambda_i F_ik theta_ik / sum_i lambda_i F_ik .
    Parameters the Fisher says model i does not care about (F_ik ~ 0) are taken from the other models. With equal Fishers
    this is the lambda-weighted average. A floor `eps` keeps the ratio defined where every Fisher is 0.

RegMean  (Jin et al. 2023)
    For one linear layer y = x W (W: in x out) and model i with input Gram G_i = X_i^T X_i, minimise the merged layer's
    output deviation from every model's own output:
        W* = argmin_W sum_i ||X_i W - X_i W_i||_F^2   =>   W* = (sum_i G_i)^-1 sum_i G_i W_i .
    Off-diagonal entries of G_i are shrunk by alpha in [0, 1] (G_i <- alpha G_i + (1 - alpha) diag G_i), which regularises
    the solve (alpha = 0 is a diagonal, per-input-feature weighted average; alpha = 1 the exact least-squares merge).
    Non-linear parameters (embeddings, norms, biases) are averaged.

Coefficient search
    Task arithmetic with one coefficient per specialist, theta = base + sum_i c_i tau_i, tau_i = theta_i - theta_base. The
    coefficients are chosen by (seeded) random search on a DEV score (a user-supplied callable), never on test data. The
    search always evaluates the uniform-coefficient candidates first, so it can never return something worse on dev than the
    best uniform task-arithmetic merge.
"""
from __future__ import annotations

import random
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import algos
from ..merge import check_compatible
from ..tinylm import PAD, collate
from .data import Pair

SD = Dict[str, torch.Tensor]


# ------------------------------------------------------------------ Fisher merging
def fisher_diag(model: nn.Module, data: Sequence[Pair], n: int = 64, seed: int = 0) -> SD:
    """Diagonal empirical Fisher from PER-EXAMPLE squared gradients of the completion NLL of the gold answer, keyed like
    state_dict() (non-trainable / unused parameters get zeros)."""
    items = list(data)
    random.Random(seed).shuffle(items)
    items = items[:n]
    params = {k: p for k, p in model.named_parameters()}
    fis = {k: torch.zeros_like(p) for k, p in params.items()}
    was = model.training
    model.eval()
    for ex in items:
        model.zero_grad(set_to_none=True)
        loss, _ = algos.sft_loss(model, *collate([ex]))
        loss.backward()
        for k, p in params.items():
            if p.grad is not None:
                fis[k] += p.grad.detach() ** 2
    model.zero_grad(set_to_none=True)
    model.train(was)
    out = {k: v / max(1, len(items)) for k, v in fis.items()}
    for k, v in model.state_dict().items():           # buffers etc.
        out.setdefault(k, torch.zeros_like(v))
    return out


def fisher_merge(sds: Sequence[SD], fishers: Sequence[SD], weights: Optional[Sequence[float]] = None, eps: float = 1e-8) -> SD:
    """theta*_k = sum_i w_i F_ik theta_ik / sum_i w_i F_ik. Integer tensors are copied from the first model."""
    check_compatible(*sds)
    w = list(weights) if weights is not None else [1.0] * len(sds)
    out: SD = {}
    for k in sds[0]:
        if not sds[0][k].is_floating_point():
            out[k] = sds[0][k].clone()
            continue
        num = sum(wi * f[k] * s[k] for wi, f, s in zip(w, fishers, sds))
        den = sum(wi * f[k] for wi, f in zip(w, fishers))
        plain = sum(wi * s[k] for wi, s in zip(w, sds)) / sum(w)
        out[k] = torch.where(den > eps, num / den.clamp_min(eps), plain)     # where no model has Fisher mass: plain average
    return out


# ------------------------------------------------------------------ RegMean
def collect_grams(model: nn.Module, data: Sequence[Pair], bs: int = 64, max_items: Optional[int] = None) -> Dict[str, torch.Tensor]:
    """Input Gram matrices G = sum_t x_t x_t^T (in x in) for every nn.Linear, keyed by the module name. Padding positions
    (token id 0) are excluded, so G only reflects real tokens. The sum (not mean) matters when sizes differ across models."""
    items = list(data)[: max_items or len(data)]
    grams: Dict[str, torch.Tensor] = {}
    state = {"keep": None}
    hooks = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            def hook(m, inp, out, name=name):
                x = inp[0].detach().double()
                keep = state["keep"]
                x = x[keep] if (keep is not None and keep.shape == x.shape[:2]) else x.reshape(-1, x.shape[-1])
                g = x.t() @ x
                grams[name] = grams[name] + g if name in grams else g
            hooks.append(mod.register_forward_hook(hook))
    was = model.training
    model.eval()
    try:
        with torch.no_grad():
            for i in range(0, len(items), bs):
                ids, _ = collate(items[i:i + bs])
                state["keep"] = ids != PAD
                model(ids)
    finally:
        for h in hooks:
            h.remove()
        model.train(was)
    return grams


def regmean(sds: Sequence[SD], grams: Sequence[Dict[str, torch.Tensor]], alpha: float = 0.9, ridge: float = 1e-6) -> SD:
    """RegMean over the linear layers named in `grams`; everything else (and biases) is averaged."""
    check_compatible(*sds)
    n = len(sds)
    out: SD = {k: (sum(s[k] for s in sds) / n if sds[0][k].is_floating_point() else sds[0][k].clone()) for k in sds[0]}
    for name in grams[0]:
        key = name + ".weight"
        if key not in out:
            continue
        gs = []
        for g in grams:
            G = g[name]
            gs.append(alpha * G + (1 - alpha) * torch.diag(torch.diag(G)))
        Gsum = sum(gs)
        rhs = sum(G @ s[key].double().t() for G, s in zip(gs, sds))           # (in x out)
        reg = ridge * torch.diag(Gsum).mean().clamp_min(1e-12) * torch.eye(Gsum.shape[0], dtype=Gsum.dtype)
        W = torch.linalg.solve(Gsum + reg, rhs)
        out[key] = W.t().to(sds[0][key].dtype).contiguous()
    return out


# ------------------------------------------------------------------ coefficient search
def weighted_task_arithmetic(base: SD, models: Sequence[SD], coefs: Sequence[float]) -> SD:
    """theta = base + sum_i c_i (theta_i - theta_base) on floating tensors; the rest is copied from base."""
    check_compatible(base, *models)
    out = {k: v.clone() for k, v in base.items()}
    for k in base:
        if base[k].is_floating_point():
            out[k] = base[k] + sum(c * (m[k] - base[k]) for c, m in zip(coefs, models))
    return out


def coefficient_search(base: SD, models: Sequence[SD], score_fn: Callable[[SD], float], budget: int = 24, seed: int = 0,
                       lo: float = 0.0, hi: float = 1.5, uniform_grid: Sequence[float] = (0.3, 0.5, 0.7, 1.0)
                       ) -> Tuple[List[float], float, List[Tuple[List[float], float]]]:
    """Maximise score_fn(merged state dict) over per-specialist coefficients. Evaluates `uniform_grid` first (c_i = c for all
    i), then `budget` seeded uniform samples on [lo, hi]^n, then a short local refinement around the incumbent. Returns
    (best coefficients, best score, full history of (coefs, score))."""
    n = len(models)
    rng = random.Random(seed)
    hist: List[Tuple[List[float], float]] = []

    def ev(c: List[float]) -> float:
        s = float(score_fn(weighted_task_arithmetic(base, models, c)))
        hist.append((list(c), s))
        return s

    for c in uniform_grid:
        ev([c] * n)
    for _ in range(budget):
        ev([rng.uniform(lo, hi) for _ in range(n)])
    best_c, best_s = max(hist, key=lambda t: t[1])
    for _ in range(max(1, budget // 2)):          # local refinement: Gaussian perturbation of the incumbent
        cand = [min(hi, max(lo, ci + rng.gauss(0, 0.1))) for ci in best_c]
        s = ev(cand)
        if s > best_s:
            best_c, best_s = cand, s
    return list(best_c), best_s, hist
