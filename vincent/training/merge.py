"""Model merging on state dicts of COMPATIBLE models (same architecture, same base).

Task vector tau_i = theta_i - theta_base.
SLERP   theta = sin((1-t)Omega)/sin(Omega) * a + sin(t Omega)/sin(Omega) * b, Omega = angle between flattened a,b (per tensor);
        falls back to LERP when nearly colinear.  Interpolates direction on the sphere, preserving norm better than LERP.
TIES    (Yadav et al. 2023) trim: keep top-k% |tau_i| per model; elect sign: sgn(sum_i tau_i); disjoint mean: average only the
        entries whose sign agrees with the elected sign.  theta = base + lambda * merged_tau.
DARE    (Yu et al. 2023) randomly DROP fraction p of each tau_i's entries and RESCALE survivors by 1/(1-p) (unbiased), then
        sum/average (optionally followed by TIES sign election: 'dare_ties').
Compatibility is checked (keys + shapes) before any merge; incompatible inputs raise ValueError.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import torch

SD = Dict[str, torch.Tensor]


def check_compatible(*sds: SD) -> None:
    k0 = set(sds[0])
    for i, s in enumerate(sds[1:], 1):
        if set(s) != k0:
            raise ValueError(f"model {i} has different parameter names")
        for k in k0:
            if s[k].shape != sds[0][k].shape:
                raise ValueError(f"shape mismatch at {k}: {tuple(s[k].shape)} vs {tuple(sds[0][k].shape)}")


def _floating(t: torch.Tensor) -> bool:
    return t.is_floating_point()


def slerp_tensor(a: torch.Tensor, b: torch.Tensor, t: float, eps: float = 1e-6) -> torch.Tensor:
    af, bf = a.flatten().double(), b.flatten().double()
    na, nb = af.norm(), bf.norm()
    if na < eps or nb < eps:
        return (1 - t) * a + t * b
    cos = torch.clamp((af / na) @ (bf / nb), -1, 1)
    om = torch.acos(cos)
    if om.abs() < 1e-4:
        return (1 - t) * a + t * b
    s = torch.sin(om)
    return (torch.sin((1 - t) * om) / s * af + torch.sin(t * om) / s * bf).view_as(a).to(a.dtype)


def slerp(a: SD, b: SD, t: float = 0.5) -> SD:
    check_compatible(a, b)
    return {k: slerp_tensor(a[k], b[k], t) if _floating(a[k]) else a[k].clone() for k in a}


def task_vectors(base: SD, models: Sequence[SD]):
    check_compatible(base, *models)
    return [{k: m[k] - base[k] for k in base if _floating(base[k])} for m in models]


def _trim(t: torch.Tensor, density: float) -> torch.Tensor:
    k = max(1, int(round(density * t.numel())))
    if k >= t.numel():
        return t
    thr = t.abs().flatten().kthvalue(t.numel() - k + 1).values
    return t * (t.abs() >= thr)


def ties(base: SD, models: Sequence[SD], density: float = 0.5, lam: float = 1.0, weights: Optional[Sequence[float]] = None) -> SD:
    tvs = task_vectors(base, models)
    w = weights or [1.0] * len(models)
    out = {k: v.clone() for k, v in base.items()}
    for k in tvs[0]:
        T = torch.stack([_trim(tv[k], density) * wi for tv, wi in zip(tvs, w)])
        sign = torch.sign(T.sum(0))
        agree = (torch.sign(T) == sign) & (T != 0)
        merged = (T * agree).sum(0) / agree.sum(0).clamp_min(1)
        out[k] = base[k] + lam * merged
    return out


def dare(base: SD, models: Sequence[SD], drop: float = 0.5, lam: float = 1.0, seed: int = 0, ties_sign: bool = False,
         weights: Optional[Sequence[float]] = None) -> SD:
    g = torch.Generator().manual_seed(seed)
    tvs = task_vectors(base, models)
    w = weights or [1.0 / len(models)] * len(models)
    out = {k: v.clone() for k, v in base.items()}
    for k in tvs[0]:
        parts = []
        for tv, wi in zip(tvs, w):
            keep = (torch.rand(tv[k].shape, generator=g) >= drop).to(tv[k].dtype)
            parts.append(tv[k] * keep / (1 - drop) * wi)
        T = torch.stack(parts)
        if ties_sign:
            sign = torch.sign(T.sum(0))
            T = T * ((torch.sign(T) == sign) & (T != 0))
        out[k] = base[k] + lam * T.sum(0)
    return out


def task_arithmetic(base: SD, models: Sequence[SD], lam: float = 1.0) -> SD:
    tvs = task_vectors(base, models)
    return {**{k: v.clone() for k, v in base.items()}, **{k: base[k] + lam * sum(tv[k] for tv in tvs) for k in tvs[0]}}
