"""Collaborative gradient combination for one shared model trained on several gradient sources (tasks or peers).

Given source gradients g_1..g_n (flattened over all parameters):
  mean      g = (1/n) sum_i g_i                       (= mixed-batch training / synchronous data parallel)
  PCGrad    (Yu et al. 2020) for each i, for j in random order (j != i):
              if <g_i', g_j> < 0:  g_i' <- g_i' - <g_i', g_j> / ||g_j||^2 * g_j
            g = (1/n) sum_i g_i'      (we average rather than sum so the scale matches `mean` under Adam+clipping)
  AND-mask  (Parascandolo et al. 2021) consensus: m_d = 1[ |(1/n) sum_i sign(g_i,d)| >= tau ],  g = m * mean_i g_i
            Only coordinates on which the sources agree in sign are updated ("learn what is invariant").
Sources: per-op losses (task-level surgery) or K random shards of the batch held by K data-parallel peers (peer-level
consensus; with `mean` that is ordinary data parallelism).
"""
from __future__ import annotations

import random
from typing import Callable, List, Sequence

import torch
import torch.nn as nn


def flat_grad(loss: torch.Tensor, params: Sequence[nn.Parameter]) -> torch.Tensor:
    gs = torch.autograd.grad(loss, params, allow_unused=True)
    return torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1) for g, p in zip(gs, params)])


def combine_mean(grads: Sequence[torch.Tensor]) -> torch.Tensor:
    return torch.stack(list(grads)).mean(0)


def pcgrad(grads: Sequence[torch.Tensor], rng: random.Random) -> torch.Tensor:
    out = []
    for i, gi in enumerate(grads):
        g = gi.clone()
        order = [j for j in range(len(grads)) if j != i]
        rng.shuffle(order)
        for j in order:
            dot = torch.dot(g, grads[j])
            if dot < 0:
                g = g - dot / grads[j].pow(2).sum().clamp_min(1e-12) * grads[j]
        out.append(g)
    return torch.stack(out).mean(0)


def and_mask(grads: Sequence[torch.Tensor], tau: float = 1.0) -> torch.Tensor:
    G = torch.stack(list(grads))
    agree = G.sign().mean(0).abs() >= tau - 1e-6
    return G.mean(0) * agree


def conflict_rate(grads: Sequence[torch.Tensor]) -> float:
    """Fraction of source pairs with negative cosine (diagnostic)."""
    n, neg, tot = len(grads), 0, 0
    for i in range(n):
        for j in range(i + 1, n):
            tot += 1
            neg += int(torch.dot(grads[i], grads[j]) < 0)
    return neg / max(1, tot)


def assign(params: Sequence[nn.Parameter], g: torch.Tensor) -> None:
    off = 0
    for p in params:
        k = p.numel()
        p.grad = g[off:off + k].view_as(p).clone()
        off += k


def combined_step(params: Sequence[nn.Parameter], losses_fn: Callable[[int], List[torch.Tensor]], method: str,
                  seed: int = 0, tau: float = 1.0, log: list = None) -> Callable[[int], None]:
    """step_fn for `common.fit(..., manual_grads=True)`: computes per-source grads, combines them, writes `.grad`."""
    rng = random.Random(seed)

    def f(step):
        losses = losses_fn(step)
        grads = [flat_grad(l, params) for l in losses]
        if log is not None and step % 25 == 0:
            log.append(conflict_rate(grads))
        g = {"mean": lambda: combine_mean(grads), "pcgrad": lambda: pcgrad(grads, rng),
             "and_mask": lambda: and_mask(grads, tau)}[method]()
        assign(params, g)
        return None
    return f
