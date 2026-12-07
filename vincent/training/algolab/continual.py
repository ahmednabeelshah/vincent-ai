"""Continual learning over a task sequence (default '+' -> '-' -> '*'): naive fine-tuning vs EWC vs experience replay.

Forgetting matrix  R[i][j] = accuracy on task j after training stage i (j > i: zero-shot transfer, reported anyway).
Backward transfer  BWT = 1/(T-1) sum_{j<T-1} (R[T-1][j] - R[j][j])     (negative = forgetting)   [Lopez-Paz & Ranzato 2017]
Average accuracy   ACC = 1/T sum_j R[T-1][j]
EWC: after stage k compute the diagonal empirical Fisher F_k = mean_n (d/dtheta log p(y_n|x_n))^2 on n task-k examples
(per-example gradients), accumulate F <- F + F_k, set the anchor theta* <- theta, and train later stages with
L_task + lambda/2 sum F (theta - theta*)^2 (`losses.ewc_penalty`; "online EWC" with gamma = 1, a single anchor).
Replay: a buffer of `buffer` examples per finished task; a fraction `replay_frac` of every batch is drawn from it
(batch size and step count unchanged => equal compute).
"""
from __future__ import annotations

import copy
import random
from typing import Dict, List, Sequence, Tuple

import torch

from .. import algos
from ..tinylm import collate
from . import losses as L
from .core import evaluate, train_loop

METHODS = ("naive", "ewc", "replay")


def diag_fisher(model, data: Sequence[Tuple[str, str]], n: int = 64) -> List[torch.Tensor]:
    """Diagonal empirical Fisher from per-example squared gradients of the token-averaged NLL of the gold answer."""
    ps = [p for p in model.parameters() if p.requires_grad]
    F_ = [torch.zeros_like(p) for p in ps]
    items = list(data)[:n]
    for ex in items:
        model.zero_grad(set_to_none=True)
        loss, _ = algos.sft_loss(model, *collate([ex]))
        loss.backward()
        for f, p in zip(F_, ps):
            if p.grad is not None:
                f += p.grad.detach() ** 2
    model.zero_grad(set_to_none=True)
    return [f / max(1, len(items)) for f in F_]


def forgetting_metrics(R: Sequence[Sequence[float]]) -> Dict[str, float]:
    T = len(R)
    bwt = sum(R[T - 1][j] - R[j][j] for j in range(T - 1)) / max(1, T - 1)
    return {"bwt": float(bwt), "avg_acc": float(sum(R[T - 1]) / T),
            "max_forgetting": float(max([R[j][j] - R[T - 1][j] for j in range(T - 1)] or [0.0]))}


def run_sequence(method: str, base, stages: Sequence[Sequence[Tuple[str, str]]], tests: Sequence[Sequence[Tuple[str, str]]],
                 steps: int, lr: float = 3e-3, bs: int = 64, seed: int = 0, ewc_lambda: float = 1000.0, buffer: int = 200,
                 replay_frac: float = 0.25, start_stage: int = 0, R_prefix=None) -> Dict[str, object]:
    """Train `base` (deep-copied) through stages[start_stage:]. If start_stage > 0, `base` is assumed already trained on
    stages[:start_stage] (shared across methods) and R_prefix holds the matching rows of R."""
    model = copy.deepcopy(base)
    R: List[List[float]] = [list(r) for r in (R_prefix or [])]
    ps = [p for p in model.parameters() if p.requires_grad]
    anchors, fisher = None, None
    buf: List[Tuple[str, str]] = []
    rng_b = random.Random(seed)
    for k in range(start_stage):              # rebuild method state for the stages the shared base already saw
        if method == "ewc":
            f = diag_fisher(model, stages[k])
            fisher = f if fisher is None else [a + b for a, b in zip(fisher, f)]
            anchors = [p.detach().clone() for p in ps]
        buf += rng_b.sample(list(stages[k]), min(buffer, len(stages[k])))
    for k in range(start_stage, len(stages)):
        data = list(stages[k])

        def fn(s, data=data, k=k):
            rng = random.Random(seed * 1_000_003 + 7 * k + s * 31)
            if method == "replay" and buf:
                nr = int(bs * replay_frac)
                batch = rng.sample(data, bs - nr) + rng.sample(buf, min(nr, len(buf)))
            else:
                batch = rng.sample(data, min(bs, len(data)))
            loss, m = algos.sft_loss(model, *collate(batch))
            if method == "ewc" and fisher is not None:
                pen = L.ewc_penalty(ps, anchors, fisher, ewc_lambda)
                loss = loss + pen
                m = {**m, "ewc": float(pen.detach())}
            return loss, m
        train_loop(model, fn, steps, lr)
        R.append([evaluate(model, t)["acc"] for t in tests])
        if method == "ewc":
            f = diag_fisher(model, data)
            fisher = f if fisher is None else [a + b for a, b in zip(fisher, f)]
            anchors = [p.detach().clone() for p in ps]
        buf += rng_b.sample(data, min(buffer, len(data)))
    return {"R": R, **forgetting_metrics(R), "model": model}
