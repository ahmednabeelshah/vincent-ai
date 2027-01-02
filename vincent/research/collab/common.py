"""Shared plumbing for collaborative-learning experiments: data regimes, a lean multi-model training loop, ensembles
and per-item evaluation.

Data: arithmetic `a<op>b=` with operands in [0, hi] (format and checker from `vincent.training.tasks`). The test set is
a FIXED set of operand pairs that is disjoint from every training pool, so accuracy measures generalisation rather than
memorisation (with hi=40 there are only 1681 distinct problems per op, so random sampling would leak test items).
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from vincent.training import tasks
from vincent.training.tinylm import TinyLM, collate, generate
from vincent.training.trainer import TrainerConfig, lr_at

Pair = Tuple[str, str]

SMALL = dict(d=64, layers=2, heads=4, ff=128, max_len=16)   # ~81k params: the standard peer
LARGE = dict(d=96, layers=3, heads=4, ff=256, max_len=16)   # ~0.29M params: the "large" model of bidirectional KD


def fmt(op: str, a: int, b: int) -> Pair:
    return f"{a}{op}{b}=", str(tasks.OPS[op](a, b))


def split(op: str, hi: int, n_train: Optional[int], seed: int, n_test: int = 200) -> Tuple[List[Pair], List[Pair]]:
    """(train, test). Test = first n_test of a seed-independent shuffle of all pairs; train = n_train drawn (seeded)
    from the remaining pool (None = whole pool)."""
    pairs = [(a, b) for a in range(hi + 1) for b in range(hi + 1)]
    random.Random(f"collab-split-{op}-{hi}").shuffle(pairs)
    test, pool = pairs[:n_test], pairs[n_test:]
    tr = pool if n_train is None or n_train >= len(pool) else random.Random(f"{op}-{seed}").sample(pool, n_train)
    return [fmt(op, *x) for x in tr], [fmt(op, *x) for x in test]


@dataclass(frozen=True)
class Regime:
    name: str
    hi: int
    n_train: Optional[int]      # per op


SCARCE = Regime("scarce", 40, 250)
RICH = Regime("rich", 40, None)     # all 1481 non-test pairs per op


def sampler(data: Sequence[Pair], bs: int, seed: int) -> Callable[[int], Tuple[torch.Tensor, torch.Tensor]]:
    """Deterministic step -> batch (same contract as recipes.batch_from but with a private RNG per step)."""
    data = list(data)

    def f(step: int):
        return collate(random.Random(seed * 1_000_003 + step).sample(data, min(bs, len(data))))
    return f


def fit(params: Sequence[nn.Parameter], step_fn: Callable[[int], Optional[torch.Tensor]], steps: int, lr: float = 3e-3,
        warmup: int = 30, clip: float = 1.0, after_step: Optional[Callable[[int], None]] = None,
        manual_grads: bool = False) -> None:
    """AdamW + warmup/cosine (`trainer.lr_at`) + global-norm clipping over `params`.
    step_fn(step) returns a loss to backprop, or (manual_grads=True) fills `.grad` itself and returns None."""
    params = [p for p in params if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    cfg = TrainerConfig(steps=steps, lr=lr, warmup=min(warmup, max(1, steps // 5)))
    for s in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(s, cfg)
        opt.zero_grad(set_to_none=True)
        loss = step_fn(s)
        if not manual_grads:
            loss.backward()
        if clip:
            torch.nn.utils.clip_grad_norm_(params, clip)
        opt.step()
        if after_step:
            after_step(s)


def ce_tokens(logits: torch.Tensor, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Per-token CE [B, T-1] for next-token logits already shifted (logits = model(ids)[:, :-1])."""
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), ids[:, 1:].reshape(-1), reduction="none").view(ids.shape[0], -1) * mask[:, 1:]


def masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return (x * mask).sum() / mask.sum().clamp_min(1)


def kl_tokens(p_logits: torch.Tensor, q_logits: torch.Tensor, T: float = 1.0) -> torch.Tensor:
    """KL(softmax(p/T) || softmax(q/T)) per token [B, T]. p is the (detached) target, q the student."""
    lp, lq = F.log_softmax(p_logits / T, -1), F.log_softmax(q_logits / T, -1)
    return (lp.exp() * (lp - lq)).sum(-1)


class Ensemble(nn.Module):
    """Logit-space ensemble: forward returns log of the mean member probability (a valid logit vector), so greedy
    decoding via `tinylm.generate` decodes the probability-averaged ensemble."""

    def __init__(self, members: Sequence[nn.Module]):
        super().__init__()
        self.members = nn.ModuleList(members)

    def forward(self, ids):
        lp = torch.stack([F.log_softmax(m(ids), -1) for m in self.members])
        return torch.logsumexp(lp, 0) - torch.log(torch.tensor(float(len(self.members))))


def item_correct(model: nn.Module, data: Sequence[Pair], max_new: int = 6) -> List[int]:
    outs = generate(model, [p for p, _ in data], max_new, 0.0, 1)
    return [int(tasks.correct(p, o[0])) for (p, _), o in zip(data, outs)]


def group_items(models: Sequence[nn.Module], data: Sequence[Pair]) -> List[float]:
    """Per-item fraction of models correct (the paired unit for multi-peer arms)."""
    rows = [item_correct(m, data) for m in models]
    return [sum(c) / len(rows) for c in zip(*rows)]


def fresh(seed: int, **cfg) -> TinyLM:
    from vincent.training.recipes import fresh as _fresh
    return _fresh(seed, **{**SMALL, **cfg})


def sft_step(models: Sequence[nn.Module], batch_fns: Sequence[Callable]) -> Callable[[int], torch.Tensor]:
    """Independent CE training of several models in one optimiser (losses are separable, so this is exactly
    independent training; one optimiser is just bookkeeping)."""
    def f(s):
        tot = 0.0
        for m, bf in zip(models, batch_fns):
            ids, mask = bf(s)
            tot = tot + masked_mean(ce_tokens(m(ids)[:, :-1], ids, mask), mask[:, 1:])
        return tot
    return f


def all_params(models: Sequence[nn.Module]) -> List[nn.Parameter]:
    return [p for m in models for p in m.parameters()]


def accuracy_by_op(model: nn.Module, tests: Dict[str, Sequence[Pair]]) -> Dict[str, float]:
    return {op: sum(item_correct(model, t)) / len(t) for op, t in tests.items()}
