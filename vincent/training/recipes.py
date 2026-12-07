"""Reusable end-to-end recipes wiring Trainer + algos for the tiny verifiable tasks (CPU experiments & tests)."""
from __future__ import annotations

import random
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch

from . import algos, tasks
from .tinylm import TinyConfig, TinyLM, collate
from .trainer import Trainer, TrainerConfig


def batch_from(data: Sequence[Tuple[str, str]], bs: int, seed: int = 0) -> Callable[[int], Tuple[torch.Tensor, torch.Tensor]]:
    """Pure function of step -> deterministic batches (required for exact resume)."""
    def f(step: int):
        rng = random.Random(seed * 1_000_003 + step)
        return collate(rng.sample(list(data), min(bs, len(data))))
    return f


def sft(model, data, steps=600, lr=2e-3, bs=64, seed=0, ckpt_dir=None, eval_fn=None, weight_decay=0.0, **kw) -> Trainer:
    cfg = TrainerConfig(steps=steps, lr=lr, seed=seed, weight_decay=weight_decay, warmup=min(30, steps // 5 or 1), log_every=max(1, steps // 10), ckpt_every=kw.pop("ckpt_every", 200), **kw)
    tr = Trainer(model, lambda m, b: algos.sft_loss(m, *b), batch_from(data, bs, seed), cfg, ckpt_dir, eval_fn)
    tr.train()
    return tr


def fresh(seed=0, **kw) -> TinyLM:
    return TinyLM(TinyConfig(**kw), seed=seed)


def acc(model, op: str, n: int = 200, seed: int = 99) -> float:
    return algos.accuracy(model, tasks.make(op, n, seed), tasks.correct)
