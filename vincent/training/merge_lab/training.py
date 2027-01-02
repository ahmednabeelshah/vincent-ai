"""Lean, deterministic training helpers for merge experiments (full fine-tuning and LoRA specialists).

Uses the repo's `algos.sft_loss` objective (masked token CE on the completion) and AdamW with linear warm-up + cosine decay
(the same schedule as `trainer.lr_at`), without the checkpointing machinery, so a few thousand CPU steps stay cheap.
"""
from __future__ import annotations

import copy
import math
import random
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from .. import algos, lora
from ..tinylm import TinyConfig, TinyLM, collate
from .data import Pair

SD = Dict[str, torch.Tensor]


def state(model: nn.Module) -> SD:
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def model_from(sd: SD, cfg: TinyConfig) -> TinyLM:
    m = TinyLM(cfg)
    m.load_state_dict(sd)
    m.eval()
    return m


def train(model: nn.Module, data: Sequence[Pair], steps: int, lr: float, bs: int = 64, seed: int = 0,
          params: Optional[List[nn.Parameter]] = None, warmup_frac: float = 0.1, min_lr_frac: float = 0.1,
          extra_loss=None, weight_decay: float = 0.0) -> List[float]:
    """Minimise sft_loss (+ optional `extra_loss(model)`) for `steps` AdamW steps. Batches are a pure function of
    (seed, step). Returns the per-step loss history."""
    params = params if params is not None else [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=weight_decay)
    warm = max(1, int(warmup_frac * steps))
    data = list(data)
    hist: List[float] = []
    model.train()
    for s in range(steps):
        cur = lr * (s + 1) / warm if s < warm else lr * (min_lr_frac + (1 - min_lr_frac) * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
        for g in opt.param_groups:
            g["lr"] = cur
        rng = random.Random(seed * 1_000_003 + s)
        loss, _ = algos.sft_loss(model, *collate([data[rng.randrange(len(data))] for _ in range(bs)]))
        if extra_loss is not None:
            loss = loss + extra_loss(model)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        hist.append(float(loss.detach()))
    model.eval()
    return hist


def finetune(base: nn.Module, data: Sequence[Pair], steps: int, lr: float, seed: int = 0, bs: int = 64) -> nn.Module:
    """Full fine-tune of a deep copy of `base`."""
    m = copy.deepcopy(base)
    for p in m.parameters():
        p.requires_grad_(True)
    train(m, data, steps, lr, bs=bs, seed=seed)
    return m


def lora_finetune(base: nn.Module, data: Sequence[Pair], steps: int, lr: float, r: int = 4, alpha: float = 8.0,
                  seed: int = 0, bs: int = 64, targets: Sequence[str] = ("q", "k", "v", "o", "up", "down")) -> Tuple[nn.Module, SD]:
    """LoRA fine-tune of a deep copy of `base` (base weights frozen). Returns (lora model, adapter state {..A, ..B})."""
    m = copy.deepcopy(base)
    torch.manual_seed(seed)
    lora.apply_lora(m, targets=targets, r=r, alpha=alpha)
    train(m, data, steps, lr, bs=bs, seed=seed)
    return m, lora.lora_state(m)


def lora_scale(r: int, alpha: float) -> float:
    return alpha / r


def lora_deltas(adapter: SD, scale: float) -> SD:
    """Adapter state {'blocks.0.q.A', 'blocks.0.q.B', ...} -> dense deltas {'blocks.0.q.weight': scale * B @ A}."""
    out: SD = {}
    for k, A in adapter.items():
        if k.endswith(".A"):
            stem = k[:-2]
            out[stem + ".weight"] = scale * adapter[stem + ".B"] @ A
    return out


def apply_deltas(base: SD, deltas: SD, weight: float = 1.0) -> SD:
    """Full state dict base + weight * delta (keys of `deltas` must be keys of `base`)."""
    out = {k: v.clone() for k, v in base.items()}
    for k, d in deltas.items():
        out[k] = out[k] + weight * d
    return out
