"""Trainable scope for the learning control: restrict training to the top transformer layers.

full: nothing changes. top1: only the last layer. top2: the last two layers. Final norm, lm_head and every mechanism parameter stay
trainable; the embedding and the lower layers become frozen. The forward arithmetic is unchanged, so a frozen prefix can be cached exactly
when its input (the tokens) does not change."""
from __future__ import annotations

from typing import Dict

import torch.nn as nn

from .mechanisms import trainable_report

SCOPES = ("full", "top1", "top2")


def apply_scope(model: nn.Module, scope: str) -> Dict[str, int]:
    if scope not in SCOPES:
        raise ValueError(f"unknown scope {scope}")
    if scope == "full":
        return trainable_report(model)
    base = model.base if hasattr(model, "base") else model
    keep = {"top1": 1, "top2": 2}[scope]
    n = len(base.layers)
    for p in base.parameters():
        p.requires_grad_(False)
    for layer in base.layers[n - keep:]:
        for p in layer.parameters():
            p.requires_grad_(True)
    for p in list(base.final_norm.parameters()) + list(base.lm_head.parameters()):
        p.requires_grad_(True)
    return trainable_report(model)
