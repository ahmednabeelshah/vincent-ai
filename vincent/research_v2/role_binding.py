"""Relative-position planner with matched independent/competitive role binding.

Only the token type mask is handcrafted. Learned lexical operation meanings are
shared at both operation slots to preserve compositionality.
"""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F
from experiments.factorized_program_planner import D, LENGTH, NUM, PAD, VOCAB
from experiments.neural_program_planner import OPS

MODES = ("relative_independent", "relative_competitive")


class RelativeSelfAttention(nn.Module):
    def __init__(self, d=D, heads=4, radius=12):
        super().__init__()
        if d % heads or radius < 1:
            raise ValueError("attention dimensions")
        self.heads, self.radius = heads, radius
        self.qkv = nn.Linear(d, d * 3, bias=False)
        self.proj = nn.Linear(d, d)
        self.bias = nn.Embedding(2 * radius + 1, heads)
        self.norm = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))

    def forward(self, x, mask):
        b, n, d = x.shape
        q, k, v = (z.reshape(b, n, self.heads, d // self.heads).transpose(1, 2)
                   for z in self.qkv(self.norm(x)).chunk(3, -1))
        pos = torch.arange(n, device=x.device)
        dist = (pos[:, None] - pos[None, :]).clamp(-self.radius, self.radius) + self.radius
        logits = (q @ k.transpose(-1, -2)) / math.sqrt(d // self.heads)
        logits = logits + self.bias(dist).permute(2, 0, 1).unsqueeze(0)
        logits = logits.masked_fill(~mask[:, None, None, :], -1e9)
        h = x + self.proj((logits.softmax(-1) @ v).transpose(1, 2).reshape(b, n, d))
        return (h + self.ff(h)) * mask.unsqueeze(-1)


class RelationalSlotPlanner(nn.Module):
    """Same nominal parameters in both modes; only slot competition differs."""
    def __init__(self, seed: int, mode="relative_competitive"):
        super().__init__()
        if mode not in MODES:
            raise ValueError("mode")
        self.mode = mode
        torch.manual_seed(seed)
        s = 32
        self.word = nn.Embedding(len(VOCAB) + 3, D, padding_idx=PAD)
        self.encoder = RelativeSelfAttention()
        self.slots = nn.Parameter(torch.randn(1, 5, s) / math.sqrt(s))
        self.q = nn.Sequential(nn.LayerNorm(s), nn.Linear(s, s, bias=False))
        self.k = nn.Linear(D, s, bias=False)
        self.v = nn.Linear(D, s, bias=False)
        self.update = nn.GRUCell(s, s)
        self.refine = nn.Sequential(nn.LayerNorm(s), nn.Linear(s, s), nn.SiLU(), nn.Linear(s, s))
        self.lexical = nn.Sequential(nn.Linear(D, D), nn.SiLU(), nn.Linear(D, len(OPS)))

    def forward(self, x):
        if x.ndim != 2 or x.shape[1] > LENGTH:
            raise ValueError("planner input shape")
        mask = x.ne(PAD)
        word = self.word(x)
        h = self.encoder(word, mask)
        k, v = self.k(h), self.v(h)
        slots = self.slots.expand(x.shape[0], -1, -1)
        for _ in range(2):
            logits = self.q(slots) @ k.transpose(1, 2) / math.sqrt(k.shape[-1])
            logits = logits.masked_fill(~mask[:, None, :], -1e9)
            if self.mode == "relative_competitive":
                weights = logits.softmax(1) * mask[:, None, :]
                weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-8)
            else:
                weights = logits.softmax(-1)
            u = weights @ v
            slots = self.update(u.flatten(0, 1), slots.reshape(-1, slots.shape[-1])).reshape_as(slots)
            slots = slots + self.refine(slots)
        role = self.q(slots) @ k.transpose(1, 2) / math.sqrt(k.shape[-1])
        ptr = role[:, :3].masked_fill(x[:, None, :].ne(NUM), -1e9)
        loc = role[:, 3:].masked_fill((x.eq(NUM) | x.eq(PAD))[:, None, :], -1e9)
        lexical = self.lexical(word)
        op = torch.logsumexp(F.log_softmax(loc, -1).unsqueeze(-1) +
                             F.log_softmax(lexical, -1).unsqueeze(1), dim=2)
        return op, ptr, loc, lexical
