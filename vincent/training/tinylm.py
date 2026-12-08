"""Tiny decoder-only LM (dense or Mixture-of-Experts) + byte-level tokenizer, for CPU validation of every
training algorithm on real weight updates. Architecturally the same family as Qwen3 (pre-norm, causal MHA, MLP/MoE
FFN) minus RoPE/GQA, so algorithm code is model-agnostic: it only needs `model(ids)->logits` (+ `model.aux_loss`)."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

PAD, BOS, EOS = 0, 1, 2
_CHARS = "\n" + "".join(chr(c) for c in range(32, 127))


class ByteTok:
    vocab_size = 3 + len(_CHARS)

    def encode(self, s: str) -> List[int]:
        return [3 + _CHARS.index(c) for c in s if c in _CHARS]

    def decode(self, ids: Sequence[int]) -> str:
        return "".join(_CHARS[i - 3] for i in ids if i >= 3)


@dataclass
class TinyConfig:
    vocab: int = ByteTok.vocab_size
    d: int = 96
    layers: int = 3
    heads: int = 4
    ff: int = 256
    max_len: int = 64
    n_experts: int = 0          # 0 = dense FFN
    top_k: int = 2
    aux_coef: float = 0.01
    grad_ckpt: bool = False


class MoEFFN(nn.Module):
    """Top-k routed experts. Aux loss (Switch/GShard): E * sum_e f_e * P_e, f_e = fraction of tokens whose top-1 is e,
    P_e = mean router prob of e; minimised (=1) when load is uniform."""

    def __init__(self, c: TinyConfig):
        super().__init__()
        self.c = c
        self.router = nn.Linear(c.d, c.n_experts, bias=False)
        self.up = nn.ModuleList(nn.Linear(c.d, c.ff) for _ in range(c.n_experts))
        self.down = nn.ModuleList(nn.Linear(c.ff, c.d) for _ in range(c.n_experts))
        self.last_load: Optional[torch.Tensor] = None
        self.aux = torch.zeros(())

    def forward(self, x, valid=None):
        B, T, D = x.shape
        h = x.reshape(-1, D)
        probs = F.softmax(self.router(h), -1)
        topv, topi = probs.topk(self.c.top_k, -1)
        topv = topv / topv.sum(-1, keepdim=True)
        out = torch.zeros_like(h)
        for e in range(self.c.n_experts):
            m = (topi == e)
            tok = m.any(-1).nonzero(as_tuple=True)[0]
            if tok.numel():
                w = (topv * m)[tok].sum(-1, keepdim=True)
                out[tok] += w * self.down[e](F.gelu(self.up[e](h[tok])))
        weights = torch.ones_like(probs[:, :1], dtype=torch.float32)
        if valid is not None:
            weights = valid.reshape(-1, 1).to(torch.float32)
        count = weights.sum().clamp_min(1)
        f = (F.one_hot(topi[:, 0], self.c.n_experts) * weights).sum(0) / count
        mean_probs = (probs * weights).sum(0) / count
        self.aux = self.c.n_experts * (f * mean_probs).sum()
        self.last_load = f.detach()
        return out.reshape(B, T, D)


class Block(nn.Module):
    def __init__(self, c: TinyConfig):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(c.d), nn.LayerNorm(c.d)
        self.q, self.k, self.v, self.o = (nn.Linear(c.d, c.d) for _ in range(4))
        self.h = c.heads
        if c.n_experts:
            self.moe = MoEFFN(c)
        else:
            self.up, self.down = nn.Linear(c.d, c.ff), nn.Linear(c.ff, c.d)

    def forward(self, x, valid=None):
        B, T, D = x.shape
        y = self.n1(x)
        sp = lambda t: t.view(B, T, self.h, D // self.h).transpose(1, 2)  # noqa: E731
        a = F.scaled_dot_product_attention(sp(self.q(y)), sp(self.k(y)), sp(self.v(y)), is_causal=True)
        x = x + self.o(a.transpose(1, 2).reshape(B, T, D))
        y = self.n2(x)
        return x + (self.moe(y, valid) if hasattr(self, "moe") else self.down(F.gelu(self.up(y))))


class TinyLM(nn.Module):
    def __init__(self, c: TinyConfig = TinyConfig(), seed: Optional[int] = None):
        super().__init__()
        if seed is not None:
            torch.manual_seed(seed)
        self.c = c
        self.emb, self.pos = nn.Embedding(c.vocab, c.d), nn.Embedding(c.max_len, c.d)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.layers))
        self.nf, self.head = nn.LayerNorm(c.d), nn.Linear(c.d, c.vocab, bias=False)
        self.aux_loss = torch.zeros(())

    def forward(self, ids):
        T = ids.shape[1]
        x = self.emb(ids) + self.pos(torch.arange(T, device=ids.device))
        valid = ids.ne(PAD) if self.c.n_experts else None
        for b in self.blocks:
            x = checkpoint(b, x, valid, use_reentrant=False) if (self.c.grad_ckpt and self.training) else b(x, valid)
        if self.c.n_experts:
            self.aux_loss = sum(b.moe.aux for b in self.blocks) / len(self.blocks)
        return self.head(self.nf(x))

    def expert_load(self) -> Optional[torch.Tensor]:
        return torch.stack([b.moe.last_load for b in self.blocks]) if self.c.n_experts else None

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ------------------------------------------------------------------ data helpers
TOK = ByteTok()


def encode_pair(prompt: str, completion: str, max_len: int = 64) -> Tuple[List[int], int]:
    p = [BOS] + TOK.encode(prompt)
    ids = (p + TOK.encode(completion) + [EOS])[:max_len]
    return ids, len(p)


def collate(pairs: Sequence[Tuple[str, str]], max_len: int = 64):
    enc = [encode_pair(p, c, max_len) for p, c in pairs]
    L = max(len(i) for i, _ in enc)
    ids = torch.zeros(len(enc), L, dtype=torch.long)
    mask = torch.zeros(len(enc), L)             # 1 where the token is a completion token (loss target)
    for r, (i, pl) in enumerate(enc):
        ids[r, :len(i)] = torch.tensor(i)
        mask[r, pl:len(i)] = 1
    return ids, mask


def upcast(x: torch.Tensor) -> torch.Tensor:
    """Promote half/bf16 logits to fp32 for log-softmax; never DOWN-cast fp64 (keeps float64 gradchecks exact)."""
    return x if x.dtype == torch.float64 else x.float()


def seq_logprob(model, ids, mask) -> torch.Tensor:
    """Sum of log p(token_t | <t) over completion tokens -> shape [B]. mask[:,1:] aligns with targets ids[:,1:]."""
    logits = model(ids)[:, :-1]
    lp = torch.log_softmax(upcast(logits), -1).gather(-1, ids[:, 1:, None]).squeeze(-1)
    return (lp * mask[:, 1:]).sum(-1)


def token_logprobs(model, ids, temperature: float = 1.0) -> torch.Tensor:
    logits = upcast(model(ids)[:, :-1])
    if temperature != 1.0:
        if temperature <= 0:
            raise ValueError("temperature must be > 0 for log-probs")
        logits = logits / temperature
    return torch.log_softmax(logits, -1).gather(-1, ids[:, 1:, None]).squeeze(-1)


@torch.no_grad()
def generate(model, prompts: Sequence[str], max_new: int = 8, temperature: float = 0.0, n: int = 1,
             gen: Optional[torch.Generator] = None) -> List[List[str]]:
    """Batched sampling (recompute, no KV cache: models are tiny). Returns n completions per prompt."""
    was = model.training
    model.eval()
    rows = [[BOS] + TOK.encode(p) for p in prompts for _ in range(n)]
    out = [[] for _ in rows]
    done = [False] * len(rows)
    max_len = getattr(getattr(model, "c", None), "max_len", None)
    for _ in range(max_new):
        L = max(len(r) for r in rows)
        if max_len and L > max_len:                       # positional table exhausted: stop instead of IndexError
            break
        ids = torch.zeros(len(rows), L, dtype=torch.long)
        for i, r in enumerate(rows):                      # left-align; read logits at each row's last real position
            ids[i, :len(r)] = torch.tensor(r)
        logits = model(ids)[torch.arange(len(rows)), torch.tensor([len(r) - 1 for r in rows])]
        if temperature <= 0:
            nxt = logits.argmax(-1)
        else:
            nxt = torch.multinomial(torch.softmax(logits / temperature, -1), 1, generator=gen).squeeze(-1)
        for i, t in enumerate(nxt.tolist()):
            if done[i]:
                continue
            if t == EOS or t == PAD:
                done[i] = True
            else:
                rows[i].append(t)
                out[i].append(t)
        if all(done):
            break
    model.train(was)
    texts = [TOK.decode(o) for o in out]
    return [texts[i * n:(i + 1) * n] for i in range(len(prompts))]


class TinyCodec:
    """Codec = how text <-> tensors for a model family. algos take a codec so the same objectives run on TinyLM or HF models."""
    collate = staticmethod(collate)
    generate = staticmethod(generate)
    n_tokens = staticmethod(lambda s: len(TOK.encode(s)))


DEFAULT_CODEC = TinyCodec()
