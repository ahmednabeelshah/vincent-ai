"""Shared building blocks for the miniature architecture prototypes (Qwen3-style components).

All mixers take ``(x [B,T,D], pos [B,T] long)`` and return ``[B,T,D]``; every one of them is *causal*: output at t
depends only on inputs at positions <= t, which is what lets the models plug into the repo's autoregressive
``generate`` (recompute, no KV cache) and ``sft_loss``.

Math
----
RMSNorm      y = g * x / sqrt(mean(x^2) + eps)                                   (Zhang & Sennrich 2019)
RoPE         (x_{2i}, x_{2i+1}) of head dim rotated by angle pos * base^{-2i/hd}; makes q.k depend only on the
             relative offset t-s (rotate-half layout as in HF Qwen/Llama).                         (Su et al. 2021)
GQA          H query heads share H_kv key/value heads (H % H_kv == 0): KV params and KV-cache shrink by H/H_kv.
QK-norm      RMSNorm over head dim of q and k before RoPE (Qwen3 / OLMo2): bounds attention logits.
SwiGLU       FFN(x) = W_d (silu(W_g x) * (W_u x))                                                   (Shazeer 2020)
SWA          sliding-window causal attention: s in (t-w, t]  -> O(T w) instead of O(T^2).          (Mistral, Gemma2)
GLA (scalar) gated linear attention with a data-dependent scalar decay per head and step
             S_t = a_t S_{t-1} + k_t^T v_t,   o_t = q_t S_t,   a_t = sigmoid(w_a . x_t + b_a)^(1/tau) in (0,1)
             Unrolled: o_t = sum_{s<=t} (prod_{r=s+1}^{t} a_r) (q_t . k_s) v_s, i.e. the parallel form
             O = ((Q K^T) * L) V with L_ts = exp(c_t - c_s) [s<=t], c = cumsum(log a).  This is the scalar-decay
             family shared by RetNet (fixed a), Mamba-2/SSD and GLA (data-dependent a); recurrent state is
             O(hd^2) per head independent of T -> constant-memory decoding.        (Yang et al. 2024; Dao & Gu 2024)
MoE          top-k softmax router; Switch/GShard balance loss  E * sum_e f_e P_e (=1 at uniform load) plus router
             z-loss mean(logsumexp(z)^2) (ST-MoE); optional always-on shared expert (DeepSeek-MoE / Qwen2-MoE).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from vincent.training.tinylm import ByteTok


@dataclass
class ArchConfig:
    """Hyper-parameters shared by every prototype (fields unused by a given model are ignored)."""
    vocab: int = ByteTok.vocab_size
    d: int = 96
    layers: int = 3
    heads: int = 4
    kv_heads: int = 2
    ff: int = 256                 # SwiGLU hidden width (dense FFN)
    max_len: int = 64
    rope_base: float = 10000.0
    qk_norm: bool = True
    tie: bool = True              # tie output head to the input embedding
    emb_dim: int = 0              # >0 and < d -> ALBERT factorized embedding  vocab -> emb_dim -> d
    # --- hybrid attention
    pattern: Tuple[str, ...] = ("attn",)  # cycled over layers: "attn" | "swa" | "gla"
    window: int = 4
    gla_tau: float = 4.0          # decay temperature: a = sigmoid(.)^(1/tau) keeps a near 1 at init (long memory)
    # --- MoE
    n_experts: int = 0
    top_k: int = 1
    expert_ff: int = 64
    shared_ff: int = 0
    balance_coef: float = 0.01
    zloss_coef: float = 1e-3
    # --- Mixture-of-Depths
    capacity: float = 0.5
    mod_every: int = 2            # route every `mod_every`-th block (block index % mod_every == mod_every-1)
    mod_bce_coef: float = 0.1     # aux BCE that teaches the router to predict top-k membership causally
    # --- recurrent depth / ACT
    max_loops: int = 4
    act_eps: float = 0.01
    ponder_coef: float = 0.01
    halt_bias: float = -1.0       # initial halting-unit bias (sigmoid(-1)=0.27 -> ~3-4 loops at init)
    # --- latent reasoning
    n_latent: int = 3
    latent_feedback: bool = True  # True: Coconut continuous thoughts; False: learned pause tokens
    think_after: str = "="
    # --- parameter sharing
    unique_blocks: int = 0        # >0 -> ALBERT cross-layer sharing: `layers` applications of `unique_blocks` blocks
    extra: dict = field(default_factory=dict)

    @property
    def hd(self) -> int:
        assert self.d % self.heads == 0 and self.heads % self.kv_heads == 0
        return self.d // self.heads


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.w, self.eps = nn.Parameter(torch.ones(d)), eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


def rope(x: torch.Tensor, pos: torch.Tensor, base: float) -> torch.Tensor:
    """Rotary embedding. x [B,H,T,hd], pos [B,T] (absolute positions, may be non-contiguous)."""
    hd = x.shape[-1]
    inv = base ** (-torch.arange(0, hd, 2, dtype=torch.float32, device=x.device) / hd)      # [hd/2]
    ang = pos.float()[:, None, :, None] * inv                                                  # [B,1,T,hd/2]
    cos, sin = torch.cat([ang.cos()] * 2, -1), torch.cat([ang.sin()] * 2, -1)
    x1, x2 = x[..., : hd // 2], x[..., hd // 2:]
    return x * cos + torch.cat([-x2, x1], -1) * sin


class Attention(nn.Module):
    """Causal GQA self-attention with QK-norm + RoPE. window>0 -> sliding window. ``key_mask`` [B,T] bool restricts
    which positions may be attended to (used by Mixture-of-Depths); a query always sees itself (avoids empty rows)."""

    def __init__(self, c: ArchConfig, window: int = 0):
        super().__init__()
        self.c, self.window, hd = c, window, c.hd
        self.q = nn.Linear(c.d, c.heads * hd, bias=False)
        self.k = nn.Linear(c.d, c.kv_heads * hd, bias=False)
        self.v = nn.Linear(c.d, c.kv_heads * hd, bias=False)
        self.o = nn.Linear(c.heads * hd, c.d, bias=False)
        self.qn, self.kn = (RMSNorm(hd), RMSNorm(hd)) if c.qk_norm else (nn.Identity(), nn.Identity())

    def forward(self, x: torch.Tensor, pos: torch.Tensor, key_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T, _ = x.shape
        c, hd = self.c, self.c.hd
        q = self.qn(self.q(x).view(B, T, c.heads, hd)).transpose(1, 2)
        k = self.kn(self.k(x).view(B, T, c.kv_heads, hd)).transpose(1, 2)
        v = self.v(x).view(B, T, c.kv_heads, hd).transpose(1, 2)
        q, k = rope(q, pos, c.rope_base), rope(k, pos, c.rope_base)
        rep = c.heads // c.kv_heads
        k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
        if self.window <= 0 and key_mask is None:
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            t = torch.arange(T, device=x.device)
            m = t[None, :] <= t[:, None]                                       # [T,T] causal (query row, key col)
            if self.window > 0:
                m = m & (t[None, :] > t[:, None] - self.window)
            m = m[None].expand(B, T, T)
            if key_mask is not None:
                m = (m & key_mask[:, None, :]) | torch.eye(T, dtype=torch.bool, device=x.device)[None]
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=m[:, None])
        return self.o(a.transpose(1, 2).reshape(B, T, c.heads * hd))


class GatedLinearAttention(nn.Module):
    """Scalar-decay gated linear attention (parallel form for training; ``recurrent`` gives the O(1)-state form)."""

    def __init__(self, c: ArchConfig):
        super().__init__()
        self.c, hd = c, c.hd
        self.q = nn.Linear(c.d, c.heads * hd, bias=False)
        self.k = nn.Linear(c.d, c.heads * hd, bias=False)
        self.v = nn.Linear(c.d, c.heads * hd, bias=False)
        self.g = nn.Linear(c.d, c.heads * hd, bias=False)          # output gate (GLA / Mamba-style)
        self.a = nn.Linear(c.d, c.heads, bias=True)                # decay logits
        nn.init.constant_(self.a.bias, 2.0)
        self.on = RMSNorm(hd)
        self.o = nn.Linear(c.heads * hd, c.d, bias=False)

    def _proj(self, x: torch.Tensor):
        B, T, _ = x.shape
        c, hd = self.c, self.c.hd
        sp = lambda t: t.view(B, T, c.heads, hd).transpose(1, 2)  # noqa: E731
        q, k, v = sp(self.q(x)), sp(self.k(x)) / math.sqrt(hd), sp(self.v(x))
        loga = F.logsigmoid(self.a(x)).transpose(1, 2) / c.gla_tau                    # [B,H,T], log a_t < 0
        return q, k, v, loga

    def _out(self, o: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        o = self.on(o).transpose(1, 2).reshape(B, T, -1) * F.silu(self.g(x))
        return self.o(o)

    def forward(self, x: torch.Tensor, pos: Optional[torch.Tensor] = None, key_mask=None) -> torch.Tensor:
        q, k, v, loga = self._proj(x)
        T = x.shape[1]
        cum = loga.cumsum(-1)                                                          # [B,H,T]
        diff = cum[..., :, None] - cum[..., None, :]                                   # c_t - c_s
        causal = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
        L = torch.exp(diff.masked_fill(~causal, float("-inf")))
        o = ((q @ k.transpose(-1, -2)) * L) @ v
        return self._out(o, x)

    @torch.no_grad()
    def recurrent(self, x: torch.Tensor) -> torch.Tensor:
        """Step-by-step recurrence S_t = a_t S_{t-1} + k_t^T v_t, o_t = q_t S_t (reference for tests / decoding)."""
        q, k, v, loga = self._proj(x)
        B, H, T, hd = q.shape
        S = torch.zeros(B, H, hd, hd)
        outs = []
        for t in range(T):
            S = loga[..., t, None, None].exp() * S + k[..., t, :, None] * v[..., t, None, :]
            outs.append((q[..., t, None, :] @ S).squeeze(-2))
        return self._out(torch.stack(outs, 2), x)


class SwiGLU(nn.Module):
    def __init__(self, d: int, ff: int):
        super().__init__()
        self.gate, self.up, self.down = nn.Linear(d, ff, bias=False), nn.Linear(d, ff, bias=False), nn.Linear(ff, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class MoEFFN(nn.Module):
    """Top-k routed SwiGLU experts + optional shared expert. Sets ``self.aux`` (already coefficient-weighted) and
    ``self.load`` (fraction of top-1 assignments per expert) on every forward."""

    def __init__(self, c: ArchConfig):
        super().__init__()
        self.c = c
        self.router = nn.Linear(c.d, c.n_experts, bias=False)
        self.experts = nn.ModuleList(SwiGLU(c.d, c.expert_ff) for _ in range(c.n_experts))
        self.shared = SwiGLU(c.d, c.shared_ff) if c.shared_ff else None
        self.aux = torch.zeros(())
        self.load = torch.zeros(c.n_experts)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        c = self.c
        h = x.reshape(-1, D)
        z = self.router(h)
        probs = F.softmax(z, -1)
        topv, topi = probs.topk(c.top_k, -1)
        topv = topv / topv.sum(-1, keepdim=True)
        out = torch.zeros_like(h)
        for e, ex in enumerate(self.experts):
            sel = topi == e                                   # [N,k]
            tok = sel.any(-1).nonzero(as_tuple=True)[0]
            if tok.numel():
                w = (topv * sel)[tok].sum(-1, keepdim=True)
                out = out.index_add(0, tok, w * ex(h[tok]))
        if self.shared is not None:
            out = out + self.shared(h)
        f = F.one_hot(topi[:, 0], c.n_experts).float().mean(0)
        balance = c.n_experts * (f * probs.mean(0)).sum()
        zloss = torch.logsumexp(z, -1).pow(2).mean()
        self.aux = c.balance_coef * balance + c.zloss_coef * zloss
        self.load = f.detach()
        return out.view(B, T, D)


class Block(nn.Module):
    """Pre-norm residual block: x + mixer(norm(x)); x + ffn(norm(x)). mixer in {attn, swa, gla}; ffn dense or MoE."""

    def __init__(self, c: ArchConfig, mixer: str = "attn", moe: bool = False):
        super().__init__()
        self.kind = mixer
        self.n1, self.n2 = RMSNorm(c.d), RMSNorm(c.d)
        if mixer == "attn":
            self.mix: nn.Module = Attention(c)
        elif mixer == "swa":
            self.mix = Attention(c, window=c.window)
        elif mixer == "gla":
            self.mix = GatedLinearAttention(c)
        else:
            raise ValueError(f"unknown mixer {mixer!r}")
        self.ffn: nn.Module = MoEFFN(c) if moe else SwiGLU(c.d, c.ff)

    def forward(self, x: torch.Tensor, pos: torch.Tensor, key_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = x + self.mix(self.n1(x), pos, key_mask)
        return x + self.ffn(self.n2(x))
