"""Miniature trainable architecture prototypes sharing one interface: ``model(ids [B,T]) -> logits [B,T,V]`` plus
``model.aux_loss`` (already coefficient-weighted) and the ``model.c`` shim read by
``vincent.training.algos.sft_loss`` (it adds ``c.aux_coef * aux_loss`` iff ``c.n_experts`` is truthy).  Hence every
model trains with the repo's ``recipes.sft`` / ``Trainer`` and decodes with ``tinylm.generate`` unchanged.

Families
--------
DecoderLM     Qwen3-like dense decoder (RoPE, RMSNorm, SwiGLU, GQA, QK-norm, tied embeddings). With config switches it
              is also: sparse MoE (``n_experts``), hybrid attention (``pattern`` cycling attn / swa / gla) and the
              parameter-efficient ALBERT variant (``emb_dim`` factorized embedding + ``unique_blocks`` sharing).
MoDLM         Mixture-of-Depths (Raposo et al. 2024): every ``mod_every``-th block processes only a ``capacity``
              fraction of tokens; the rest ride the residual stream.  Train: expert-choice top-k per sequence,
              x <- x + sigmoid(r_t) * (f(x)_t - x_t) on selected t (router gets gradient through sigmoid(r)).
              Top-k over a sequence is non-causal, so an auxiliary BCE teaches r_t > 0  <=>  t in top-k, and at eval
              the *causal* rule r_t > 0 is used (the paper's "auxiliary loss" sampling method).
LoopedACTLM   Recurrent depth (prelude -> weight-shared core looped <= K times -> coda; cf. Universal Transformer,
              Geiping et al. 2025) with per-token Adaptive Computation Time (Graves 2016): halting probs p_t^n, stop
              at N_t = min{n : sum_{m<=n} p^m >= 1-eps} (or K), output sum_{n<N} p^n h^n + R_t h^N with remainder
              R_t = 1 - sum_{n<N} p^n, ponder cost rho = mean_t (N_t + R_t) added with weight ``ponder_coef``.
              Halted tokens keep their state (still visible as keys); the loop exits when all tokens halted.
LatentLM      Latent-space reasoning: N latent positions are inserted right after the first ``think_after`` token.
              feedback=True (Coconut, Hao et al. 2024, simplified, no CoT curriculum): latent k's input embedding is
              the final (normed) hidden state of the previous position -> N+1 sequential passes (causality makes
              each pass exact).  feedback=False: learned "pause" embeddings (Goyal et al. 2024), one pass.  The
              logits at the ``=`` position are read from the last latent slot, so the returned logits stay aligned
              with ``ids`` and the model is a drop-in for sft_loss / generate.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Callable, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from vincent.training.tinylm import PAD, TOK, TinyConfig, TinyLM

from .layers import ArchConfig, Block, MoEFFN, RMSNorm


@dataclass
class LossShim:
    """What ``algos.sft_loss`` reads from ``model.c``: add ``aux_coef * model.aux_loss`` iff ``n_experts`` truthy."""
    n_experts: int
    aux_coef: float = 1.0


class DecoderLM(nn.Module):
    """Dense / MoE / hybrid / ALBERT decoder (see module doc)."""

    def __init__(self, cfg: ArchConfig, seed: Optional[int] = None):
        super().__init__()
        if seed is not None:
            torch.manual_seed(seed)
        self.cfg = cfg
        e = cfg.emb_dim if 0 < cfg.emb_dim < cfg.d else cfg.d
        self.emb = nn.Embedding(cfg.vocab, e)
        self.emb_proj = nn.Linear(e, cfg.d, bias=False) if e != cfg.d else None
        self.nf = RMSNorm(cfg.d)
        self.head = None if cfg.tie else nn.Linear(cfg.d, cfg.vocab, bias=False)
        nn.init.normal_(self.emb.weight, std=0.02 if cfg.tie else 1.0)
        self._build_blocks()
        self.aux_loss = torch.zeros(())
        self._valid: Optional[torch.Tensor] = None
        self._stats: Dict[str, float] = {}
        self.c = LossShim(n_experts=self._aux_flag())

    # ------------------------------------------------------------------ construction hooks
    def _build_blocks(self) -> None:
        c = self.cfg
        n = c.unique_blocks if c.unique_blocks > 0 else c.layers
        self.blocks = nn.ModuleList(Block(c, c.pattern[i % len(c.pattern)], moe=c.n_experts > 0) for i in range(n))

    def _aux_flag(self) -> int:
        return self.cfg.n_experts

    # ------------------------------------------------------------------ shared pieces
    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.emb(ids)
        return self.emb_proj(x) if self.emb_proj is not None else x

    def logits(self, h: torch.Tensor) -> torch.Tensor:
        if self.head is not None:
            return self.head(h)
        if self.emb_proj is not None:                      # tied factorized head: d -> e -> vocab
            h = h @ self.emb_proj.weight
        return h @ self.emb.weight.t()

    def trunk(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        """Residual stack + final norm -> normed hidden states [B,T,D]."""
        nb = len(self.blocks)
        for i in range(self.cfg.layers):
            x = self.blocks[i % nb](x, pos)
        if self.cfg.n_experts:
            moes = [b.ffn for b in self.blocks if isinstance(b.ffn, MoEFFN)]
            self.aux_loss = sum(m.aux for m in moes) / len(moes)
            self._stats["expert_load_max"] = float(torch.stack([m.load for m in moes]).max())
        return self.nf(x)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        B, T = ids.shape
        self._valid = ids != PAD
        pos = torch.arange(T, device=ids.device)[None].expand(B, T)
        return self.logits(self.trunk(self.embed(ids), pos))

    # ------------------------------------------------------------------ introspection
    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def stats(self) -> Dict[str, float]:
        """Per-forward statistics (compute used by adaptive models, expert load, ...)."""
        return dict(self._stats)

    def compute_scale(self) -> Dict[str, float]:
        """Map module-path -> fraction of its *executed* FLOPs that a sparse/KV-cached implementation would need.
        Key "" scales the whole model. Used by bench.effective_flops (dense models: no correction)."""
        return {}


class MoDLM(DecoderLM):
    """Mixture-of-Depths: routed blocks process only ~capacity of the tokens (see module doc)."""

    def _build_blocks(self) -> None:
        super()._build_blocks()
        c = self.cfg
        self.routed = [i for i in range(len(self.blocks)) if i % c.mod_every == c.mod_every - 1]
        self.routers = nn.ModuleDict({str(i): nn.Linear(c.d, 1) for i in self.routed})

    def _aux_flag(self) -> int:
        return 1

    def trunk(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        c = self.cfg
        B, T, _ = x.shape
        valid = self._valid if self._valid is not None else torch.ones(B, T, dtype=torch.bool, device=x.device)
        aux, fracs, agree = x.new_zeros(()), [], []
        for i, blk in enumerate(self.blocks):
            if i not in self.routed:
                x = blk(x, pos)
                continue
            r = self.routers[str(i)](x).squeeze(-1)                                  # [B,T]
            if self.training:
                k = max(1, math.ceil(c.capacity * T))
                top = r.masked_fill(~valid, float("-inf")).topk(k, -1).indices
                sel = torch.zeros(B, T, dtype=torch.bool, device=x.device).scatter(1, top, True) & valid
                aux = aux + F.binary_cross_entropy_with_logits(r[valid], sel[valid].float())
                agree.append(float(((r[valid] > 0) == sel[valid]).float().mean()))
            else:
                sel = (r > 0) & valid
            y = blk(x, pos, key_mask=sel)
            x = x + (sel.float() * torch.sigmoid(r))[..., None] * (y - x)
            fracs.append(float(sel[valid].float().mean()))
        self.aux_loss = c.mod_bce_coef * aux / max(1, len(self.routed))
        self._stats = {"routed_frac": sum(fracs) / max(1, len(fracs))}
        if agree:
            self._stats["router_causal_agreement"] = sum(agree) / len(agree)
        return self.nf(x)

    def compute_scale(self) -> Dict[str, float]:
        f = self._stats.get("routed_frac", 1.0)
        return {f"blocks.{i}": f for i in self.routed}


class LoopedACTLM(DecoderLM):
    """Prelude -> core block looped <= max_loops times with per-token ACT halting -> coda (see module doc)."""

    def _build_blocks(self) -> None:
        c = self.cfg
        self.prelude, self.core, self.coda = Block(c), Block(c), Block(c)
        self.halt = nn.Linear(c.d, 1)
        nn.init.zeros_(self.halt.weight)
        nn.init.constant_(self.halt.bias, c.halt_bias)
        self.blocks = nn.ModuleList()

    def _aux_flag(self) -> int:
        return 1

    def trunk(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        c = self.cfg
        B, T, _ = x.shape
        valid = self._valid if self._valid is not None else torch.ones(B, T, dtype=torch.bool, device=x.device)
        h = self.prelude(x, pos)
        cum = h.new_zeros(B, T)
        rem = h.new_zeros(B, T)
        n_steps = h.new_zeros(B, T)
        out = torch.zeros_like(h)
        running = torch.ones(B, T, dtype=torch.bool, device=h.device)
        executed = 0
        for n in range(c.max_loops):
            h = torch.where(running[..., None], self.core(h, pos), h)
            executed += 1
            p = torch.sigmoid(self.halt(h)).squeeze(-1)
            halt_now = running & ((cum + p > 1 - c.act_eps) | torch.full_like(running, n == c.max_loops - 1))
            still = running & ~halt_now
            w = torch.where(halt_now, 1 - cum, torch.where(still, p, torch.zeros_like(p)))
            out = out + w[..., None] * h
            rem = torch.where(halt_now, 1 - cum, rem)
            cum = cum + torch.where(still, p, torch.zeros_like(p))
            n_steps = n_steps + running.float()
            running = still
            if not bool((running & valid).any()):
                break
        ponder = (n_steps + rem)[valid].mean()
        self.aux_loss = c.ponder_coef * ponder
        self._stats = {"avg_loops": float(n_steps[valid].mean()), "executed_loops": float(executed),
                       "max_loops": float(c.max_loops)}
        return self.nf(self.coda(out, pos))

    def compute_scale(self) -> Dict[str, float]:
        s = self._stats
        return {"core": s["avg_loops"] / s["executed_loops"]} if s else {}


class LatentLM(DecoderLM):
    """Inserts ``n_latent`` latent positions after the first ``think_after`` token (see module doc)."""

    def _build_blocks(self) -> None:
        super()._build_blocks()
        c = self.cfg
        self.pause = nn.Parameter(torch.randn(c.n_latent, c.d) * 0.02)
        self.think_id = 3 + ("\n" + "".join(chr(i) for i in range(32, 127))).index(c.think_after)
        assert TOK.encode(c.think_after) == [self.think_id]

    def _aux_flag(self) -> int:
        return self.cfg.n_experts

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        c, N = self.cfg, self.cfg.n_latent
        B, T = ids.shape
        D = c.d
        is_t = ids == self.think_id
        eq = torch.where(is_t.any(1), is_t.float().argmax(1), torch.full((B,), T - 1, device=ids.device)).long()
        j = torch.arange(T, device=ids.device)[None].expand(B, T)
        newpos = torch.where(j <= eq[:, None], j, j + N)
        slots = eq[:, None] + 1 + torch.arange(N, device=ids.device)[None]                 # [B,N]
        x = ids.new_zeros(()).float().new_zeros(B, T + N, D)
        x = x.scatter(1, newpos[..., None].expand(B, T, D), self.embed(ids))
        x = x.scatter(1, slots[..., None].expand(B, N, D), self.pause[None].expand(B, N, D))
        valid = torch.ones(B, T + N, dtype=torch.bool, device=ids.device).scatter(1, newpos, ids != PAD)
        pos = torch.arange(T + N, device=ids.device)[None].expand(B, T + N)
        passes = 1
        if c.latent_feedback:
            for k in range(N):                         # pass k only needs positions <= eq + k
                L = int(eq.max()) + k + 1
                self._valid = valid[:, :L]
                h = self.trunk(x[:, :L], pos[:, :L])
                src = h.gather(1, (eq + k)[:, None, None].expand(B, 1, D))
                x = x.scatter(1, (eq + 1 + k)[:, None, None].expand(B, 1, D), src)
                passes += 1
        self._valid = valid
        logits = self.logits(self.trunk(x, pos))
        outpos = torch.where(j < eq[:, None], j, j + N)                                     # '=' reads last slot
        self._stats = {"passes": float(passes), "latent_tokens": float(N),
                       "extra_positions_frac": float(N * B / max(1, int((ids != PAD).sum())))}
        return logits.gather(1, outpos[..., None].expand(B, T, logits.shape[-1]))

    def compute_scale(self) -> Dict[str, float]:
        # With a KV cache, the N feedback passes are N extra decode steps: total work = one pass over T+N positions.
        p = self._stats.get("passes", 1.0)
        return {"": 1.0 / p} if p > 1 else {}


# ------------------------------------------------------------------ presets (~0.2-0.4M params)
BASE = ArchConfig()

PRESETS: Dict[str, Callable[[int], nn.Module]] = {
    # repo reference: learned absolute positions, LayerNorm, GELU MLP, MHA, untied head
    "tinylm_ref": lambda s: TinyLM(TinyConfig(), seed=s),
    "dense": lambda s: DecoderLM(BASE, s),
    "moe": lambda s: DecoderLM(replace(BASE, n_experts=4, top_k=1, expert_ff=96, shared_ff=64), s),
    "hybrid": lambda s: DecoderLM(replace(BASE, pattern=("gla", "swa", "attn"), window=4), s),
    "mod": lambda s: MoDLM(replace(BASE, layers=4, ff=176, capacity=0.5, mod_every=2), s),
    "looped_act": lambda s: LoopedACTLM(replace(BASE, max_loops=4), s),
    "latent_coconut": lambda s: LatentLM(replace(BASE, n_latent=3, latent_feedback=True), s),
    "latent_pause": lambda s: LatentLM(replace(BASE, n_latent=3, latent_feedback=False), s),
    "albert_shared": lambda s: DecoderLM(replace(BASE, emb_dim=32, unique_blocks=1), s),
}


def build(name: str, seed: int = 0) -> nn.Module:
    return PRESETS[name](seed)


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
