"""KV-cache incremental decoding for TinyLM (dense or MoE), contiguous and paged storage.

`vincent.training.tinylm.generate` recomputes the whole prefix every step: step t costs O(t) token-forwards, so a
completion of length N costs O(N^2) MLP work plus O(N^3)-ish attention work.  With a KV cache every layer stores the
keys/values of already-processed positions; a decode step only runs the *new* token through the MLPs and attends from
it to the cached keys, so step t costs O(1) MLP work and O(t) attention work.

Exactness.  TinyLM is causal and its position signal is an absolute learned embedding, so the hidden state of position
i depends only on tokens[0..i].  Hence K_i, V_i (functions of that hidden state) never change after position i has been
processed, and   softmax(q_t K_{<=t}^T / sqrt(d_h)) V_{<=t}   computed from the cache is mathematically identical to
the full recomputation.  Outputs only differ by floating-point summation order (~1e-6 relative); greedy outputs are
identical unless two logits tie within that tolerance (checked in tests).

The forward here is written against the *modules* of a `TinyLM` (n1, q, k, v, o, n2, up/down or moe), so it works
unchanged for quantised models whose Linear layers were swapped (see `quant.py`).

Two storage back-ends implement the same `write/gather` protocol:
  ContiguousKV   one pre-allocated [H, cap, d_h] buffer per layer, O(1) truncate (used by speculative decoding)
  paged          blocks in a shared pool addressed through a block table (see `paged.py`), used by the scheduler
"""
from __future__ import annotations

from typing import Callable, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...training.tinylm import BOS, EOS, PAD, TOK


# ------------------------------------------------------------------ per-layer math shared by every path
def _split(x: torch.Tensor, h: int) -> torch.Tensor:
    """[n, D] -> [H, n, d_h]"""
    n, d = x.shape
    return x.view(n, h, d // h).transpose(0, 1)


def _ffn(block: nn.Module, y: torch.Tensor) -> torch.Tensor:
    if hasattr(block, "moe"):
        return block.moe(y[None])[0]
    return block.down(F.gelu(block.up(y)))


def attend_with_cache(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, start: int) -> torch.Tensor:
    """q: [H, n, d_h] queries for absolute positions start..start+n-1; k, v: [H, start+n, d_h] (cache incl. new).
    Query i may attend keys j <= start + i (causal with offset)."""
    n, L = q.shape[1], k.shape[1]
    if n == 1:
        return F.scaled_dot_product_attention(q, k, v)
    mask = torch.arange(L)[None, :] <= (start + torch.arange(n))[:, None]
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)


# ------------------------------------------------------------------ contiguous cache
class ContiguousKV:
    """Per-sequence KV cache: layers x [H, capacity, d_h] for K and V; `length` = number of valid positions."""

    def __init__(self, model: nn.Module, capacity: Optional[int] = None, dtype: torch.dtype = torch.float32):
        c = model.c
        cap = capacity or c.max_len
        hd = c.d // c.heads
        self.k = [torch.zeros(c.heads, cap, hd, dtype=dtype) for _ in range(c.layers)]
        self.v = [torch.zeros(c.heads, cap, hd, dtype=dtype) for _ in range(c.layers)]
        self.length = 0
        self.capacity = cap

    def truncate(self, n: int) -> None:
        """Roll back to the first n positions (O(1): stale entries are simply overwritten later)."""
        self.length = min(self.length, n)

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.k + self.v)


@torch.inference_mode()
def extend(model: nn.Module, cache: ContiguousKV, ids: Sequence[int]) -> torch.Tensor:
    """Feed `ids` (new tokens following the cached prefix) through the model, append their K/V to `cache`,
    return logits [n, vocab] for each new position."""
    n, start = len(ids), cache.length
    if start + n > cache.capacity:
        raise ValueError(f"sequence length {start + n} exceeds cache capacity {cache.capacity}")
    pos = torch.arange(start, start + n)
    x = model.emb(torch.as_tensor(list(ids), dtype=torch.long)) + model.pos(pos)
    h = model.c.heads
    for li, b in enumerate(model.blocks):
        y = b.n1(x)
        q, k, v = _split(b.q(y), h), _split(b.k(y), h), _split(b.v(y), h)
        cache.k[li][:, start:start + n] = k
        cache.v[li][:, start:start + n] = v
        a = attend_with_cache(q, cache.k[li][:, :start + n], cache.v[li][:, :start + n], start)
        x = x + b.o(a.transpose(0, 1).reshape(n, -1))
        x = x + _ffn(b, b.n2(x))
    cache.length = start + n
    return model.head(model.nf(x))


# ------------------------------------------------------------------ sampling
def sample(logits: torch.Tensor, temperature: float, gen: Optional[torch.Generator] = None) -> torch.Tensor:
    """logits [..., V] -> token ids [...]: argmax if temperature <= 0 else a draw from softmax(logits / T)."""
    if temperature <= 0:
        return logits.argmax(-1)
    p = torch.softmax(logits.float() / temperature, -1)
    flat = p.reshape(-1, p.shape[-1])
    return torch.multinomial(flat, 1, generator=gen).view(p.shape[:-1])


def probs(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """The distribution `sample` draws from (one-hot argmax when temperature <= 0)."""
    if temperature <= 0:
        return F.one_hot(logits.argmax(-1), logits.shape[-1]).to(torch.float32)
    return torch.softmax(logits.float() / temperature, -1)


# ------------------------------------------------------------------ drop-in replacement for tinylm.generate
@torch.inference_mode()
def generate_kv(model: nn.Module, prompts: Sequence[str], max_new: int = 8, temperature: float = 0.0, n: int = 1,
                gen: Optional[torch.Generator] = None) -> List[List[str]]:
    """Same contract and same RNG consumption pattern as `tinylm.generate` (one multinomial over all rows per step,
    so seeded samples match too), but O(1) MLP work per new token thanks to the KV cache."""
    was = model.training
    model.eval()
    rows = [[BOS] + TOK.encode(p) for p in prompts for _ in range(n)]
    caches = [ContiguousKV(model) for _ in rows]
    out: List[List[int]] = [[] for _ in rows]
    done = [False] * len(rows)
    last = [extend(model, caches[i], r)[-1] for i, r in enumerate(rows)]
    for step in range(max_new):
        logits = torch.stack(last)
        nxt = sample(logits, temperature, gen)
        for i, t in enumerate(nxt.tolist()):
            if done[i]:
                continue
            if t in (EOS, PAD):
                done[i] = True
            else:
                out[i].append(t)
        if all(done) or step == max_new - 1:
            break
        for i, t in enumerate(nxt.tolist()):
            if not done[i]:
                last[i] = extend(model, caches[i], [t])[-1]
    model.train(was)
    texts = [TOK.decode(o) for o in out]
    return [texts[i * n:(i + 1) * n] for i in range(len(prompts))]


@torch.inference_mode()
def greedy_tokens_kv(model: nn.Module, prompt_ids: Sequence[int], max_new: int, stop_on_eos: bool = True) -> List[int]:
    """Greedy continuation token ids with a KV cache (helper for tests / speculative baseline)."""
    cache = ContiguousKV(model)
    logits = extend(model, cache, list(prompt_ids))[-1]
    out: List[int] = []
    for _ in range(max_new):
        t = int(logits.argmax())
        if stop_on_eos and t in (EOS, PAD):
            break
        out.append(t)
        if len(prompt_ids) + len(out) >= cache.capacity:
            break
        logits = extend(model, cache, [t])[-1]
    return out


@torch.inference_mode()
def greedy_tokens_recompute(model: nn.Module, prompt_ids: Sequence[int], max_new: int, stop_on_eos: bool = True) -> List[int]:
    """Reference: full recomputation each step (what tinylm.generate does), returning token ids."""
    ids = list(prompt_ids)
    out: List[int] = []
    for _ in range(max_new):
        t = int(model(torch.tensor([ids]))[0, -1].argmax())
        if stop_on_eos and t in (EOS, PAD):
            break
        out.append(t)
        ids.append(t)
        if len(ids) >= model.c.max_len:
            break
    return out


def logits_full(model: nn.Module, ids: Sequence[int]) -> torch.Tensor:
    with torch.inference_mode():
        return model(torch.tensor([list(ids)]))[0]


def time_fn(fn: Callable[[], object], repeat: int = 3) -> float:
    """Best-of-`repeat` wall time (seconds) — min is the standard low-noise estimator on a shared machine."""
    import time
    best = float("inf")
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best
