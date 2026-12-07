"""Iteration-level (continuous) batching scheduler over a paged KV cache (Orca / vLLM style).

Each `step()` is one model forward over a *varlen* batch: decoding sequences contribute 1 token, newly admitted
sequences contribute their (uncached) prompt.  Token rows of all sequences are concatenated, so every Linear layer runs
once per step on [N_tokens, D]; attention is per sequence (decodes are batched with a key-padding mask).

Policy (vLLM v0 defaults, simplified):
  1. Running sequences get one slot for their next token.  If the pool is exhausted the *most recently admitted*
     running sequence is preempted by recomputation (blocks freed, sequence pushed to the front of the queue with its
     generated tokens appended to its prompt; on re-admission its KV is recomputed, often hitting the prefix cache).
  2. FCFS admission while (a) the KV budget admits the prompt plus one slot keeping `watermark` blocks free,
     (b) running < max_num_seqs, (c) the step's token budget `max_num_batched_tokens` is not exceeded.
  3. `policy="static"` is the baseline: admit only when nothing is running (a batch drains completely before the next
     one starts) — request-level batching as in HF `generate`.
Greedy outputs are independent of batching/preemption (each sequence's logits depend only on its own tokens).
"""
from __future__ import annotations

import itertools
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Deque, Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F

from ...training.tinylm import EOS, PAD
from .kv_decoder import _ffn, _split, sample
from .paged import BlockManager, PagedKVPool

_ids = itertools.count()


@dataclass
class Request:
    prompt: List[int]
    max_new: int = 16
    temperature: float = 0.0
    ignore_eos: bool = False
    arrival: float = 0.0
    rid: str = field(default_factory=lambda: f"r{next(_ids)}")
    on_token: Optional[Callable[[int], None]] = None          # streaming callback (called from the engine thread)


@dataclass
class Sequence_:
    req: Request
    output: List[int] = field(default_factory=list)
    n_computed: int = 0
    first_token_at: Optional[float] = None
    finished_at: Optional[float] = None
    preemptions: int = 0
    finish_reason: str = ""

    @property
    def tokens(self) -> List[int]:
        return self.req.prompt + self.output


@dataclass
class EngineConfig:
    num_blocks: int = 256
    block_size: int = 16
    max_num_seqs: int = 32
    max_num_batched_tokens: int = 512
    enable_prefix_caching: bool = False
    watermark: float = 0.01
    policy: str = "continuous"          # or "static"


class ContinuousBatchingEngine:
    def __init__(self, model, cfg: EngineConfig = EngineConfig(), gen: Optional[torch.Generator] = None,
                 clock: Callable[[], float] = time.perf_counter):
        if cfg.policy not in ("continuous", "static"):
            raise ValueError("policy must be continuous|static")
        self.model, self.cfg, self.gen, self.clock = model.eval(), cfg, gen, clock
        self.bm = BlockManager(cfg.num_blocks, cfg.block_size, cfg.enable_prefix_caching)
        self.pool = PagedKVPool(model, cfg.num_blocks, cfg.block_size)
        self.waiting: Deque[Sequence_] = deque()
        self.running: List[Sequence_] = []
        self.finished: List[Sequence_] = []
        self.steps = 0
        self.preemptions = 0
        self.util_samples: List[Dict[str, float]] = []
        self.max_len = model.c.max_len

    # ------------------------------------------------------------------ API
    def add(self, req: Request) -> Sequence_:
        if len(req.prompt) + 1 > self.max_len:
            raise ValueError("prompt longer than the model context")
        if self.bm.blocks_for(min(self.max_len, len(req.prompt) + req.max_new)) > self.cfg.num_blocks:
            raise ValueError("request can never fit in the KV pool")
        s = Sequence_(req)
        self.waiting.append(s)
        return s

    def has_work(self) -> bool:
        return bool(self.waiting or self.running)

    def run_all(self) -> List[Sequence_]:
        while self.has_work():
            self.step()
        return self.finished

    # ------------------------------------------------------------------ scheduling
    def _preempt(self, victim: Sequence_) -> None:
        self.bm.free_seq(victim.req.rid)
        self.running.remove(victim)
        victim.n_computed = 0
        victim.preemptions += 1
        self.preemptions += 1
        self.waiting.appendleft(victim)

    def _schedule(self) -> List[Sequence_]:
        cfg, bm = self.cfg, self.bm
        # 1) decode slots for running sequences, preempting newest-first on exhaustion
        for s in list(self.running):
            if s not in self.running:
                continue
            while not bm.can_append(s.req.rid, len(s.tokens)):
                victim = self.running[-1]
                self._preempt(victim)
                if victim is s:
                    break
            if s in self.running:
                bm.reserve(s.req.rid, len(s.tokens))
        budget = cfg.max_num_batched_tokens - len(self.running)
        # 2) admission
        if cfg.policy == "static" and self.running:
            return list(self.running)
        reserve = int(cfg.watermark * cfg.num_blocks)
        while self.waiting and len(self.running) < cfg.max_num_seqs:
            s = self.waiting[0]
            toks = s.tokens
            if not bm.can_allocate(toks, reserve):
                break
            if len(toks) > budget and self.running:
                break
            self.waiting.popleft()
            s.n_computed = bm.allocate(s.req.rid, toks)
            budget -= len(toks) - s.n_computed
            self.running.append(s)
        return list(self.running)

    # ------------------------------------------------------------------ forward
    @torch.inference_mode()
    def _forward(self, seqs: List[Sequence_]) -> torch.Tensor:
        """Run all uncomputed tokens of `seqs`; return last-position logits [S, V]."""
        m, B, H = self.model, self.cfg.block_size, self.model.c.heads
        news = [s.tokens[s.n_computed:] for s in seqs]
        starts = [s.n_computed for s in seqs]
        lens = [len(n) for n in news]
        ids = torch.tensor([t for n in news for t in n])
        pos = torch.cat([torch.arange(st, st + n) for st, n in zip(starts, lens)])
        tables = [torch.tensor(self.bm.table(s.req.rid)) for s in seqs]
        blk = torch.cat([t[torch.arange(st, st + n) // B] for t, st, n in zip(tables, starts, lens)])
        off = pos % B
        decode_idx = [i for i, n in enumerate(lens) if n == 1]
        prefill_idx = [i for i, n in enumerate(lens) if n > 1]
        offsets = [0] + list(itertools.accumulate(lens))
        if decode_idx:
            nb = max(len(tables[i]) for i in decode_idx)
            dtab = torch.stack([F.pad(tables[i], (0, nb - len(tables[i]))) for i in decode_idx])
            kv_len = torch.tensor([starts[i] + 1 for i in decode_idx])
            dmask = (torch.arange(nb * B)[None, :] < kv_len[:, None])[:, None, None, :]   # [S,1,1,L]
            drows = torch.tensor([offsets[i] for i in decode_idx])
        x = m.emb(ids) + m.pos(pos)
        for li, b in enumerate(m.blocks):
            y = b.n1(x)
            q, k, v = _split(b.q(y), H), _split(b.k(y), H), _split(b.v(y), H)       # [H, N, hd]
            self.pool.write(li, blk, off, k.transpose(0, 1), v.transpose(0, 1))
            a = torch.empty_like(q)
            if decode_idx:
                K, V = self.pool.gather(li, dtab)                                      # [S,H,L,hd]
                qd = q[:, drows].transpose(0, 1)[:, :, None]                           # [S,H,1,hd]
                a[:, drows] = F.scaled_dot_product_attention(qd, K, V, attn_mask=dmask)[:, :, 0].transpose(0, 1)
            for i in prefill_idx:
                st, n = starts[i], lens[i]
                K, V = self.pool.gather(li, tables[i][None, :self.bm.blocks_for(st + n)])
                L = st + n
                mask = torch.arange(L)[None, :] <= (st + torch.arange(n))[:, None]
                sl = slice(offsets[i], offsets[i] + n)
                a[:, sl] = F.scaled_dot_product_attention(q[:, sl], K[0, :, :L], V[0, :, :L], attn_mask=mask)
            x = x + b.o(a.transpose(0, 1).reshape(len(ids), -1))
            x = x + _ffn(b, b.n2(x))
        last = torch.tensor([offsets[i + 1] - 1 for i in range(len(seqs))])
        return m.head(m.nf(x[last]))

    def step(self) -> List[Sequence_]:
        """One iteration: schedule, forward, sample, retire. Returns sequences that finished in this step."""
        seqs = self._schedule()
        if not seqs:
            return []
        return self._finish_step(seqs, self._forward(seqs))

    def _finish_step(self, seqs: List[Sequence_], logits: torch.Tensor) -> List[Sequence_]:
        self.steps += 1
        temps = torch.tensor([s.req.temperature for s in seqs])
        greedy = logits.argmax(-1)
        nxt = greedy.clone()
        hot = (temps > 0).nonzero(as_tuple=True)[0]
        if len(hot):
            nxt[hot] = sample(logits[hot] / temps[hot, None], 1.0, self.gen)
        now = self.clock()
        done = []
        for s, t in zip(seqs, nxt.tolist()):
            s.n_computed = len(s.tokens)
            self.bm.commit(s.req.rid, s.tokens)
            stop = (t in (EOS, PAD)) and not s.req.ignore_eos
            if not stop:
                s.output.append(t)
                if s.first_token_at is None:
                    s.first_token_at = now
                if s.req.on_token:
                    s.req.on_token(t)
            if stop or len(s.output) >= s.req.max_new or len(s.tokens) >= self.max_len:
                s.finish_reason = "stop" if stop else "length"
                s.finished_at = now
                if s.first_token_at is None:
                    s.first_token_at = now
                self.bm.free_seq(s.req.rid)
                self.running.remove(s)
                self.finished.append(s)
                done.append(s)
        if self.steps % 4 == 0:
            self.util_samples.append(self._util())
        return done

    def _util(self) -> Dict[str, float]:
        u = self.bm.utilisation({s.req.rid: len(s.tokens) for s in self.running})
        u["contiguous_reserved_slots"] = len(self.running) * self.max_len
        return u


# ---------------------------------------------------------------------- trace simulation
def poisson_trace(n: int, rate: float, seed: int, prompt_len=(4, 24), out_len=(8, 96), vocab_lo: int = 3,
                  vocab_hi: int = 98, shared_prefix: Optional[List[int]] = None, prefix_frac: float = 0.0) -> List[Request]:
    """n requests with exponential inter-arrival times (rate req/s), uniform prompt/output lengths."""
    g = torch.Generator().manual_seed(seed)
    t, out = 0.0, []
    for _ in range(n):
        t += float(torch.empty(1).exponential_(rate, generator=g))
        P = int(torch.randint(prompt_len[0], prompt_len[1] + 1, (1,), generator=g))
        G = int(torch.randint(out_len[0], out_len[1] + 1, (1,), generator=g))
        prompt = torch.randint(vocab_lo, vocab_hi, (P,), generator=g).tolist()
        if shared_prefix is not None and float(torch.rand(1, generator=g)) < prefix_frac:
            prompt = list(shared_prefix) + prompt
        out.append(Request(prompt=[1] + prompt, max_new=G, ignore_eos=True, arrival=t))
    return out


def simulate(model, trace: Sequence[Request], cfg: EngineConfig) -> Dict[str, float]:
    """Replay a trace on a virtual clock that advances by the *measured* wall time of each engine step (idle gaps jump
    to the next arrival), so results reflect real compute cost without wall-clock sleeping."""
    base, t0 = [0.0], [0.0]
    eng = ContinuousBatchingEngine(model, cfg, clock=lambda: base[0] + (time.perf_counter() - t0[0]))
    pending = deque(sorted(trace, key=lambda r: r.arrival))
    seqs: List[Sequence_] = []
    while pending or eng.has_work():
        while pending and pending[0].arrival <= base[0]:
            r = pending.popleft()
            seqs.append(eng.add(Request(list(r.prompt), r.max_new, r.temperature, r.ignore_eos, r.arrival)))
        if not eng.has_work():
            base[0] = pending[0].arrival
            continue
        t0[0] = time.perf_counter()
        eng.step()
        base[0] += time.perf_counter() - t0[0]
    return summarize(seqs, eng, base[0])


def _pct(xs: Sequence[float], q: float) -> float:
    xs = sorted(xs)
    if not xs:
        return 0.0
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def summarize(seqs: Sequence[Sequence_], eng: ContinuousBatchingEngine, makespan: float) -> Dict[str, float]:
    lat = [s.finished_at - s.req.arrival for s in seqs]
    ttft = [s.first_token_at - s.req.arrival for s in seqs]
    toks = sum(len(s.output) for s in seqs)
    tpot = [(s.finished_at - s.first_token_at) / max(1, len(s.output) - 1) for s in seqs]
    util = eng.util_samples
    paged_used = sum(u["slots_used"] for u in util)
    out = {"requests": len(seqs), "generated_tokens": toks, "makespan_s": makespan,
           "throughput_tok_s": toks / makespan if makespan else 0.0,
           "latency_mean_s": sum(lat) / len(lat), "latency_p50_s": _pct(lat, .5), "latency_p95_s": _pct(lat, .95),
           "ttft_p50_s": _pct(ttft, .5), "ttft_p95_s": _pct(ttft, .95), "tpot_mean_s": sum(tpot) / len(tpot),
           "engine_steps": eng.steps, "preemptions": eng.preemptions,
           "kv_util_paged": paged_used / max(1, sum(u["slots_reserved"] for u in util)),
           "kv_util_contiguous": paged_used / max(1, sum(u["contiguous_reserved_slots"] for u in util))}
    if eng.cfg.enable_prefix_caching:
        out["prefix_token_hit_rate"] = eng.bm.stats.token_hit_rate
    return out
