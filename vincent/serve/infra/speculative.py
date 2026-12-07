"""Speculative decoding (Leviathan et al. 2023; Chen et al. 2023) with exact rejection-sampling acceptance.

One round: the draft q proposes x_1..x_k autoregressively (x_i ~ q_i); the target p scores prefix+x_1..x_k in ONE forward
(k+1 next-token distributions p_1..p_{k+1}).  For i = 1..k accept x_i with probability min(1, p_i(x_i)/q_i(x_i)); at the
first rejection emit y ~ r_i = norm(max(0, p_i - q_i)) and stop; if all k are accepted emit a bonus y ~ p_{k+1}.

Correctness (one position, drop index i):  P(emit x) = q(x) min(1, p(x)/q(x)) + (1 - beta) r(x),
  beta = sum_y min(q(y), p(y))  (acceptance probability),   r(x) = (p(x) - min(q(x), p(x))) / (1 - beta).
  So P(emit x) = min(q(x), p(x)) + p(x) - min(q(x), p(x)) = p(x).
Conditioning on the emitted token, the next position is the same argument with the updated prefix, so by induction
the whole emitted sequence is distributed exactly as autoregressive sampling from p.  (If beta = 1, p = q and the
residual is never used.)  With temperature 0 both p and q are one-hot: x_i is accepted iff it equals the target argmax,
the residual is the target argmax, so greedy output is token-for-token the target's greedy output.

Expected tokens per target forward with i.i.d. acceptance alpha: (1 - alpha^{k+1}) / (1 - alpha)."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import torch

from ...training.tinylm import EOS, PAD
from .kv_decoder import ContiguousKV, extend, probs


def accept_reject(p: torch.Tensor, q: torch.Tensor, draft: Sequence[int], gen: Optional[torch.Generator] = None
                  ) -> Tuple[int, int]:
    """p: [k+1, V] target distributions, q: [k, V] draft distributions, draft: k proposed tokens.
    Returns (n_accepted, next_token) where next_token is the residual/bonus sample."""
    k = len(draft)
    u = torch.rand(k, generator=gen) if k else torch.empty(0)
    for i, x in enumerate(draft):
        px, qx = float(p[i, x]), float(q[i, x])
        if qx > 0 and u[i] * qx <= px:            # u < p/q  (written without division)
            continue
        r = (p[i] - q[i]).clamp_min(0)
        s = float(r.sum())
        r = r / s if s > 0 else p[i]              # s == 0 only if p == q, where rejection has probability 0
        return i, int(torch.multinomial(r, 1, generator=gen))
    return k, int(torch.multinomial(p[k], 1, generator=gen))


def emitted_distribution(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Closed-form distribution of the first emitted token for k=1 (used to check the proof numerically)."""
    acc = torch.minimum(p, q)
    beta = acc.sum()
    r = (p - q).clamp_min(0)
    r = r / r.sum() if float(r.sum()) > 0 else p
    return acc + (1 - beta) * r


@dataclass
class SpecStats:
    rounds: int = 0
    proposed: int = 0
    accepted: int = 0
    emitted: int = 0
    target_forwards: int = 0
    draft_forwards: int = 0
    accepted_per_round: List[int] = field(default_factory=list)

    @property
    def acceptance_rate(self) -> float:
        return self.accepted / self.proposed if self.proposed else 0.0

    @property
    def tokens_per_target_forward(self) -> float:
        return self.emitted / self.target_forwards if self.target_forwards else 0.0


@torch.inference_mode()
def speculative_generate(target, draft, prompt: Sequence[int], max_new: int, k: int = 4, temperature: float = 0.0,
                         gen: Optional[torch.Generator] = None, stop_on_eos: bool = True,
                         stats: Optional[SpecStats] = None) -> List[int]:
    """Generate up to `max_new` tokens from `target` using `draft` proposals; both TinyLMs share the vocabulary."""
    st = stats if stats is not None else SpecStats()
    cap = min(target.c.max_len, draft.c.max_len)
    tc, dc = ContiguousKV(target, cap), ContiguousKV(draft, cap)
    seq = list(prompt)
    out: List[int] = []
    while len(out) < max_new and len(seq) < cap:
        kk = min(k, max_new - len(out) - 1, cap - len(seq) - 1)
        props: List[int] = []
        qs = []
        if kk > 0:
            dl = extend(draft, dc, seq[dc.length:])[-1]
            st.draft_forwards += 1
            for j in range(kk):
                qd = probs(dl, temperature)
                x = int(torch.multinomial(qd, 1, generator=gen)) if temperature > 0 else int(qd.argmax())
                props.append(x)
                qs.append(qd)
                if j < kk - 1:
                    dl = extend(draft, dc, [x])[-1]
                    st.draft_forwards += 1
        tl = extend(target, tc, seq[tc.length:] + props)[-(len(props) + 1):]
        st.target_forwards += 1
        p = probs(tl, temperature)
        q = torch.stack(qs) if qs else torch.empty(0, p.shape[-1])
        n_acc, y = accept_reject(p, q, props, gen)
        st.rounds += 1
        st.proposed += len(props)
        st.accepted += n_acc
        st.accepted_per_round.append(n_acc)
        new = props[:n_acc] + [y]
        base = len(seq)
        tc.truncate(base + n_acc)                 # target KV valid for seq + accepted drafts (y not yet fed)
        dc.truncate(min(dc.length, base + n_acc))
        stop = False
        for t in new:
            if stop_on_eos and t in (EOS, PAD):
                stop = True
                break
            seq.append(t)
            out.append(t)
            st.emitted += 1
            if len(out) >= max_new:
                break
        if stop:
            break
    return out


@torch.inference_mode()
def autoregressive_generate(model, prompt: Sequence[int], max_new: int, temperature: float = 0.0,
                            gen: Optional[torch.Generator] = None, stop_on_eos: bool = True) -> List[int]:
    """Plain KV-cache sampling from one model (the baseline speculative decoding must match in distribution)."""
    c = ContiguousKV(model)
    lg = extend(model, c, list(prompt))[-1]
    out: List[int] = []
    while len(out) < max_new and len(prompt) + len(out) < model.c.max_len:
        pr = probs(lg, temperature)
        t = int(torch.multinomial(pr, 1, generator=gen)) if temperature > 0 else int(pr.argmax())
        if stop_on_eos and t in (EOS, PAD):
            break
        out.append(t)
        if len(prompt) + len(out) >= model.c.max_len:
            break
        lg = extend(model, c, [t])[-1]
    return out


def timed(fn, *a, **kw) -> Tuple[object, float]:
    t0 = time.perf_counter()
    r = fn(*a, **kw)
    return r, time.perf_counter() - t0
