"""Knowledge-distillation losses.

Same vocabulary (identical tokenizers): token-level KL(p_T^tau || p_S^tau) * tau^2 (:func:`token_kd_loss`). It is
refused (:class:`TokenizerMismatchError`) unless the two tokenizers have identical vocabularies, because a KL
between distributions over different vocabularies indexed by position is meaningless.

Different vocabularies, on byte-offset aligned spans (:mod:`.align`):

* :func:`span_binary_kl` -- for every aligned span ``s`` of the teacher's response, the teacher and the student
  each assign a probability to the event "the continuation at this common boundary is exactly the text of s"
  (product of their own token probabilities over the span). The loss is the KL divergence between the two
  Bernoulli distributions of that event. It is zero iff the two models give every aligned span the same
  probability, it is invariant to how either tokenizer segments the span, and it needs only the teacher's
  per-token log-probabilities (storable offline).
* :func:`uld_topk_distance` -- universal-logit-distillation style: at each common boundary, the L1 distance
  between the teacher's and student's sorted top-k next-token probabilities plus their tail masses (the optimal
  transport cost between the two sorted distributions under a rank-uniform ground cost). Vocabulary-agnostic
  but blind to token identity, so it is a regulariser on the distribution's shape, not a replacement for the
  span loss.
"""
from __future__ import annotations

from typing import Any, Sequence, Tuple

import torch
import torch.nn.functional as F


class TokenizerMismatchError(ValueError):
    pass


def tokenizers_compatible(a: Any, b: Any) -> bool:
    if a is b:
        return True
    return (a.get_vocab() == b.get_vocab() and len(a) == len(b)
            and (a.eos_token_id, a.pad_token_id) == (b.eos_token_id, b.pad_token_id))


def require_token_kd(teacher_tok: Any, student_tok: Any) -> None:
    if not tokenizers_compatible(teacher_tok, student_tok):
        raise TokenizerMismatchError("token-level logit KD needs identical vocabularies; use span-aligned KD")


def token_kd_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor, mask: torch.Tensor,
                  temperature: float = 2.0) -> torch.Tensor:
    """KL(teacher || student) at temperature tau, times tau^2, averaged over mask==1 positions."""
    if student_logits.shape != teacher_logits.shape:
        raise TokenizerMismatchError(f"logit shapes differ: {tuple(student_logits.shape)} vs {tuple(teacher_logits.shape)}")
    t = temperature
    lt = F.log_softmax(teacher_logits.float() / t, -1)
    ls = F.log_softmax(student_logits.float() / t, -1)
    kl = (lt.exp() * (lt - ls)).sum(-1)
    m = mask.float()
    return (kl * m).sum() / m.sum().clamp_min(1) * t * t


def span_sums(token_lp: torch.Tensor, ranges: Sequence[Tuple[int, int]]) -> torch.Tensor:
    """Sum of per-token log-probabilities over each [i0, i1) range."""
    if not ranges:
        return token_lp.new_zeros(0)
    c = torch.cat([token_lp.new_zeros(1), token_lp.cumsum(0)])
    i0 = torch.tensor([r[0] for r in ranges], device=token_lp.device)
    i1 = torch.tensor([r[1] for r in ranges], device=token_lp.device)
    return c[i1] - c[i0]


def _log1mexp(x: torch.Tensor) -> torch.Tensor:
    """log(1 - exp(x)) for x <= 0, numerically stable."""
    x = x.clamp(max=-1e-7)
    return torch.where(x > -0.6931, torch.log(-torch.expm1(x)), torch.log1p(-torch.exp(x)))


def span_binary_kl(teacher_span_lp: torch.Tensor, student_span_lp: torch.Tensor) -> torch.Tensor:
    """Per-span KL(Bern(p_T) || Bern(p_S)) with p = exp(span log-probability)."""
    t = teacher_span_lp.float().clamp(max=-1e-7)
    s = student_span_lp.float().clamp(max=-1e-7)
    p = t.exp()
    return p * (t - s) + (1 - p) * (_log1mexp(t) - _log1mexp(s))


def uld_topk_distance(teacher_topk_lp: torch.Tensor, student_logits: torch.Tensor) -> torch.Tensor:
    """Per-position L1 between sorted top-k probabilities (+ tail mass). teacher_topk_lp: [m, k] (any order)."""
    k = teacher_topk_lp.shape[-1]
    pt = teacher_topk_lp.float().exp().sort(-1, descending=True).values
    ps = F.softmax(student_logits.float(), -1).topk(min(k, student_logits.shape[-1]), -1).values
    if ps.shape[-1] < k:
        ps = F.pad(ps, (0, k - ps.shape[-1]))
    tail = ((1 - pt.sum(-1)).clamp_min(0) - (1 - ps.sum(-1)).clamp_min(0)).abs()
    return (pt - ps).abs().sum(-1) + tail
