"""Learning algorithms (torch). Every function documents its objective.

SFT         L = - sum_t m_t log p_theta(y_t | y_<t) / sum m_t
KD (multi)  L = T^2 * sum_t m_t * KL( sum_i w_i p_i^T || p_theta^T ), p^T = softmax(z/T); weights w_i static or per-token
            adaptive: 'entropy' (w_i ∝ exp(-H_i/tau): trust confident teachers) or 'ce' (w_i ∝ exp(-CE_i(gold)/tau): trust
            teachers that agree with the verified label).
DML         for each peer k: L_k = CE_k + alpha * KL(p_j || p_k), j != k (peers' distributions detached) [Zhang et al. 2018]
DPO         L = -log sigma( beta * [ (log pi(yw)-log ref(yw)) - (log pi(yl)-log ref(yl)) ] )   [Rafailov et al. 2023]
GRPO/RLVR   A_i = (r_i - mean_g r)/(std_g r + eps) within a group of G samples per prompt; per-token ratio
            rho = exp(logp - logp_old); L = -mean min(rho A, clip(rho,1-e,1+e) A) + beta * mean k3(KL to ref),
            k3 = exp(d) - d - 1 with d = logp_ref - logp.  RLVR = GRPO whose reward is a programmatic verifier.
            "mean" is TOKEN-level over all completion tokens of the batch (sum_i sum_t / sum_i |o_i|, DAPO-style), not the
            per-sequence 1/G sum_i 1/|o_i| sum_t of the DeepSeekMath paper: no per-sequence length bias.
Rejection   sample n per prompt, keep verifier-correct (shortest; ties: first sampled) -> SFT on kept set (RFT / STaR style).
"""
from __future__ import annotations

import copy
import random
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from .tinylm import DEFAULT_CODEC, seq_logprob, token_logprobs, upcast


def sft_loss(model, ids, mask) -> Tuple[torch.Tensor, Dict[str, float]]:
    logits = model(ids)[:, :-1]
    tgt, m = ids[:, 1:], mask[:, 1:]
    ce = F.cross_entropy(upcast(logits.reshape(-1, logits.shape[-1])), tgt.reshape(-1), reduction="none").view_as(m)
    loss = (ce * m).sum() / m.sum().clamp_min(1)
    pure = float(loss.detach())
    aux = getattr(model, "aux_loss", None)
    if aux is not None and getattr(getattr(model, "c", None), "n_experts", 0):
        loss = loss + model.c.aux_coef * aux
    return loss, {"ce": pure}


# ------------------------------------------------------------------ distillation
def teacher_weights(t_logits: Sequence[torch.Tensor], gold: Optional[torch.Tensor], mode: str, tau: float, static: Optional[Sequence[float]]):
    """Per-token teacher weights [n_teachers, B, T]."""
    n = len(t_logits)
    if mode == "static" or (mode == "ce" and gold is None):
        w = torch.tensor(static or [1.0 / n] * n)
        return (w / w.sum())[:, None, None].expand(n, *t_logits[0].shape[:2])
    if mode == "entropy":
        H = torch.stack([-(F.softmax(z, -1) * F.log_softmax(z, -1)).sum(-1) for z in t_logits])
        return F.softmax(-H / tau, 0)
    ce = torch.stack([F.cross_entropy(z.reshape(-1, z.shape[-1]), gold.reshape(-1), reduction="none").view(gold.shape) for z in t_logits])
    return F.softmax(-ce / tau, 0)


def multi_teacher_kd_loss(student_logits, teacher_logits: Sequence[torch.Tensor], mask, gold=None, T: float = 2.0,
                          mode: str = "entropy", tau: float = 1.0, static=None, ce_weight: float = 0.0):
    """Forward KL of the student to the (adaptive) mixture of teacher distributions, + optional CE on gold."""
    w = teacher_weights(teacher_logits, gold, mode, tau, static)                      # [n,B,T]
    P = sum(w[i][..., None] * F.softmax(upcast(z) / T, -1) for i, z in enumerate(teacher_logits))
    logq = F.log_softmax(upcast(student_logits) / T, -1)
    kl = (P * (torch.log(P.clamp_min(1e-9)) - logq)).sum(-1)
    loss = (T * T) * (kl * mask).sum() / mask.sum().clamp_min(1)
    if ce_weight and gold is not None:
        ce = F.cross_entropy(student_logits.reshape(-1, student_logits.shape[-1]), gold.reshape(-1), reduction="none").view_as(mask)
        loss = loss + ce_weight * (ce * mask).sum() / mask.sum().clamp_min(1)
    return loss


def dml_loss(models: Sequence[torch.nn.Module], ids, mask, alpha: float = 1.0, T: float = 1.0):
    """Deep mutual learning across k trainable peers; returns total loss (sum over peers) and per-peer CE."""
    outs = [m(ids)[:, :-1] for m in models]
    tgt, mk = ids[:, 1:], mask[:, 1:]
    total, ces = 0.0, []
    for k, zk in enumerate(outs):
        ce = (F.cross_entropy(upcast(zk.reshape(-1, zk.shape[-1])), tgt.reshape(-1), reduction="none").view_as(mk) * mk).sum() / mk.sum().clamp_min(1)
        kl = 0.0
        for j, zj in enumerate(outs):
            if j != k:
                pj = F.softmax(zj.detach() / T, -1)
                kl = kl + ((pj * (torch.log(pj.clamp_min(1e-9)) - F.log_softmax(zk / T, -1))).sum(-1) * mk).sum() / mk.sum().clamp_min(1)
        total = total + ce + alpha * kl / max(1, len(models) - 1)
        ces.append(float(ce))
    return total, {f"ce{k}": c for k, c in enumerate(ces)}


# ------------------------------------------------------------------ preference
def dpo_loss(pc, pr, rc, rr, beta: float = 0.1, label_smoothing: float = 0.0):
    margin = beta * ((pc - rc) - (pr - rr))
    loss = -(1 - label_smoothing) * F.logsigmoid(margin) - label_smoothing * F.logsigmoid(-margin)
    return loss.mean(), margin.detach()


def dpo_step_loss(model, ref, batch: Sequence[Tuple[str, str, str]], beta: float = 0.1, sft_coef: float = 0.0, codec=DEFAULT_CODEC):
    """batch: (prompt, chosen, rejected)."""
    ids_c, m_c = codec.collate([(p, c) for p, c, _ in batch])
    ids_r, m_r = codec.collate([(p, r) for p, _, r in batch])
    pc, pr = seq_logprob(model, ids_c, m_c), seq_logprob(model, ids_r, m_r)
    with torch.no_grad():
        rc, rr = seq_logprob(ref, ids_c, m_c), seq_logprob(ref, ids_r, m_r)
    loss, margin = dpo_loss(pc, pr, rc, rr, beta)
    if sft_coef:
        loss = loss + sft_coef * (-(pc / m_c[:, 1:].sum(-1).clamp_min(1)).mean())
    return loss, {"margin": float(margin.mean()), "acc": float((margin > 0).float().mean())}


# ------------------------------------------------------------------ RL (GRPO / RLVR)
def group_advantages(rewards: torch.Tensor, mode: str = "grpo", eps: float = 1e-4) -> torch.Tensor:
    """rewards [P, G] -> advantages. grpo: z-score; dr_grpo: mean-centred only; rloo: leave-one-out baseline."""
    mean = rewards.mean(1, keepdim=True)
    if mode == "grpo":
        return (rewards - mean) / (rewards.std(1, keepdim=True, unbiased=False) + eps)
    if mode == "dr_grpo":
        return rewards - mean
    if mode == "rloo":
        g = rewards.shape[1]
        return rewards - (rewards.sum(1, keepdim=True) - rewards) / max(1, g - 1)
    raise ValueError(mode)


@torch.no_grad()
def rollout(model, prompts: Sequence[str], G: int, reward_fn: Callable[[str, str], float], temperature: float = 1.0,
            max_new: int = 8, gen: Optional[torch.Generator] = None, codec=DEFAULT_CODEC):
    comps = codec.generate(model, prompts, max_new, temperature, G, gen)
    R = torch.tensor([[reward_fn(p, c) for c in cs] for p, cs in zip(prompts, comps)])
    return comps, R


def grpo_loss(model, ref, prompts, comps, rewards, old_logp: Optional[torch.Tensor] = None, clip: float = 0.2, beta: float = 0.02,
              adv_mode: str = "grpo", codec=DEFAULT_CODEC, max_new: Optional[int] = None,
              temperature: float = 1.0):
    """max_new: the rollout's generation budget. A completion that used all of it was TRUNCATED (no EOS was sampled), so
    the EOS that collate appends is not an action the policy took: its target is masked out of both the PG and KL terms
    (otherwise every truncated rollout trains/penalises an unsampled EOS). Needs codec.n_tokens; ignored without it.
    temperature: the SAMPLING temperature of the rollout; policy and reference log-probs are taken under
    softmax(z / temperature) so the importance ratio and the KL refer to the distribution that produced the samples."""
    pairs = [(p, c) for p, cs in zip(prompts, comps) for c in cs]
    ids, mask = codec.collate(pairs)
    lp = token_logprobs(model, ids, temperature)
    m = mask[:, 1:].clone()
    n_tok = getattr(codec, "n_tokens", None)
    if max_new is not None and n_tok is not None:
        last = (m * torch.arange(m.shape[1], dtype=m.dtype)).argmax(1)      # final target = appended EOS
        for r, (_, c) in enumerate(pairs):
            if n_tok(c) >= max_new and m[r].sum() > 0:
                m[r, last[r]] = 0
    adv = group_advantages(rewards, adv_mode).reshape(-1, 1)
    old = lp.detach() if old_logp is None else old_logp
    ratio = torch.exp(lp - old)
    pg = -torch.min(ratio * adv, torch.clamp(ratio, 1 - clip, 1 + clip) * adv)
    kl = torch.zeros(())
    if ref is not None and beta:
        with torch.no_grad():
            rlp = token_logprobs(ref, ids, temperature)
        d = rlp - lp
        k3 = torch.exp(d) - d - 1
        kl = (k3 * m).sum() / m.sum().clamp_min(1)
    loss = (pg * m).sum() / m.sum().clamp_min(1) + beta * kl
    return loss, {"reward": float(rewards.mean()), "kl": float(kl.detach()), "tokens": float(m.sum()), "frac_pos": float((rewards.max(1).values > rewards.min(1).values).float().mean())}


def rejection_sample(model, prompts: Sequence[str], verify: Callable[[str, str], bool], n: int = 8, temperature: float = 1.0,
                     max_new: int = 8, gen: Optional[torch.Generator] = None, codec=DEFAULT_CODEC) -> List[Tuple[str, str]]:
    """Keep, per prompt, the shortest verified completion (ties: first). Prompts with no correct sample are dropped."""
    out = []
    comps = codec.generate(model, prompts, max_new, temperature, n, gen)
    for p, cs in zip(prompts, comps):
        good = sorted((c for c in cs if verify(p, c)), key=len)
        if good:
            out.append((p, good[0]))
    return out


def accuracy(model, data: Sequence[Tuple[str, str]], correct: Callable[[str, str], bool], max_new: int = 8, codec=DEFAULT_CODEC) -> float:
    outs = codec.generate(model, [p for p, _ in data], max_new, 0.0, 1)
    return sum(correct(p, o[0]) for (p, _), o in zip(data, outs)) / max(1, len(data))
