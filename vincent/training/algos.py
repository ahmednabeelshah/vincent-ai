"""Learning algorithms (torch). Every function documents its objective.

SFT         L = - sum_t m_t log p_theta(y_t | y_<t) / sum m_t
KD (multi)  L = T^2 * sum_t m_t * KL( sum_i w_i p_i^T || p_theta^T ), p^T = softmax(z/T); weights w_i static or per-token
            adaptive: 'entropy' (w_i ∝ exp(-H_i/tau): trust confident teachers) or 'ce' (w_i ∝ exp(-CE_i(gold)/tau): trust
            teachers that agree with the verified label).
DML         for each peer k: L_k = CE_k + alpha * KL(p_j || p_k), j != k (peers' distributions detached) [Zhang et al. 2018]
DPO         L = -log sigma( beta * [ (log pi(yw)-log ref(yw)) - (log pi(yl)-log ref(yl)) ] )   [Rafailov et al. 2023]
GRPO/RLVR   A_i = (r_i - mean_g r)/(std_g r + eps) within a group of G samples per prompt (zeroed cleanly for constant
            groups); per-token ratio rho = exp(clamp(logp - logp_old)); L = -mean min(rho A, clip(rho,1-e_lo,1+e_hi) A)
            + beta * mean k3(KL to ref), k3 = exp(d) - d - 1 with d = logp_ref - logp.
            RLVR = GRPO whose reward is a programmatic verifier.
            "mean" is TOKEN-level over all completion tokens of the batch (sum_i sum_t / sum_i |o_i|, DAPO-style), not the
            per-sequence 1/G sum_i 1/|o_i| sum_t of the DeepSeekMath paper: no per-sequence length bias.
            Multi-epoch clipped updates with stored rollout log-probs and budget-aware chunking live in `vincent.training.grpo`.
Rejection   sample n per prompt, keep verifier-correct (shortest; ties: first sampled) -> SFT on kept set (RFT / STaR style).
"""
from __future__ import annotations

import copy
import random
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from .tinylm import DEFAULT_CODEC, seq_logprob, token_logprobs, upcast

_LOG_RATIO_CLAMP = 20.0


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
def group_advantages(rewards: torch.Tensor, mode: str = "grpo", eps: float = 1e-4,
                     adv_clip: Optional[float] = None) -> torch.Tensor:
    """rewards [P, G] -> advantages.
      grpo          : (r - mean) / (population_std + eps), zeroed cleanly on constant groups
      grpo_unbiased : (r - mean) / (sample_std + eps) when G > 1, zeroed cleanly on constant groups
      dr_grpo       : mean-centred only (r - mean)
      rloo          : leave-one-out baseline (r - sum_{j!=i} r_j / (G-1))
    Raises ValueError on non-finite rewards or invalid shape/parameters."""
    if rewards.ndim != 2 or rewards.shape[0] == 0 or rewards.shape[1] == 0:
        raise ValueError(f"rewards must be a non-empty 2D tensor [P, G], got {tuple(rewards.shape)}")
    r = upcast(rewards)
    if not torch.isfinite(r).all():
        raise ValueError("non-finite values in GRPO rewards")
    if eps <= 0:
        raise ValueError("eps must be > 0")
    if adv_clip is not None and adv_clip <= 0:
        raise ValueError("adv_clip must be > 0")
    mean = r.mean(1, keepdim=True)
    span = r.max(1, keepdim=True).values - r.min(1, keepdim=True).values
    degenerate = span <= 1e-12 * mean.abs().clamp_min(1.0)
    if mode == "grpo":
        std = r.std(1, keepdim=True, unbiased=False)
        adv = (r - mean) / (std + eps)
    elif mode == "grpo_unbiased":
        std = r.std(1, keepdim=True, unbiased=r.shape[1] > 1)
        adv = (r - mean) / (std + eps)
    elif mode == "dr_grpo":
        adv = r - mean
    elif mode == "rloo":
        g = r.shape[1]
        if g == 1:
            adv = torch.zeros_like(r)
        else:
            adv = r - (r.sum(1, keepdim=True) - r) / (g - 1)
    else:
        raise ValueError(mode)
    adv = torch.where(degenerate, torch.zeros_like(adv), adv)
    if adv_clip is not None:
        adv = adv.clamp(-adv_clip, adv_clip)
    return adv


@torch.no_grad()
def rollout(model, prompts: Sequence[str], G: int, reward_fn: Callable[[str, str], float], temperature: float = 1.0,
            max_new: int = 8, gen: Optional[torch.Generator] = None, codec=DEFAULT_CODEC):
    comps = codec.generate(model, prompts, max_new, temperature, G, gen)
    R = torch.tensor([[reward_fn(p, c) for c in cs] for p, cs in zip(prompts, comps)], dtype=torch.float32)
    return comps, R


def grpo_loss(model, ref, prompts, comps, rewards, old_logp: Optional[torch.Tensor] = None, clip: float = 0.2, beta: float = 0.02,
              adv_mode: str = "grpo", codec=DEFAULT_CODEC, max_new: Optional[int] = None,
              temperature: float = 1.0, *, clip_high: Optional[float] = None,
              ref_logp: Optional[torch.Tensor] = None, ids: Optional[torch.Tensor] = None,
              mask: Optional[torch.Tensor] = None, adv_clip: Optional[float] = None,
              advantages: Optional[torch.Tensor] = None):
    """max_new: the rollout's generation budget. A completion that used all of it was TRUNCATED (no EOS was sampled), so
    the EOS that collate appends is not an action the policy took: its target is masked out of both the PG and KL terms
    (otherwise every truncated rollout trains/penalises an unsampled EOS). Needs codec.n_tokens; ignored without it.
    temperature: the SAMPLING temperature of the rollout; policy and reference log-probs are taken under
    softmax(z / temperature) so the importance ratio and the KL refer to the distribution that produced the samples.
    old_logp: stored rollout log-probs [B, T-1] for effective PPO clipping across multiple optimization epochs.
    clip_high: optional upper clip epsilon (DAPO clip-higher; defaults to `clip`).
    ref_logp: optional precomputed reference log-probs [B, T-1] (avoids redundant reference forward passes)."""
    if clip < 0 or (clip_high is not None and clip_high < 0):
        raise ValueError("clip and clip_high must be >= 0")
    if beta < 0:
        raise ValueError("beta must be >= 0")
    clip_hi = clip if clip_high is None else float(clip_high)
    if ids is None or mask is None:
        pairs = [(p, c) for p, cs in zip(prompts, comps) for c in cs]
        ids, mask = codec.collate(pairs)
        m = mask[:, 1:].clone()
        n_tok = getattr(codec, "n_tokens", None)
        if max_new is not None and n_tok is not None:
            last = (m * torch.arange(m.shape[1], device=m.device, dtype=m.dtype)).argmax(1)  # final target = appended EOS
            for r, (_, c) in enumerate(pairs):
                if n_tok(c) >= max_new and m[r].sum() > 0:
                    m[r, last[r]] = 0
    else:
        m = mask[:, 1:] if mask.shape[1] == ids.shape[1] else mask
    lp = token_logprobs(model, ids, temperature)
    m = m.to(device=lp.device, dtype=lp.dtype)
    if advantages is not None:
        adv = upcast(advantages).to(device=lp.device, dtype=lp.dtype).reshape(-1, 1)
    else:
        adv = group_advantages(rewards, adv_mode, adv_clip=adv_clip).to(device=lp.device, dtype=lp.dtype).reshape(-1, 1)
    if old_logp is None:
        old = lp.detach()
    else:
        old = old_logp.detach().to(device=lp.device, dtype=lp.dtype)
        if old.shape != lp.shape:
            raise ValueError(f"old_logp shape {tuple(old.shape)} != policy logp shape {tuple(lp.shape)}")
    tok_count = m.sum()
    if float(tok_count.detach()) <= 0.0:
        zero = lp.sum() * 0.0
        frac_pos = float((rewards.max(1).values > rewards.min(1).values).float().mean()) if rewards is not None and rewards.ndim == 2 else 0.0
        rew_mean = float(rewards.mean()) if rewards is not None and rewards.numel() > 0 else 0.0
        return zero, {"reward": rew_mean, "kl": 0.0, "approx_kl": 0.0, "clip_frac": 0.0,
                      "tokens": 0.0, "frac_pos": frac_pos}
    log_ratio = (lp - old).clamp(-_LOG_RATIO_CLAMP, _LOG_RATIO_CLAMP)
    ratio = torch.exp(log_ratio)
    clipped_ratio = torch.clamp(ratio, max(0.0, 1.0 - clip), 1.0 + clip_hi)
    pg = -torch.min(ratio * adv, clipped_ratio * adv)
    kl = torch.zeros((), device=lp.device, dtype=lp.dtype)
    if beta and (ref_logp is not None or ref is not None):
        if ref_logp is not None:
            rlp = ref_logp.detach().to(device=lp.device, dtype=lp.dtype)
            if rlp.shape != lp.shape:
                raise ValueError(f"ref_logp shape {tuple(rlp.shape)} != policy logp shape {tuple(lp.shape)}")
        else:
            with torch.no_grad():
                rlp = token_logprobs(ref, ids, temperature)
        d = (rlp - lp).clamp(-_LOG_RATIO_CLAMP, _LOG_RATIO_CLAMP)
        k3 = torch.exp(d) - d - 1.0
        kl = (k3 * m).sum() / tok_count
    loss = (pg * m).sum() / tok_count + beta * kl
    with torch.no_grad():
        active_clip = (((ratio > 1.0 + clip_hi) & (adv > 0)) | ((ratio < max(0.0, 1.0 - clip)) & (adv < 0))).to(lp.dtype)
        clip_frac = float((active_clip * m).sum() / tok_count)
        approx_kl = float((0.5 * (log_ratio ** 2) * m).sum() / tok_count)
        frac_pos = float((rewards.max(1).values > rewards.min(1).values).float().mean()) if rewards is not None and rewards.ndim == 2 else 0.0
        rew_mean = float(rewards.mean()) if rewards is not None and rewards.numel() > 0 else 0.0
    return loss, {"reward": rew_mean, "kl": float(kl.detach()), "approx_kl": approx_kl,
                  "clip_frac": clip_frac, "tokens": float(tok_count.detach()), "frac_pos": frac_pos}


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
