"""Pure loss / estimator functions (torch). No model calls here: inputs are log-probabilities, values or embeddings,
so each objective can be unit-tested against closed forms.

Notation: x prompt, y completion, pi = trainable policy, ref = frozen reference, log pi(y|x) = sum_t log pi(y_t|x,y_<t)
("sum" log-prob), bar(log pi)(y|x) = log pi(y|x) / |y| ("average" log-prob), sigma = logistic, beta > 0 temperature.

Preference
  DPO   L = -log sigma(beta * h),  h = [log pi(yw) - log ref(yw)] - [log pi(yl) - log ref(yl)]   (algos.dpo_loss, reused)
  IPO   L = (h - 1/(2 tau))^2                                                                       [Azar et al. 2023]
        A squared loss: the optimum is the finite margin h* = 1/(2 tau) instead of DPO's h -> +inf, which is IPO's
        fix for DPO over-fitting deterministic preferences.
  ORPO  L = NLL(yw) + lambda * L_OR,  L_OR = -log sigma(log odds(yw) - log odds(yl)),
        odds(y) = P(y)/(1-P(y)) with P(y) = exp(bar(log pi)(y|x)); reference-free, SFT and preference in one stage
        [Hong et al. 2024]. log odds(y) = l - log(1 - e^l), l = bar(log pi)(y|x) < 0.
  KTO   r(x,y) = log pi(y|x) - log ref(y|x);  z0 = max(0, E_{x, y' mismatched}[r(x,y')]) (detached reference point)
        v(x,y) = lambda_D sigma(beta (r - z0))  if y desirable,   lambda_U sigma(beta (z0 - r))  if y undesirable
        L = E[lambda_y - v(x,y)]   (Kahneman-Tversky value function; needs only unpaired binary labels)
        [Ethayarajh et al. 2024]. With z0 = 0: L_D = lambda_D sigma(-beta r), L_U = lambda_U sigma(beta r).
  SimPO L = -log sigma(beta bar(log pi)(yw) - beta bar(log pi)(yl) - gamma)  (reference-free, length-normalised,
        target reward margin gamma)                                                                  [Meng et al. 2024]

RL (token level, terminal verifier reward)
  GAE   delta_t = r_t + gamma V(s_{t+1}) - V(s_t),  A_t = sum_k (gamma lambda)^k delta_{t+k}           [Schulman 2016]
        (lambda = 1, gamma = 1: A_t = R - V(s_t), the Monte-Carlo advantage; lambda = 0: A_t = delta_t, the TD error)
  PPO   L_pi = -E_t[min(rho_t A_t, clip(rho_t, 1-eps, 1+eps) A_t)],  rho_t = pi(a_t|s_t)/pi_old(a_t|s_t)
        L_V  = 1/2 E_t[max((V - R_t)^2, (V_old + clip(V - V_old, -eps_v, eps_v) - R_t)^2)],  R_t = A_t + V_old(s_t)
                                                                                                    [Schulman 2017]
  REINFORCE  A_i = r_i - b,  b = exponential moving average of past batch-mean rewards                [Williams 1992]
  RLOO       A_i = r_i - 1/(G-1) sum_{j != i} r_j  (algos.group_advantages(mode="rloo"))           [Kool et al. 2019]
  GRPO       A_i = (r_i - mean_g r) / (std_g r + eps)  (algos.group_advantages(mode="grpo"))      [Shao et al. 2024]

Representation / continual
  InfoNCE  L = -1/N sum_i log [ exp(s(a_i, p_i)/tau) / sum_{j in N(i)} exp(s(a_i, p_j)/tau) ],  s = cosine similarity;
           N(i) = {i} ∪ {j : label_j != label_i} (supervised-contrastive masking of false negatives)   [Oord et al. 2018]
           Lower bound on mutual information: I(a; p) >= log N - L.
  EWC      L = L_task + lambda/2 sum_k F_k (theta_k - theta*_k)^2,  F = diag E[(d/dtheta log p(y|x))^2]
           (Laplace approximation of the posterior of the previous tasks)                       [Kirkpatrick et al. 2017]
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from ..algos import dpo_loss, group_advantages  # noqa: F401  (re-exported: DPO / GRPO / RLOO are the existing ones)


# ------------------------------------------------------------------ preference
def ipo_loss(pc: torch.Tensor, pr: torch.Tensor, rc: torch.Tensor, rr: torch.Tensor, tau: float = 0.1) -> Tuple[torch.Tensor, torch.Tensor]:
    """IPO: (h - 1/(2 tau))^2 with h the reference-adjusted log-ratio margin. Returns (mean loss, h detached)."""
    h = (pc - rc) - (pr - rr)
    return ((h - 1.0 / (2.0 * tau)) ** 2).mean(), h.detach()


def log_odds(avg_logp: torch.Tensor) -> torch.Tensor:
    """log(P/(1-P)) for P = exp(avg_logp), computed stably as l - log(-expm1(l)) (l clamped strictly below 0)."""
    lp = avg_logp.clamp(max=-1e-6)
    return lp - torch.log(-torch.expm1(lp))


def orpo_loss(pc_avg: torch.Tensor, pr_avg: torch.Tensor, nll_chosen: torch.Tensor, lam: float = 0.1) -> Tuple[torch.Tensor, Dict[str, float]]:
    """ORPO: NLL(yw) + lam * -log sigma(log odds(yw) - log odds(yl)). pc_avg / pr_avg are per-token average log-probs [B];
    nll_chosen is the (token-averaged) SFT loss on the chosen completions (scalar)."""
    lor = log_odds(pc_avg) - log_odds(pr_avg)
    l_or = -F.logsigmoid(lor).mean()
    return nll_chosen + lam * l_or, {"l_or": float(l_or.detach()), "log_odds_ratio": float(lor.detach().mean())}


def kto_reference_point(pol_mismatch_logp: torch.Tensor, ref_mismatch_logp: torch.Tensor) -> torch.Tensor:
    """z0 = max(0, mean_i[log pi(y_{i+1}|x_i) - log ref(y_{i+1}|x_i)]) on mismatched (prompt, completion) pairs:
    a batch estimate of KL(pi || ref); detached so it acts as a baseline, not a gradient path (as in the paper / TRL)."""
    return (pol_mismatch_logp - ref_mismatch_logp).mean().clamp_min(0).detach()


def kto_loss(pol_logp: torch.Tensor, ref_logp: torch.Tensor, desirable: torch.Tensor, z0: torch.Tensor | float = 0.0,
             beta: float = 0.1, lam_d: float = 1.0, lam_u: float = 1.0) -> Tuple[torch.Tensor, Dict[str, float]]:
    """KTO on an unpaired batch. desirable: bool [B]. Loss per item = lambda_y - v(x,y) (see module docstring)."""
    r = pol_logp - ref_logp
    z = torch.as_tensor(z0, dtype=r.dtype)
    d = desirable.bool()
    v = torch.where(d, lam_d * torch.sigmoid(beta * (r - z)), lam_u * torch.sigmoid(beta * (z - r)))
    lam = torch.where(d, torch.full_like(r, lam_d), torch.full_like(r, lam_u))
    loss = (lam - v).mean()
    rd = r[d].mean() if d.any() else torch.zeros(())
    ru = r[~d].mean() if (~d).any() else torch.zeros(())
    return loss, {"z0": float(z), "r_desirable": float(rd.detach()), "r_undesirable": float(ru.detach())}


def simpo_loss(pc_avg: torch.Tensor, pr_avg: torch.Tensor, beta: float = 2.0, gamma: float = 0.5) -> Tuple[torch.Tensor, torch.Tensor]:
    """SimPO: -log sigma(beta*avg_logp(yw) - beta*avg_logp(yl) - gamma). Returns (mean loss, margin detached)."""
    m = beta * (pc_avg - pr_avg) - gamma
    return -F.logsigmoid(m).mean(), m.detach()


# ------------------------------------------------------------------ RL
def gae(rewards: torch.Tensor, values: torch.Tensor, mask: torch.Tensor, gamma: float = 1.0, lam: float = 0.95) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generalised advantage estimation over [B, T] token positions. mask marks action (completion) positions, assumed
    contiguous per row; the state after the last action is terminal (V = 0). Returns (advantages, returns = A + V),
    both zero outside the mask."""
    B, T = rewards.shape
    adv = torch.zeros_like(rewards)
    next_adv = torch.zeros(B, dtype=rewards.dtype)
    for t in range(T - 1, -1, -1):
        if t + 1 < T:
            nv = values[:, t + 1] * mask[:, t + 1]
            next_adv = adv[:, t + 1]
        else:
            nv = torch.zeros(B, dtype=rewards.dtype)
            next_adv = torch.zeros(B, dtype=rewards.dtype)
        delta = rewards[:, t] + gamma * nv - values[:, t]
        adv[:, t] = (delta + gamma * lam * next_adv) * mask[:, t]
    return adv, (adv + values) * mask


def masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return (x * mask).sum() / mask.sum().clamp_min(1)


def whiten(x: torch.Tensor, mask: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """(x - mean) / std over masked entries (PPO advantage normalisation); zero outside the mask."""
    mu = masked_mean(x, mask)
    var = masked_mean((x - mu) ** 2, mask)
    return (x - mu) / torch.sqrt(var + eps) * mask


def ppo_policy_loss(logp: torch.Tensor, old_logp: torch.Tensor, adv: torch.Tensor, mask: torch.Tensor, clip: float = 0.2) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Clipped surrogate -min(rho A, clip(rho) A), token-masked mean. Gradient is exactly zero for tokens where the clip
    is active on the pessimistic side (rho > 1+eps with A > 0, or rho < 1-eps with A < 0)."""
    ratio = torch.exp(logp - old_logp)
    obj = torch.min(ratio * adv, torch.clamp(ratio, 1 - clip, 1 + clip) * adv)
    clipped = ((ratio - 1).abs() > clip).float()
    return -masked_mean(obj, mask), {"clipfrac": float(masked_mean(clipped, mask))}


def ppo_value_loss(v: torch.Tensor, v_old: torch.Tensor, returns: torch.Tensor, mask: torch.Tensor, clip_v: float = 0.2) -> torch.Tensor:
    """1/2 max((V - R)^2, (V_old + clip(V - V_old, -c, c) - R)^2), token-masked mean."""
    v_clip = v_old + torch.clamp(v - v_old, -clip_v, clip_v)
    return 0.5 * masked_mean(torch.max((v - returns) ** 2, (v_clip - returns) ** 2), mask)


def reinforce_advantages(rewards: torch.Tensor, baseline: float) -> torch.Tensor:
    """A_i = r_i - b (b an externally maintained moving-average baseline: unbiased because b does not depend on y_i)."""
    return rewards - baseline


# ------------------------------------------------------------------ representation / continual
def info_nce(za: torch.Tensor, zp: torch.Tensor, tau: float = 0.1, labels: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Dict[str, float]]:
    """InfoNCE with in-batch negatives: anchors za [N,D], positives zp [N,D] (row i of zp is the positive of row i of za).
    If labels [N] are given, off-diagonal j with labels[j] == labels[i] are removed from the denominator (they are not
    negatives). Returns (loss, {"retrieval_acc"})."""
    a, p = F.normalize(za, dim=-1), F.normalize(zp, dim=-1)
    logits = a @ p.t() / tau
    if labels is not None:
        same = labels[:, None] == labels[None, :]
        eye = torch.eye(len(labels), dtype=torch.bool)
        logits = logits.masked_fill(same & ~eye, float("-inf"))
    tgt = torch.arange(len(za))
    loss = F.cross_entropy(logits, tgt)
    return loss, {"retrieval_acc": float((logits.argmax(-1) == tgt).float().mean())}


def ewc_penalty(params: Sequence[torch.Tensor], anchors: Sequence[torch.Tensor], fishers: Sequence[torch.Tensor], lam: float) -> torch.Tensor:
    """lam/2 * sum F (theta - theta*)^2 (diagonal-Fisher Laplace penalty)."""
    tot = torch.zeros(())
    for p, a, f in zip(params, anchors, fishers):
        tot = tot + (f * (p - a) ** 2).sum()
    return 0.5 * lam * tot
