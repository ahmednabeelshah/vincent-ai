"""On-policy RL with a verifiable reward (RLVR: r = 1 if tasks.correct else 0) and four advantage estimators sharing ONE
loop, so the comparison isolates the estimator:

  ppo        learned value head V(s_t) on the policy trunk, token-level GAE(gamma=1, lambda), whitened advantages,
             clipped surrogate + clipped value loss (vf_coef), one completion per prompt
  grpo       group z-score advantage over G completions per prompt (algos.group_advantages "grpo")
  rloo       leave-one-out mean baseline over the group (algos.group_advantages "rloo")
  reinforce  EMA baseline b <- 0.9 b + 0.1 mean(r)

Equal compute: every method samples the same number of completions per iteration (PPO: P*G distinct prompts x 1;
group methods: P prompts x G) and takes the same number (`epochs`) of full-batch clipped-surrogate steps on them.
No KL penalty (beta = 0) for every method; equations in `losses`.
"""
from __future__ import annotations

import copy
import random
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch

from .. import tasks
from ..tinylm import collate, generate
from . import losses as L
from .core import ValueHead, forward_with_hidden

METHODS = ("ppo", "grpo", "rloo", "reinforce")


def token_logp_and_values(model, ids, vhead=None):
    logits, h = forward_with_hidden(model, ids)
    lp = torch.log_softmax(logits[:, :-1].float(), -1).gather(-1, ids[:, 1:, None]).squeeze(-1)
    v = vhead(h[:, :-1]) if vhead is not None else None
    return lp, v


def terminal_rewards(R: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """Place the sequence reward on the last action token of each row ([B] -> [B,T])."""
    last = (m * torch.arange(m.shape[1])).argmax(-1)
    r = torch.zeros_like(m)
    r[torch.arange(len(R)), last] = R
    return r


def train_rl(method: str, base, train: Sequence[Tuple[str, str]], iters: int, P: int = 8, G: int = 8, epochs: int = 2,
             lr: float = 5e-4, clip: float = 0.2, lam: float = 0.95, vf_coef: float = 0.5, seed: int = 0,
             max_new: int = 6, reward_fn: Optional[Callable[[str, str], float]] = None) -> Tuple[torch.nn.Module, List[Dict[str, float]]]:
    model = copy.deepcopy(base)
    torch.manual_seed(seed)
    vhead = ValueHead(model.c.d) if method == "ppo" else None
    params = list(model.parameters()) + (list(vhead.parameters()) if vhead else [])
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    gen = torch.Generator().manual_seed(seed)
    prompts_all = [p for p, _ in train]
    ema, log = None, []
    for it in range(iters):
        rng = random.Random(seed * 104729 + it)
        if method == "ppo":
            prompts, n = rng.sample(prompts_all, P * G), 1
        else:
            prompts, n = rng.sample(prompts_all, P), G
        comps = generate(model, prompts, max_new, 1.0, n, gen)
        pairs = [(p, c) for p, cs in zip(prompts, comps) for c in cs]
        rf = reward_fn or (lambda p, c: float(tasks.correct(p, c)))      # RLVR: exact verifier
        R = torch.tensor([float(rf(p, c)) for p, c in pairs])
        ids, mask = collate(pairs)
        m = mask[:, 1:]
        with torch.no_grad():
            old_lp, old_v = token_logp_and_values(model, ids, vhead)
        if method == "ppo":
            adv, ret = L.gae(terminal_rewards(R, m), old_v * m, m, 1.0, lam)
            adv = L.whiten(adv, m)
        elif method in ("grpo", "rloo"):
            adv = L.group_advantages(R.view(P, G), method).reshape(-1, 1) * m
        elif method == "reinforce":
            b = float(R.mean()) if ema is None else ema
            adv = L.reinforce_advantages(R, b)[:, None] * m
            ema = float(R.mean()) if ema is None else 0.9 * ema + 0.1 * float(R.mean())
        else:
            raise ValueError(method)
        for _ in range(epochs):
            lp, v = token_logp_and_values(model, ids, vhead)
            loss, met = L.ppo_policy_loss(lp, old_lp, adv, m, clip)
            if method == "ppo":
                vl = L.ppo_value_loss(v, old_v, ret, m, clip)
                loss = loss + vf_coef * vl
                met["value_loss"] = float(vl.detach())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        log.append({"reward": float(R.mean()), **met})
    return model, log
