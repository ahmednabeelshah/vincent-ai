"""Shared plumbing for the lab: a minimal deterministic training loop, sequence log-probs (sum and per-token average),
hidden-state access for value heads, and verifier-based evaluation (accuracy + calibration of the greedy answer)."""
from __future__ import annotations

import random
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from .. import algos, tasks
from ..tinylm import TinyConfig, TinyLM, collate, generate
from .stats import ece

# The lab's default model: 81k params, ~13 ms per 64-example SFT step on one CPU thread.
SMALL = dict(d=64, layers=2, heads=4, ff=128, max_len=24)


def fresh(seed: int, **kw) -> TinyLM:
    cfg = dict(SMALL)
    cfg.update(kw)
    return TinyLM(TinyConfig(**cfg), seed=seed)


def train_loop(model: nn.Module, loss_fn: Callable[[int], Tuple[torch.Tensor, Dict[str, float]]], steps: int, lr: float,
               params: Optional[Sequence[torch.nn.Parameter]] = None, warmup: int = 10, clip: float = 1.0) -> List[Dict[str, float]]:
    """AdamW, linear warmup then constant LR, global-norm clipping. loss_fn(step) -> (loss, metrics). Returns metrics log."""
    ps = list(params) if params is not None else [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(ps, lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    log = []
    model.train()
    for s in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr * min(1.0, (s + 1) / max(1, warmup))
        loss, m = loss_fn(s)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ps, clip)
        opt.step()
        log.append({"loss": float(loss.detach()), **m})
    return log


def sft_on(model: nn.Module, data: Sequence[Tuple[str, str]], steps: int, lr: float = 3e-3, bs: int = 64, seed: int = 0,
           params=None) -> List[Dict[str, float]]:
    """Plain SFT with deterministic per-step batches (rng seeded by (seed, step))."""
    data = list(data)

    def fn(s):
        rng = random.Random(seed * 1_000_003 + s)
        return algos.sft_loss(model, *collate(rng.sample(data, min(bs, len(data)))))
    return train_loop(model, fn, steps, lr, params)


def seq_logps(model: nn.Module, ids: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """(sum log-prob over completion tokens [B], number of completion tokens [B]) — average = sum / n."""
    logits = model(ids)[:, :-1]
    lp = torch.log_softmax(logits.float(), -1).gather(-1, ids[:, 1:, None]).squeeze(-1)
    m = mask[:, 1:]
    return (lp * m).sum(-1), m.sum(-1).clamp_min(1)


def forward_with_hidden(model: TinyLM, ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """(logits [B,T,V], final-norm hidden states [B,T,D]) from one forward pass (hook on TinyLM.nf).
    For HF models the equivalent is model(ids, output_hidden_states=True).hidden_states[-1]."""
    store = {}
    h = model.nf.register_forward_hook(lambda mod, i, o: store.__setitem__("h", o))
    try:
        logits = model(ids)
    finally:
        h.remove()
    return logits, store["h"]


class ValueHead(nn.Module):
    """V(s_t) = w2 . tanh(W1 h_t) on the policy's hidden state h_t (shared trunk, as in TRL's AutoModelForCausalLMWithValueHead).
    The last layer is zero-initialised so V starts at 0 and early advantages equal Monte-Carlo returns."""

    def __init__(self, d: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.net[2].weight)
        nn.init.zeros_(self.net[2].bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h).squeeze(-1)


@torch.no_grad()
def evaluate(model: nn.Module, data: Sequence[Tuple[str, str]], max_new: int = 6) -> Dict[str, float]:
    """Greedy exact-match accuracy (tasks.correct) and ECE of confidence = p(greedy answer incl. EOS | prompt)."""
    prompts = [p for p, _ in data]
    outs = [o[0] for o in generate(model, prompts, max_new, 0.0, 1)]
    ok = [tasks.correct(p, o) for p, o in zip(prompts, outs)]
    was = model.training
    model.eval()
    ids, mask = collate(list(zip(prompts, outs)))
    s, _ = seq_logps(model, ids, mask)
    model.train(was)
    conf = torch.exp(s).tolist()
    return {"acc": sum(ok) / max(1, len(ok)), "ece": ece(conf, ok)}


def snapshot(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in model.state_dict().items()}
