"""Preference optimisation with verifier-built data: DPO / IPO / ORPO / KTO / SimPO (+ SFT-on-chosen baseline).

Data: for each prompt the policy samples n completions at T=1. chosen = a verified-correct sample if one exists, else the
gold answer; rejected = a sampled wrong answer (prompts where every sample is correct are dropped: no preference).
KTO receives the SAME completions but unpaired: desirable = chosen items, undesirable = rejected items, shuffled
independently, so it never sees which pairs belong together (its intended data regime).
Losses and equations: `losses` module docstring.
"""
from __future__ import annotations

import copy
import random
from typing import Dict, List, Sequence, Tuple

import torch

from .. import algos, tasks
from ..tinylm import collate, generate
from . import losses as L
from .core import seq_logps, train_loop

Triple = Tuple[str, str, str]
METHODS = ("sft", "dpo", "ipo", "orpo", "kto", "simpo")
# Defaults: TRL-style values (beta 0.1 for DPO/KTO; tau 0.1 for IPO with sum log-probs; ORPO lambda 0.1 ... raised to 1.0
# here because the tiny model's NLL dominates; SimPO beta 2.0, gamma 0.5).
DEFAULTS: Dict[str, Dict[str, float]] = {"dpo": {"beta": 0.1}, "ipo": {"tau": 0.1}, "orpo": {"lam": 1.0},
                                         "kto": {"beta": 0.1}, "simpo": {"beta": 2.0, "gamma": 0.5}, "sft": {}}


@torch.no_grad()
def build_pairs(model, data: Sequence[Tuple[str, str]], n: int = 4, seed: int = 0, max_new: int = 6) -> List[Triple]:
    gen = torch.Generator().manual_seed(seed)
    comps = generate(model, [p for p, _ in data], max_new, 1.0, n, gen)
    out = []
    for (p, gold), cs in zip(data, comps):
        good = [c for c in cs if tasks.correct(p, c)]
        bad = [c for c in cs if not tasks.correct(p, c) and c.strip()]
        if bad:
            out.append((p, good[0] if good else gold, bad[0]))
    return out


def preference_step(method: str, model, ref, batch: Sequence[Triple], hp: Dict[str, float], kto_batch=None) -> Tuple[torch.Tensor, Dict[str, float]]:
    """One loss evaluation. kto_batch: list of (prompt, completion, desirable) for KTO."""
    if method == "kto":
        items = list(kto_batch)
        ids, m = collate([(p, c) for p, c, _ in items])
        # mismatched pairs (x_i, y_{i+1}) for the KL reference point z0
        mis = [(items[i][0], items[(i + 1) % len(items)][1]) for i in range(len(items))]
        ids_k, m_k = collate(mis)
        pl, _ = seq_logps(model, ids, m)
        with torch.no_grad():
            rl, _ = seq_logps(ref, ids, m)
            z0 = L.kto_reference_point(seq_logps(model, ids_k, m_k)[0], seq_logps(ref, ids_k, m_k)[0])
        des = torch.tensor([d for _, _, d in items])
        return L.kto_loss(pl, rl, des, z0, beta=hp["beta"])
    ids_c, m_c = collate([(p, c) for p, c, _ in batch])
    if method == "sft":
        return algos.sft_loss(model, ids_c, m_c)
    ids_r, m_r = collate([(p, r) for p, _, r in batch])
    pc, nc = seq_logps(model, ids_c, m_c)
    pr, nr = seq_logps(model, ids_r, m_r)
    if method in ("dpo", "ipo"):
        with torch.no_grad():
            rc, rr = seq_logps(ref, ids_c, m_c)[0], seq_logps(ref, ids_r, m_r)[0]
        if method == "dpo":
            loss, marg = L.dpo_loss(pc, pr, rc, rr, hp["beta"])
        else:
            loss, marg = L.ipo_loss(pc, pr, rc, rr, hp["tau"])
        return loss, {"margin": float(marg.mean())}
    if method == "orpo":
        nll = -(pc.sum() / nc.sum())
        return L.orpo_loss(pc / nc, pr / nr, nll, hp["lam"])
    if method == "simpo":
        loss, marg = L.simpo_loss(pc / nc, pr / nr, hp["beta"], hp["gamma"])
        return loss, {"margin": float(marg.mean())}
    raise ValueError(method)


def train_preference(method: str, base, pairs: Sequence[Triple], steps: int, lr: float = 5e-4, bs: int = 32, seed: int = 0,
                     **hp) -> torch.nn.Module:
    """Copy `base`, train it with `method` for `steps` steps of `bs` pairs (KTO: 2*bs unpaired items = same tokens)."""
    h = dict(DEFAULTS[method])
    h.update(hp)
    model, ref = copy.deepcopy(base), copy.deepcopy(base).eval()
    for p in ref.parameters():
        p.requires_grad = False
    pairs = list(pairs)
    rng0 = random.Random(seed)
    des = [(p, c, True) for p, c, _ in pairs]
    und = [(p, r, False) for p, _, r in pairs]
    rng0.shuffle(des)
    rng0.shuffle(und)

    def fn(s):
        rng = random.Random(seed * 7919 + s)
        batch = rng.sample(pairs, min(bs, len(pairs)))
        kb = None
        if method == "kto":
            kb = rng.sample(des, min(bs, len(des))) + rng.sample(und, min(bs, len(und)))
            rng.shuffle(kb)
        return preference_step(method, model, ref, batch, h, kb)
    train_loop(model, fn, steps, lr)
    return model


@torch.no_grad()
def logp_shift(model, base, pairs: Sequence[Triple]) -> Dict[str, float]:
    """Mean change (trained - base) of log pi(chosen) and log pi(rejected): diagnoses likelihood displacement
    (DPO-family losses can lower log pi(chosen) while still widening the margin)."""
    ids_c, m_c = collate([(p, c) for p, c, _ in pairs])
    ids_r, m_r = collate([(p, r) for p, _, r in pairs])
    model.eval(), base.eval()
    dc = (seq_logps(model, ids_c, m_c)[0] - seq_logps(base, ids_c, m_c)[0]).mean()
    dr = (seq_logps(model, ids_r, m_r)[0] - seq_logps(base, ids_r, m_r)[0]).mean()
    return {"dlogp_chosen": float(dc), "dlogp_rejected": float(dr)}
