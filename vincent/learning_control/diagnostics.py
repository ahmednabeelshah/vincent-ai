"""Measurements used to choose repairs: gradient norms per group, family gradient interference, peer ablation, head statistics."""
from __future__ import annotations

import random
from typing import Dict, List, Sequence

import torch

from . import control as C
from . import traces


def _group(name: str) -> str:
    for key, g in (("lm_head", "lm_head"), ("embed", "embed"), ("router", "router"), ("bridge", "bridges"), ("branch_scale", "branch_scale"),
                   ("branch_norm", "branch_norm"), ("attn", "attention"), ("head_bias", "mechanism"), ("head_tie", "mechanism"),
                   ("gain", "mechanism"), ("gates", "mechanism"), ("final_norm", "norms"), ("norm", "norms")):
        if key in name:
            return g
    return "other"


def _batch_grad(model, enc, tasks, rots, params):
    model.zero_grad(set_to_none=True)
    x, y, w, lp = enc.batch(tasks, rots)
    model(x, labels=y)["loss"].backward()
    return torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1) for p in params])


def gradient_report(model, enc, pool: Sequence[Dict], per_family: int = 8, seed: int = 0) -> Dict:
    """Per-group gradient norms on one mixed batch and the cosine matrix between per-family gradients (negative cosine = interference)."""
    model.train()
    rng = random.Random(seed)
    params = [p for p in model.parameters() if p.requires_grad]
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    by_fam = {f: [t for t in pool if t["family"] == f] for f in traces.FAMILIES}
    grads, mixed = {}, []
    for f in traces.FAMILIES:
        if len(by_fam[f]) < per_family:
            continue
        ts = rng.sample(by_fam[f], per_family)
        grads[f] = _batch_grad(model, enc, ts, [0] * per_family, params)
        mixed += ts
    model.zero_grad(set_to_none=True)
    x, y, _, _ = enc.batch(mixed, [rng.randrange(4) for _ in mixed])
    model(x, labels=y)["loss"].backward()
    groups: Dict[str, float] = {}
    for n, p in zip(names, params):
        if p.grad is not None:
            groups[_group(n)] = groups.get(_group(n), 0.0) + float(p.grad.pow(2).sum())
    groups = {k: round(v ** 0.5, 4) for k, v in sorted(groups.items())}
    fams = list(grads)
    cos = {}
    for i, a in enumerate(fams):
        for b in fams[i + 1:]:
            cos[f"{a}|{b}"] = round(float(torch.nn.functional.cosine_similarity(grads[a], grads[b], dim=0)), 4)
    vals = list(cos.values())
    model.zero_grad(set_to_none=True)
    return {"grad_norm_by_group": groups, "family_grad_cosine": cos,
            "mean_family_cosine": round(sum(vals) / max(1, len(vals)), 4),
            "frac_conflicting_pairs": round(sum(v < 0 for v in vals) / max(1, len(vals)), 4)}


@torch.no_grad()
def peer_ablation(model, enc, pool: Sequence[Dict], n: int = 32, seed: int = 0) -> Dict:
    """Mean response CE change when each peer is removed from the forward pass (positive = the peer helps)."""
    model.eval()
    ts = random.Random(seed).sample(list(pool), min(n, len(pool)))
    x, y, _, _ = enc.batch(ts, [0] * len(ts))
    base = float(model(x, labels=y)["ce_loss"])
    out = {}
    layer_peers = [(i, r) for i, layer in enumerate(model.base.layers) for r in layer.peer_ids]
    for i, repo in layer_peers:
        delta = float(model(x, labels=y, omit_peer=repo)["ce_loss"]) - base
        out[repo] = round(delta, 4)
    return {"ce": round(base, 4), "omit_delta": out, "mean_omit_delta": round(sum(out.values()) / max(1, len(out)), 4)}


@torch.no_grad()
def head_stats(model) -> Dict:
    b = model.base
    e, h = b.embed.weight, b.lm_head.weight
    cos = torch.nn.functional.cosine_similarity(e, h, dim=-1)
    rep = {"embed_std": round(float(e.std()), 4), "head_std": round(float(h.std()), 4), "mean_cos_embed_head": round(float(cos.mean()), 4)}
    for name in ("embed_gain", "head_tie"):
        p = getattr(model, name, None)
        if p is not None:
            rep[name] = round(float(p), 4)
    if getattr(model, "attn_gain", None) is not None:
        rep["attn_gain"] = [round(float(v), 4) for v in model.attn_gain]
        rep["peer_gain"] = [round(float(v), 4) for v in model.peer_gain]
    return rep
