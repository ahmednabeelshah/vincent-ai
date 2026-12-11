"""Expert-routing diagnostics for GPT-OSS MoE layers (G07).

``RouterRecorder`` hooks every ``mlp.router`` and keeps router logits for the tokens
that matter (assistant/supervised tokens when a mask is supplied). From those it
computes, per layer:

  load            fraction of top-k assignments per expert (sums to 1)
  importance      mean full-softmax probability per expert
  entropy         mean per-token entropy of the full router softmax (nats) and normalized by log E
  load_cv         coefficient of variation of load (0 = perfectly balanced)
  dead_experts    experts with load < dead_fraction / E
  top_share       largest single-expert load
  aux_loss        Switch-style balancing loss, identical to transformers' load_balancing_loss_func
  collapse        flagged when normalized entropy < entropy_floor, top_share > top_share_ceiling,
                  or dead experts exceed max_dead_fraction

``routing_drift`` compares two runs on identical inputs (e.g. base vs adapted):
per-layer Jensen-Shannon divergence of load and the mean top-k set overlap per token.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional

import torch
from torch.nn import functional as F


@dataclass
class CollapseThresholds:
    entropy_floor: float = 0.35        # normalized full-softmax entropy
    top_share_ceiling: float = 0.5     # one expert taking > half of all assignments
    dead_fraction: float = 0.05        # an expert is dead below 5% of uniform load
    max_dead_fraction: float = 0.25    # more than a quarter of experts dead

    def to_json(self):
        return asdict(self)


class RouterRecorder:
    def __init__(self, model, top_k: Optional[int] = None):
        self.model = model
        self.top_k = top_k or model.config.num_experts_per_tok
        self.num_experts = model.config.num_local_experts
        self.logits: Dict[int, List[torch.Tensor]] = {}
        self._handles = []
        self._mask: Optional[torch.Tensor] = None

    def __enter__(self):
        for i, layer in enumerate(self.model.model.layers):
            self._handles.append(layer.mlp.router.register_forward_hook(self._hook(i)))
        return self

    def __exit__(self, *exc):
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def set_token_mask(self, mask: Optional[torch.Tensor]):
        """Boolean [batch, seq] (flattened in the router's token order) selecting tokens to record."""
        self._mask = None if mask is None else mask.reshape(-1).bool()

    def _hook(self, i):
        def fn(mod, inp, out):
            logits = out[0] if isinstance(out, tuple) else out
            lg = logits.detach().float()
            if self._mask is not None and self._mask.numel() == lg.shape[0]:
                lg = lg[self._mask.to(lg.device)]
            self.logits.setdefault(i, []).append(lg.cpu())
        return fn

    def layer_logits(self) -> Dict[int, torch.Tensor]:
        return {i: torch.cat(v, 0) for i, v in self.logits.items() if v}


def layer_stats(logits: torch.Tensor, top_k: int, thr: CollapseThresholds = CollapseThresholds()) -> Dict:
    T, E = logits.shape
    probs = F.softmax(logits, dim=-1)
    top = torch.topk(logits, top_k, dim=-1).indices
    counts = torch.bincount(top.reshape(-1), minlength=E).float()
    load = counts / counts.sum().clamp_min(1)
    importance = probs.mean(0)
    ent = -(probs * probs.clamp_min(1e-30).log()).sum(-1).mean()
    norm_ent = float(ent / math.log(E))
    # transformers load_balancing_loss_func: E * sum_e (mean top-k one-hot per slot) * (mean routing prob)
    tokens_per_expert = F.one_hot(top, E).float().mean(0)          # [k, E]
    aux = float(E * (tokens_per_expert * importance.unsqueeze(0)).sum())
    dead = (load < thr.dead_fraction / E).nonzero().reshape(-1).tolist()
    top_share = float(load.max())
    cv = float(load.std(unbiased=False) / load.mean().clamp_min(1e-30))
    reasons = []
    if norm_ent < thr.entropy_floor:
        reasons.append(f"normalized entropy {norm_ent:.3f} < {thr.entropy_floor}")
    if top_share > thr.top_share_ceiling:
        reasons.append(f"top expert share {top_share:.3f} > {thr.top_share_ceiling}")
    if len(dead) / E > thr.max_dead_fraction:
        reasons.append(f"{len(dead)}/{E} dead experts")
    return {"tokens": T, "load": load.tolist(), "importance": importance.tolist(), "entropy": float(ent),
            "normalized_entropy": norm_ent, "load_cv": cv, "dead_experts": dead, "top_share": top_share,
            "aux_loss": aux, "collapse": bool(reasons), "collapse_reasons": reasons}


def summarize(layer_logits: Dict[int, torch.Tensor], top_k: int, thr: CollapseThresholds = CollapseThresholds()) -> Dict:
    layers = {i: layer_stats(lg, top_k, thr) for i, lg in sorted(layer_logits.items())}
    collapsed = [i for i, s in layers.items() if s["collapse"]]
    return {"layers": layers, "collapsed_layers": collapsed, "any_collapse": bool(collapsed),
            "mean_aux_loss": sum(s["aux_loss"] for s in layers.values()) / max(len(layers), 1),
            "mean_normalized_entropy": sum(s["normalized_entropy"] for s in layers.values()) / max(len(layers), 1),
            "thresholds": thr.to_json(), "top_k": top_k}


def _js(p: torch.Tensor, q: torch.Tensor) -> float:
    m = 0.5 * (p + q)
    def kl(a, b):
        a, b = a.clamp_min(1e-30), b.clamp_min(1e-30)
        return float((a * (a / b).log()).sum())
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def routing_drift(base: Dict[int, torch.Tensor], other: Dict[int, torch.Tensor], top_k: int) -> Dict:
    out = {}
    for i in sorted(set(base) & set(other)):
        a, b = base[i], other[i]
        if a.shape != b.shape:
            raise ValueError(f"layer {i}: drift needs identical tokens ({tuple(a.shape)} vs {tuple(b.shape)})")
        E = a.shape[1]
        ta, tb = torch.topk(a, top_k, -1).indices, torch.topk(b, top_k, -1).indices
        la = torch.bincount(ta.reshape(-1), minlength=E).float(); la /= la.sum()
        lb = torch.bincount(tb.reshape(-1), minlength=E).float(); lb /= lb.sum()
        overlap = (F.one_hot(ta, E).sum(1).clamp(max=1) * F.one_hot(tb, E).sum(1).clamp(max=1)).sum(-1).float() / top_k
        out[i] = {"load_js": _js(la, lb), "topk_overlap": float(overlap.mean()),
                  "tokens_with_changed_routing": float((overlap < 1).float().mean())}
    return {"layers": out,
            "mean_topk_overlap": sum(v["topk_overlap"] for v in out.values()) / max(len(out), 1),
            "max_load_js": max((v["load_js"] for v in out.values()), default=0.0)}


@torch.no_grad()
def diagnose(model, batches, top_k: Optional[int] = None, thr: CollapseThresholds = CollapseThresholds()) -> Dict:
    """Run batches ({input_ids, attention_mask?, loss_mask?}) and summarize routing on masked tokens."""
    rec = RouterRecorder(model, top_k)
    with rec:
        for b in batches:
            rec.set_token_mask(b.get("loss_mask"))
            model(input_ids=b["input_ids"], attention_mask=b.get("attention_mask"))
    lg = rec.layer_logits()
    return {"summary": summarize(lg, rec.top_k, thr), "logits": lg}


class RoutingReplay:
    """Record every router call's top-k expert choice, or replay a recording.

    Replay keeps the layer's own router logits; its routing weights become the softmax of those logits at the
    recorded experts (the same formula transformers uses at its own choice). Two BF16 runs of slightly different
    but equivalent models can pick different experts for a token at a near-tie, a discrete jump unrelated to
    the difference being measured; replay removes that while every other computation stays the model's own.
    Calls are matched in order (layer by layer, batch by batch) and their shapes are checked."""

    def __init__(self, model, recording: Optional[List[tuple]] = None):
        self.model = model
        self.replay = recording
        self.recording: List[tuple] = []
        self.disagreements = 0
        self.decisions = 0
        self._pos = 0
        self._handles = []

    def __enter__(self):
        for i, layer in enumerate(self.model.model.layers):
            self._handles.append(layer.mlp.router.register_forward_hook(self._hook(i)))
        return self

    def __exit__(self, *exc):
        for h in self._handles:
            h.remove()
        self._handles.clear()
        if exc[0] is None and self.replay is not None and self._pos != len(self.replay):
            raise RuntimeError(f"routing replay used {self._pos} of {len(self.replay)} recorded calls")

    def _hook(self, i):
        def fn(mod, inp, out):
            logits, scores, idx = out
            self.decisions += idx.shape[0]
            if self.replay is None:
                self.recording.append((i, idx.detach().clone()))
                return None
            if self._pos >= len(self.replay):
                raise RuntimeError("routing replay: more router calls than recorded")
            layer, rec = self.replay[self._pos]
            self._pos += 1
            if layer != i or rec.shape != idx.shape:
                raise RuntimeError(f"routing replay mismatch at call {self._pos - 1}: layer {i} vs {layer}, "
                                   f"{tuple(idx.shape)} vs {tuple(rec.shape)}")
            rec = rec.to(idx.device)
            self.disagreements += int((rec.sort(-1).values != idx.sort(-1).values).any(-1).sum())
            new_scores = torch.softmax(logits.gather(-1, rec), dim=1, dtype=logits.dtype)
            return logits, new_scores, rec
        return fn


def routing_flips(a: List[tuple], b: List[tuple]) -> Dict[str, int]:
    """Token-layer routing decisions whose expert sets differ between two recordings of the same inputs."""
    if len(a) != len(b):
        raise ValueError("recordings differ in length")
    flips = total = 0
    for (la, ia), (lb, ib) in zip(a, b):
        if la != lb or ia.shape != ib.shape:
            raise ValueError("recordings do not align")
        total += ia.shape[0]
        flips += int((ia.sort(-1).values != ib.sort(-1).values).any(-1).sum())
    return {"flips": flips, "decisions": total}

