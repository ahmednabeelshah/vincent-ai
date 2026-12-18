"""Isolated native autoregressive objective for a verified-trace pilot.

The executor must independently admit rows and verify intermediate labels,
split membership, tokenization and exposure. The objective does not admit data
or alter the original optimizer, generation parser, or native default loss.
"""
import math
import torch
from torch.nn import functional as F


def trace_loss(output, labels, answer_mask, trace_mask, *, mode, verified, trace_weight=1., aux_coef=.01):
    logits = output["logits"]
    aux = output["aux_loss"]
    if (mode not in ("final_only","primitive_only","joint") or labels.dtype != torch.long
        or logits.ndim != 3 or labels.shape != logits.shape[:2] or labels.shape[1] < 2
        or any(m.dtype != torch.bool or m.shape != labels.shape for m in (answer_mask,trace_mask))
        or verified.dtype != torch.bool or verified.shape != (labels.shape[0],)
        or not math.isfinite(trace_weight) or trace_weight <= 0 or not math.isfinite(aux_coef)
        or aux_coef < 0 or aux.ndim != 0):
        raise ValueError("trace objective contract")
    if (bool((answer_mask & trace_mask).any()) or bool((answer_mask[:,0] | trace_mask[:,0]).any())
        or bool((trace_mask.any(1) & ~verified).any())):
        raise ValueError("overlap, unshiftable or unverified target")
    targets = labels[answer_mask | trace_mask]
    if not bool(((targets >= 0) & (targets < logits.shape[-1])).all()):
        raise ValueError("invalid label")
    na, nt = int(answer_mask.sum()), int(trace_mask.sum())
    if (mode in ("final_only","joint") and na == 0) or (mode in ("primitive_only","joint") and nt == 0):
        raise ValueError("missing supervised targets")
    z=logits[:,:-1,:].contiguous().view(-1,logits.shape[-1])

    def loss(mask):
        target=labels.masked_fill(~mask,-100)[:,1:].contiguous().view(-1)
        return F.cross_entropy(z,target,ignore_index=-100)

    a = loss(answer_mask) if mode != "primitive_only" else None
    t = loss(trace_mask) if mode != "final_only" else None
    ce = (a if t is None else t if a is None else (a + trace_weight*t)/(1.+trace_weight))
    return dict(loss=ce+aux_coef*aux, answer_ce=a, trace_ce=t,
                answer_labels=na if a is not None else 0,trace_labels=nt if t is not None else 0,
                context_tokens=labels.numel(),mode=mode)
