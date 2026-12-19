"""Strict same-lineage tensor fusion primitive. No model routing.

Not a heterogeneous checkpoint merger or a pretrained language model.
The caller must independently verify common ancestry, parameter semantics,
tokenizer identity, config and license before invoking this primitive.
"""
import math

def fuse_tensor(tensors, coefficients):
    import torch
    tensors = list(tensors)
    coefficients = list(coefficients)
    if len(tensors) < 2 or len(tensors) != len(coefficients):
        raise ValueError("At least two tensors and matching coefficients required")
    if any(not math.isfinite(w) or w <= 0 for w in coefficients):
        raise ValueError("Positive finite contribution required from every source")
    first = tensors[0]
    if any(t.shape != first.shape or t.dtype != first.dtype or t.device != first.device
           for t in tensors):
        raise ValueError("Incompatible tensor metadata")
    if not first.is_floating_point():
        if not all(torch.equal(first, t) for t in tensors[1:]):
            raise ValueError("Nonfloating state differs")
        return first.detach().clone()
    if any(not torch.isfinite(t).all().item() for t in tensors):
        raise ValueError("Nonfinite source")
    total = sum(coefficients)
    if not math.isfinite(total):
        raise ValueError("Coefficient overflow")
    dtype = torch.float64 if first.dtype == torch.float64 else torch.float32
    with torch.no_grad():
        result = torch.zeros_like(first, dtype=dtype)
        for t, w in zip(tensors, coefficients):
            result.add_(t.detach().to(dtype), alpha=w / total)
        result = result.to(first.dtype)
        if not torch.isfinite(result).all().item():
            raise ValueError("Nonfinite fused tensor")
    return result

def fuse_state_dicts(states, coefficients, *, verified_lineage=False):
    """Small-model reference implementation; never infer compatibility from shape alone."""
    if verified_lineage is not True:
        raise ValueError("Independent common-lineage verification required")
    states = list(states)
    coefficients = list(coefficients)
    if len(states) < 2 or len(states) != len(coefficients):
        raise ValueError("At least two sources required")
    if not states[0] or any(set(s) != set(states[0]) for s in states):
        raise ValueError("State dict keys differ or empty")
    return {key: fuse_tensor([s[key] for s in states], coefficients) for key in states[0]}
