"""Bridge-folding gate on the actual trainable 1.02B model.

Exactness: dense vs folded forward loss/logits + EVERY parameter gradient
(including promoted trainable peer weights) relative L2 <= 1e-4.
Speed: folded fwd+bwd+unfold must be >= 2x dense on the same row, else
folding is NOT enabled this cycle (fallback = dense, quality unchanged).
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Sequence

import torch


def _fwd_bwd(model, row: Sequence[int]):
    model.zero_grad(set_to_none=True)
    x = torch.tensor([list(row)], dtype=torch.long)
    out = model(x, labels=x)
    out["loss"].backward()
    grads = {n: (None if p.grad is None else p.grad.detach().clone())
             for n, p in model.named_parameters()}
    return float(out["loss"].detach()), out["logits"].detach().clone(), grads


def run_folding_gate(model, row: Sequence[int], *, min_speedup: float = 2.0,
                     max_rel_l2: float = 1e-4) -> Dict[str, Any]:
    from vincent.neural_fusion.bridge_fold import BridgeFolder

    model.train()
    t0 = time.perf_counter()
    loss_d, logits_d, grads_d = _fwd_bwd(model, row)
    dense_s = time.perf_counter() - t0

    folder = BridgeFolder(model)
    try:
        t0 = time.perf_counter()
        loss_f, logits_f, _ = _fwd_bwd(model, row)
        folder.unfold()  # bridge + trainable-peer gradients land on parameters
        folded_s = time.perf_counter() - t0
        grads_f = {n: (None if p.grad is None else p.grad.detach().clone())
                   for n, p in model.named_parameters()}
    except Exception as exc:
        folder.close()
        model.zero_grad(set_to_none=True)
        return {"enabled": False, "reason": f"gate_error:{type(exc).__name__}:{exc}",
                "dense_seconds": round(dense_s, 3)}

    worst = 0.0
    worst_name = None
    missing_grad: List[str] = []
    for n, g in grads_d.items():
        h = grads_f.get(n)
        if (g is None) != (h is None):
            missing_grad.append(n)
            continue
        if g is None:
            continue
        denom = float(g.norm()) or 1.0
        rel = float((g - h).norm()) / denom
        if rel > worst:
            worst, worst_name = rel, n
    logits_rel = float((logits_d - logits_f).norm()) / (float(logits_d.norm()) or 1.0)
    speedup = dense_s / folded_s if folded_s > 0 else 0.0
    exact = (not missing_grad) and worst <= max_rel_l2 and logits_rel <= max_rel_l2
    enabled = bool(exact and speedup >= min_speedup)
    if not enabled:
        folder.close()
    model.zero_grad(set_to_none=True)
    return {
        "enabled": enabled,
        "exact": bool(exact),
        "reason": "pass" if enabled else ("exactness_fail" if not exact else "speed_fail"),
        "entries_folded": len(folder.entries),
        "worst_grad_rel_l2": worst,
        "worst_grad_tensor": worst_name,
        "logits_rel_l2": logits_rel,
        "loss_dense": loss_d,
        "loss_folded": loss_f,
        "missing_grad_tensors": missing_grad[:10],
        "dense_seconds": round(dense_s, 3),
        "folded_seconds": round(folded_s, 3),
        "speedup": round(speedup, 3),
        "min_speedup_required": min_speedup,
        "folder": folder if enabled else None,
    }
