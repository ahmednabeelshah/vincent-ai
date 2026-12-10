"""Gradient/loss equivalence measurement between two training configurations (G11).

A *run* is a callable ``run(batch) -> (loss: float, grads: {name: tensor})`` that executes
one forward/backward of the configuration under test on a fixed batch and seed. We compare:

  reference vs candidate   the decision being validated (e.g. a placement change)
  reference vs reference   the run-to-run control (nondeterminism floor)

Criterion (identical to the Qwen readiness rule; never relaxed):
  bound = 1e-3 if control == 0 else max(1e-3, 4 * control)
  pass  = rel_l2(candidate) <= bound and |loss_ref - loss_cand| <= 1e-4
A widened bound (control > 0 and 4 * control > 1e-3) is accepted only together with a
noise-floor measurement showing the floor is at least as large as the control
(``noise_floor_run``), so a noisy control cannot silently widen the tolerance.

The result stores per-tensor squared-difference and squared-reference sums, so a verifier
can recompute the aggregate rel_l2 and the bound from the evidence itself.
"""
from __future__ import annotations

import hashlib
import math
from typing import Callable, Dict, Optional, Tuple

import torch

from vincent.gptoss.profiles import CANONICAL_THRESHOLDS

Run = Callable[[Dict[str, torch.Tensor]], Tuple[float, Dict[str, torch.Tensor]]]


def _compare(ref: Dict[str, torch.Tensor], cand: Dict[str, torch.Tensor]) -> Dict:
    if set(ref) != set(cand):
        raise ValueError(f"gradient sets differ: {sorted(set(ref) ^ set(cand))[:5]}")
    per = {}
    num = den = 0.0
    bitwise = zero_ref = nonzero_bitwise = 0
    for n in sorted(ref):
        a, b = ref[n].detach().double(), cand[n].detach().double()
        if a.shape != b.shape:
            raise ValueError(f"{n}: shape {tuple(a.shape)} vs {tuple(b.shape)}")
        d2, r2 = float(((a - b) ** 2).sum()), float((a ** 2).sum())
        eq = bool(torch.equal(ref[n], cand[n]))
        per[n] = {"diff_sq": d2, "ref_sq": r2, "bitwise": eq}
        num += d2
        den += r2
        bitwise += eq
        zero_ref += r2 == 0.0
        nonzero_bitwise += eq and r2 > 0
    return {"rel_l2": math.sqrt(num / den) if den > 0 else (0.0 if num == 0 else float("inf")),
            "per_tensor": per, "tensors": len(per), "bitwise_equal": bitwise,
            "zero_reference_tensors": zero_ref, "nonzero_bitwise_equal": nonzero_bitwise}


def bound_for(control: float, thresholds: Dict = CANONICAL_THRESHOLDS) -> Tuple[float, str]:
    base = thresholds["max_relative_l2"]
    if control == 0.0:
        return base, "absolute"
    widened = thresholds["control_multiplier"] * control
    return (widened, "control_multiplier") if widened > base else (base, "absolute")


def measure(reference: Run, candidate: Run, batch: Dict[str, torch.Tensor], *,
            noise_floor_run: Optional[Callable[[], float]] = None, label: str = "") -> Dict:
    l_ref, g_ref = reference(batch)
    l_ctl, g_ctl = reference(batch)
    l_cand, g_cand = candidate(batch)
    control = _compare(g_ref, g_ctl)
    cand = _compare(g_ref, g_cand)
    bound, source = bound_for(control["rel_l2"])
    noise = None
    problems = []
    if source == "control_multiplier":
        if noise_floor_run is None:
            problems.append("bound widened by a nonzero control but no noise-floor measurement supplied")
        else:
            noise = float(noise_floor_run())
            if noise < control["rel_l2"]:
                problems.append(f"control {control['rel_l2']:.3e} exceeds measured noise floor {noise:.3e}")
    loss_diff = abs(float(l_ref) - float(l_cand))
    if cand["rel_l2"] > bound:
        problems.append(f"gradient rel L2 {cand['rel_l2']:.3e} > bound {bound:.3e}")
    if loss_diff > CANONICAL_THRESHOLDS["max_loss_abs_diff"]:
        problems.append(f"loss diff {loss_diff:.3e} > {CANONICAL_THRESHOLDS['max_loss_abs_diff']}")
    tokens = batch["input_ids"]
    return {"label": label, "passed": not problems, "problems": problems,
            "rel_l2": cand["rel_l2"], "control_rel_l2": control["rel_l2"], "bound": bound, "bound_source": source,
            "noise_floor": noise, "loss_ref": float(l_ref), "loss_control": float(l_ctl), "loss_cand": float(l_cand),
            "loss_abs_diff": loss_diff, "candidate": cand, "control": {k: v for k, v in control.items() if k != "per_tensor"},
            "thresholds": dict(CANONICAL_THRESHOLDS),
            "batch": {"shape": list(tokens.shape), "sha256": hashlib.sha256(tokens.cpu().numpy().tobytes()).hexdigest(),
                      "supervised_tokens": int((batch["labels"] != -100).sum()) if "labels" in batch else None}}


def recompute(evidence: Dict) -> Dict:
    """Recompute aggregate rel_l2 and bound from stored per-tensor sums (fabrication check)."""
    per = evidence["candidate"]["per_tensor"]
    num = sum(v["diff_sq"] for v in per.values())
    den = sum(v["ref_sq"] for v in per.values())
    rel = math.sqrt(num / den) if den > 0 else (0.0 if num == 0 else float("inf"))
    bound, source = bound_for(evidence["control_rel_l2"])
    return {"rel_l2": rel, "bound": bound, "bound_source": source,
            "bitwise_equal": sum(1 for v in per.values() if v["bitwise"]),
            "passes": rel <= bound and evidence["loss_abs_diff"] <= CANONICAL_THRESHOLDS["max_loss_abs_diff"]}


def model_run(model, loss_fn) -> Run:
    """Run factory: zero grads, forward/backward ``loss_fn(model, batch)``, return trainable grads."""
    def run(batch):
        model.zero_grad(set_to_none=True)
        torch.manual_seed(0)
        loss = loss_fn(model, batch)
        loss.backward()
        grads = {n: p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p)
                 for n, p in model.named_parameters() if p.requires_grad}
        return float(loss.detach()), grads
    return run
