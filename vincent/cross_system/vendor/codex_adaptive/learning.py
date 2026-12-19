# Vendored actual implementation. Source: vincent/research/codex_adaptive/learning.py @ research/codex-adaptive-neural-intelligence (e15b41879a89d73a1938bf409f67b4f3b696b835).
# Original SHA-256: 415355db5a93be8d50f2b2c0b2664aa7a5644bc170d693729c02983a549787a8. Import rewrites: none.
"""Opt-in learning primitives for existing trainers, not a second trainer.

The conservative intervention protects a verified retention gradient from a
conflicting acquisition gradient on explicitly selected parameter groups. It
is directional (unlike symmetric PCGrad), does not flatten the whole model,
and never constructs an optimizer or owns a checkpoint.

Raw-gradient agreement is NOT a guarantee about AdamW's preconditioned
updates or post-training retention. Only a matched-compute candidate evaluation
with independent exact answers can establish a gain.
"""
from __future__ import annotations

import math
from contextlib import contextmanager
from typing import Iterable, Mapping, Optional

import torch
from torch import nn
from torch.nn import functional as F

Gradients = Mapping[str, Optional[torch.Tensor]]


def _float_tensor(t: torch.Tensor, label: str) -> None:
    if not isinstance(t, torch.Tensor) or not t.is_floating_point() or t.layout != torch.strided:
        raise ValueError(f"{label} must be a dense floating point tensor")


def _chunks(t: torch.Tensor, chunk_elements: int):
    # Require contiguity instead of silently allocating an entire copy of a bank.
    if not t.is_contiguous():
        raise ValueError("gradient tensors must be contiguous")
    yield from t.detach().view(-1).split(chunk_elements)


def _compatible(a: torch.Tensor, b: torch.Tensor) -> None:
    if a.shape != b.shape or a.device != b.device or a.dtype != b.dtype:
        raise ValueError("gradient shape, dtype or device mismatch")


@torch.no_grad()
def project_retention_gradients(
    primary: Gradients,
    retention: Gradients,
    groups: Mapping[str, str],
    *,
    enabled: bool = False,
    min_cosine: float = 0.0,
    chunk_elements: int = 65_536,
) -> tuple[dict[str, Optional[torch.Tensor]], dict]:
    """Measure, optionally remove conflicting components on shared support.

    For every group use the actual jointly observed gradients g, r. If
    cos(g,r) < min_cosine (nonpositive) and r != 0, return
    g' = g - (g.r / ||r||²) r on this support. Do not introduce a new
    gradient for a parameter unused in the acquisition graph. The remaining
    primary gradients are unchanged. Separate retention replay can still be
    handled by the caller's existing verified-batch training path.

    The disabled result is the same input tensor objects, with no mutation
    or optimizer operations. Report directional conflict/norms before and
    after projection. No raw gradients leave the process.
    """
    if primary.keys() != retention.keys() or primary.keys() != groups.keys():
        raise ValueError("primary, retention and groups must cover identical names")
    if not -1.0 <= min_cosine <= 0.0 or not math.isfinite(min_cosine):
        raise ValueError("min_cosine must be finite and in [-1, 0]")
    if isinstance(chunk_elements, bool) or not isinstance(chunk_elements, int) or chunk_elements <= 0:
        raise ValueError("invalid chunk_elements")
    if any(not isinstance(g, str) or not g for g in groups.values()):
        raise ValueError("group labels must be nonempty strings")

    result = dict(primary)
    stats: dict[str, dict] = {}
    for name, g in primary.items():
        r = retention[name]
        s = stats.setdefault(groups[name], dict(
            tensors=0, primary_elements=0, retention_elements=0,
            shared_elements=0, primary_squared=0.0, retention_squared=0.0,
            primary_shared_squared=0.0, retention_shared_squared=0.0, dot=0.0,
            projected=False,
        ))
        s["tensors"] += 1
        for value, side in ((g, "primary"), (r, "retention")):
            if value is not None:
                _float_tensor(value, side)
                s[f"{side}_elements"] += value.numel()
                for x in _chunks(value, chunk_elements):
                    if not bool(torch.isfinite(x).all()):
                        raise ValueError("nonfinite gradient")
                    s[f"{side}_squared"] += float(x.double().square().sum())
        if g is None or r is None:
            continue
        _compatible(g, r)
        s["shared_elements"] += g.numel()
        for a, b in zip(_chunks(g, chunk_elements), _chunks(r, chunk_elements)):
            a, b = a.double(), b.double()
            s["primary_shared_squared"] += float(a.square().sum())
            s["retention_shared_squared"] += float(b.square().sum())
            s["dot"] += float((a * b).sum())

    coefficients: dict[str, float] = {}
    for group, s in stats.items():
        denom = math.sqrt(s["primary_shared_squared"]) * math.sqrt(s["retention_shared_squared"])
        cos = s["dot"] / denom if denom else None
        if cos is not None:
            cos = min(1.0, max(-1.0, cos))
        s["cosine"] = cos
        s["conflict"] = cos is not None and cos < 0.0
        if enabled and cos is not None and cos < min_cosine:
            coefficients[group] = -s["dot"] / s["retention_shared_squared"]
            s["projected"] = True
        s["dot_after"] = s["dot"]
        s["primary_norm"] = math.sqrt(s["primary_squared"])
        s["retention_norm"] = math.sqrt(s["retention_squared"])
        s["primary_norm_after"] = 0.0
        if s["projected"]:
            s["dot_after"] = 0.0

    # Store only the altered gradients; the caller decides whether to apply them.
    # Re-measure dot and norm after dtype rounding rather than claim exact zero.
    norm_after: dict[str, float] = {group: 0.0 for group in stats}
    for name, g in primary.items():
        if g is None:
            continue
        group = groups[name]
        r = retention[name]
        if group in coefficients and r is not None:
            out = torch.empty_like(g)
            for a, b, dst in zip(_chunks(g, chunk_elements), _chunks(r, chunk_elements), _chunks(out, chunk_elements)):
                dst.copy_(a.double() + coefficients[group] * b.double())
                if not bool(torch.isfinite(dst).all()):
                    raise ValueError("projection produced nonfinite gradient")
                stats[group]["dot_after"] += float((dst.double() * b.double()).sum())
            result[name] = out
        for dst in _chunks(result[name], chunk_elements):  # type: ignore[arg-type]
            norm_after[group] += float(dst.double().square().sum())
    for group, s in stats.items():
        s["primary_norm_after"] = math.sqrt(norm_after[group])
        for key in ("primary_squared", "retention_squared", "primary_shared_squared", "retention_shared_squared"):
            del s[key]
    return result, stats


@torch.no_grad()
def apply_gradient_policy(
    named_parameters: Mapping[str, nn.Parameter],
    gradients: Gradients,
    *,
    enabled: bool = False,
    locked: Iterable[str] = (),
) -> None:
    """Opt-in .grad assignment, preserving the existing optimizer object/state.

    Locked parameters get grad=None, not zeros (AdamW must skip decay and
    moment advancement). Aliases of a locked tied parameter are all locked.
    Supply all aliases through named_parameters(remove_duplicate=False) when
    locking by name. The caller owns zero_grad, clipping and optimizer.step.
    """
    if not enabled:
        return
    locked = set(locked)
    if not gradients.keys() <= named_parameters.keys() or not locked <= named_parameters.keys():
        raise ValueError("unknown parameter")
    locked_ids = {id(named_parameters[name]) for name in locked}
    assignments: dict[int, tuple[nn.Parameter, Optional[torch.Tensor]]] = {}
    for name, g in gradients.items():
        p = named_parameters[name]
        if id(p) in locked_ids:
            continue
        if id(p) in assignments:
            raise ValueError("supply each unlocked parameter once; tied aliases must not be duplicated")
        if g is not None:
            if not p.requires_grad:
                raise ValueError("cannot assign a gradient to a frozen parameter")
            _compatible(p, g)
            _float_tensor(g, "gradient")
            if not bool(torch.isfinite(g).all()):
                raise ValueError("nonfinite assigned gradient")
        assignments[id(p)] = (p, g)
    # No writes until validation complete. Existing state remains untouched.
    for p, g in assignments.values():
        p.grad = None if g is None else g.detach().clone()
    for name in locked:
        named_parameters[name].grad = None


@contextmanager
def temporary_lr_scales(optimizer: torch.optim.Optimizer, scales: Mapping[str, float], *, enabled: bool = False):
    """Scale already named optimizer groups for one update without regrouping.

    Use around optimizer.step() *after* the caller's schedule. The exact
    disabled path does not read/modify group fields. A zero learning rate is
    not a freeze (moments may advance), so use .grad=None for locking.
    """
    if not enabled:
        yield
        return
    known: dict[str, dict] = {}
    for group in optimizer.param_groups:
        name = group.get("name")
        if name in scales:
            if name in known:
                raise ValueError("duplicate optimizer group name")
            known[name] = group
    if known.keys() != scales.keys():
        raise ValueError("unrecognized optimizer group")
    if any(not math.isfinite(scale) or scale <= 0.0 for scale in scales.values()):
        raise ValueError("scales must be positive finite numbers")
    original = {name: group["lr"] for name, group in known.items()}
    try:
        for name, group in known.items():
            group["lr"] = original[name] * scales[name]
        yield
    finally:
        for name, group in known.items():
            group["lr"] = original[name]


@torch.no_grad()
def parameter_utilization(
    named_parameters: Mapping[str, nn.Parameter],
    groups: Mapping[str, str],
    *,
    chunk_elements: int = 65_536,
) -> dict[str, dict]:
    """Report unique registered parameter capacity and observed gradient use.

    Not a FLOP counter, statistical effective rank, nor inference-activation
    proof. Quantized frozen payload stored as buffers is deliberately excluded
    from registered parameter counts and must be accounted for separately.
    """
    if named_parameters.keys() != groups.keys():
        raise ValueError("groups must cover exact parameter names")
    if isinstance(chunk_elements, bool) or not isinstance(chunk_elements, int) or chunk_elements <= 0:
        raise ValueError("invalid chunk_elements")
    out: dict[str, dict] = {}
    seen: dict[int, str] = {}
    for name, p in named_parameters.items():
        group = groups[name]
        if id(p) in seen:
            if group != seen[id(p)]:
                raise ValueError("tied aliases assigned to different groups")
            continue
        seen[id(p)] = group
        s = out.setdefault(group, dict(
            registered_elements=0, trainable_elements=0,
            grad_observed_elements=0, nonzero_grad_elements=0, grad_squared_norm=0.0))
        s["registered_elements"] += p.numel()
        if p.requires_grad:
            s["trainable_elements"] += p.numel()
        if p.grad is not None:
            _float_tensor(p.grad, "gradient")
            _compatible(p, p.grad)
            s["grad_observed_elements"] += p.numel()
            for x in _chunks(p.grad, chunk_elements):
                if not bool(torch.isfinite(x).all()):
                    raise ValueError("nonfinite gradient")
                s["nonzero_grad_elements"] += int(x.count_nonzero())
                s["grad_squared_norm"] += float(x.double().square().sum())
    for s in out.values():
        s["grad_norm"] = math.sqrt(s.pop("grad_squared_norm"))
        trained = s["trainable_elements"]
        s["nonzero_fraction_of_trainable"] = s["nonzero_grad_elements"] / trained if trained else None
    return out


def verified_transfer_loss(
    student_logits: torch.Tensor,
    targets: torch.Tensor,
    answer_mask: torch.Tensor,
    verified_rows: torch.Tensor,
    *,
    teacher_logits: Optional[torch.Tensor] = None,
    student_hidden: Optional[torch.Tensor] = None,
    teacher_hidden: Optional[torch.Tensor] = None,
    logit_weight: float = 0.0,
    feature_weight: float = 0.0,
    temperature: float = 2.0,
    feature_mode: str = "cosine",
    token_identity_verified: bool = False,
) -> tuple[torch.Tensor, dict]:
    """Answer-supervised CE, optional verified-position KL and feature loss.

    Inputs are already shifted next-token logits/targets, [B,T,V]/[B,T].
    answer_mask identifies only answer positions (not prompt or padding).
    verified_rows MUST come from the caller's independent answer checker, not
    teacher agreement or self-confidence. The caller must skip optimizer.step
    when zero tokens pass verification (Adam momentum could otherwise advance).
    Teacher targets are detached. KL requires exact aligned vocab semantics,
    explicitly checked by the caller. Hidden features for cosine/MSE must
    already share an aligned latent coordinate system.

    Relational mode compares cosine relations of adjacent selected answer
    tokens, permitting different feature widths; it avoids a quadratic Gram
    matrix. Feature agreement is not evidence of reasoning improvement.
    """
    _float_tensor(student_logits, "student logits")
    if student_logits.ndim != 3 or student_logits.shape[-1] < 2:
        raise ValueError("student_logits must be [B,T,V], V>=2")
    if targets.dtype != torch.long or targets.shape != student_logits.shape[:-1]:
        raise ValueError("targets must be long [B,T]")
    if answer_mask.dtype != torch.bool or answer_mask.shape != targets.shape:
        raise ValueError("answer_mask must be bool [B,T]")
    if verified_rows.dtype != torch.bool or verified_rows.shape != (targets.shape[0],):
        raise ValueError("verified_rows must be bool [B]")
    if any(x.device != student_logits.device for x in (targets, answer_mask, verified_rows)):
        raise ValueError("mask and targets must share student's device")
    if not all(math.isfinite(v) and v >= 0.0 for v in (logit_weight, feature_weight)):
        raise ValueError("invalid transfer weight")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be positive finite")
    if feature_mode not in ("cosine", "mse", "relational"):
        raise ValueError("unknown feature_mode")
    mask = answer_mask & verified_rows.unsqueeze(-1)
    n = int(mask.sum())
    zero = student_logits.reshape(-1)[:0].sum()
    report = dict(verified_rows=int(verified_rows.sum()), answer_tokens=n,
                  rejected_answer_tokens=int(answer_mask.sum()) - n,
                  feature_units=0, ce=0.0, kd=0.0, feature=0.0)
    if n == 0:
        return zero, report
    selected_targets = targets[mask]
    if bool(((selected_targets < 0) | (selected_targets >= student_logits.shape[-1])).any()):
        raise ValueError("invalid selected answer targets")
    work_dtype = torch.float64 if student_logits.dtype == torch.float64 else torch.float32
    selected = student_logits[mask].to(work_dtype)
    if not bool(torch.isfinite(selected).all()):
        raise ValueError("nonfinite selected student logits")
    ce = F.cross_entropy(selected, selected_targets)
    loss = ce
    report["ce"] = float(ce.detach())
    if logit_weight:
        if teacher_logits is None or not token_identity_verified:
            raise ValueError("KL requires teacher logits and explicitly verified vocabulary identity")
        _float_tensor(teacher_logits, "teacher logits")
        if teacher_logits.shape != student_logits.shape or teacher_logits.device != student_logits.device:
            raise ValueError("teacher logits must match student shape and device")
        t = teacher_logits.detach()[mask].to(work_dtype)
        if not bool(torch.isfinite(t).all()):
            raise ValueError("nonfinite selected teacher logits")
        kd = F.kl_div(F.log_softmax(selected / temperature, dim=-1),
                      F.softmax(t / temperature, dim=-1), reduction="batchmean") * temperature**2
        loss = loss + logit_weight * kd
        report["kd"] = float(kd.detach())
    if feature_weight:
        if student_hidden is None or teacher_hidden is None:
            raise ValueError("feature transfer requires both hidden states")
        for h in (student_hidden, teacher_hidden):
            _float_tensor(h, "hidden state")
            if h.ndim != 3 or h.shape[:2] != targets.shape or h.shape[-1] < 1 or h.device != student_logits.device:
                raise ValueError("hidden states must be [B,T,D] on student's device")
            if not bool(torch.isfinite(h[mask]).all()):
                raise ValueError("nonfinite selected hidden state")
        if feature_mode != "relational":
            if student_hidden.shape != teacher_hidden.shape:
                raise ValueError("feature widths must align before cosine/MSE matching")
            sh, th = student_hidden[mask].to(work_dtype), teacher_hidden.detach()[mask].to(work_dtype)
            feature = F.mse_loss(sh, th) if feature_mode == "mse" else (1 - F.cosine_similarity(sh, th, dim=-1)).mean()
            report["feature_units"] = n
        else:
            adjacent = mask[:, 1:] & mask[:, :-1]
            units = int(adjacent.sum())
            if units:
                # Index before cosine to prevent NaNs outside verified tokens
                # from contaminating otherwise valid gradients.
                sh, th = student_hidden.to(work_dtype), teacher_hidden.detach().to(work_dtype)
                sc = F.cosine_similarity(sh[:, :-1][adjacent], sh[:, 1:][adjacent], dim=-1)
                tc = F.cosine_similarity(th[:, :-1][adjacent], th[:, 1:][adjacent], dim=-1)
                feature = F.mse_loss(sc, tc)
            else:
                feature = zero
            report["feature_units"] = units
        loss = loss + feature_weight * feature
        report["feature"] = float(feature.detach())
    if not bool(torch.isfinite(loss)):
        raise ValueError("nonfinite transfer loss")
    return loss, report
