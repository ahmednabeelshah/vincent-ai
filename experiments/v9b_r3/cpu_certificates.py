"""Mathematically conservative inference certificates for research-only pruning/precision.

Bounds are sufficient conditions, not heuristic confidence scores. Every failed or
unsupported certificate must retain the reference computation. These are real-
arithmetic bounds; end-to-end deployment still requires a floating-point roundoff
budget and held-out validation.
"""
from __future__ import annotations

import math
from typing import Any

import torch


def _finite_scalar(value: float, label: str, *, positive: bool = False) -> float:
    value = float(value)
    if not math.isfinite(value) or (positive and value <= 0.0):
        raise ValueError(f"{label} must be finite" + (" and positive" if positive else ""))
    return value


def rmsnorm_lipschitz_bound(weight: torch.Tensor, eps: float) -> float:
    """Global L2 operator-norm bound for diag(weight)*x/sqrt(mean(x²)+eps)."""
    if weight.ndim != 1 or weight.numel() < 1 or not torch.isfinite(weight).all():
        raise ValueError("RMSNorm weight must be a finite vector")
    eps = _finite_scalar(eps, "eps", positive=True)
    return float(weight.detach().double().abs().max().item() / math.sqrt(eps))


def lm_head_l2_to_linf_bound(weight: torch.Tensor) -> float:
    """Operator norm from hidden L2 error to maximum absolute logit error."""
    if weight.ndim != 2 or weight.shape[0] < 2 or not torch.isfinite(weight).all():
        raise ValueError("LM head weight must be a finite matrix with at least two rows")
    rows = torch.linalg.vector_norm(weight.detach().double(), ord=2, dim=1)
    return float(rows.max().item())


def final_layer_peer_omission_bound(
    *,
    gate: float,
    branch_scale: float,
    branch_norm_weight: torch.Tensor,
    final_norm_weight: torch.Tensor,
    final_norm_eps: float,
    lm_head_weight: torch.Tensor,
) -> float:
    """Bound max absolute logit perturbation when omitting one final-layer peer.

    For an RMSNorm output z*gamma/sqrt(mean(z²)+eps), its L2 norm is at
    most sqrt(d)*||gamma||inf. Final RMSNorm has global L2 Lipschitz constant
    ||gamma_final||inf/sqrt(eps_final). The LM head's L2-to-Linf norm is
    the largest L2 norm of any vocabulary row.
    """
    gate = _finite_scalar(gate, "gate")
    branch_scale = _finite_scalar(branch_scale, "branch_scale")
    if branch_norm_weight.ndim != 1 or final_norm_weight.ndim != 1:
        raise ValueError("RMSNorm weights must be vectors")
    d = int(branch_norm_weight.numel())
    if (d < 1 or final_norm_weight.numel() != d or lm_head_weight.ndim != 2 or
            lm_head_weight.shape[1] != d):
        raise ValueError("incompatible hidden dimensions")
    if not torch.isfinite(branch_norm_weight).all() or not torch.isfinite(final_norm_weight).all():
        raise ValueError("RMSNorm weights must be finite")
    peer_delta_l2 = abs(gate * branch_scale) * math.sqrt(d) * float(
        branch_norm_weight.detach().double().abs().max().item()
    )
    bound = (
        peer_delta_l2
        * rmsnorm_lipschitz_bound(final_norm_weight, final_norm_eps)
        * lm_head_l2_to_linf_bound(lm_head_weight)
    )
    # Outward floating arithmetic on the scalar certificate; not a full FP32 model-roundoff bound.
    return math.nextafter(bound * (1.0 + 1e-12) + 1e-15, math.inf)


def certify_greedy_argmax(logits: torch.Tensor, max_abs_logit_error: float) -> dict[str, Any]:
    """Top-1 decision is invariant in real arithmetic if margin > 2*logit-error bound."""
    if logits.ndim != 1 or logits.numel() < 2 or not torch.isfinite(logits).all():
        raise ValueError("logits must be a finite vector with at least two entries")
    bound = _finite_scalar(max_abs_logit_error, "max_abs_logit_error")
    if bound < 0.0:
        raise ValueError("error bound must be non-negative")
    top = torch.topk(logits.detach().double(), k=2)
    margin = float((top.values[0] - top.values[1]).item())
    return {
        "top_token": int(top.indices[0].item()),
        "runner_up_token": int(top.indices[1].item()),
        "top_two_margin": margin,
        "max_abs_logit_error_bound": bound,
        "certified": margin > 2.0 * bound,
    }


def certified_softmax_tail_mass(
    retained_scores: torch.Tensor,
    omitted_score_upper_bounds: torch.Tensor,
) -> float:
    """Upper-bound omitted normalized softmax mass without scoring omitted keys.

    Every omitted key must have a valid upper bound in the same scale as the
    retained scores. U=sum(exp(upper_i)) bounds omitted exponential mass;
    rho <= U/(sum(exp(retained))+U).
    """
    if (retained_scores.ndim != 1 or omitted_score_upper_bounds.ndim != 1 or
            retained_scores.numel() < 1 or omitted_score_upper_bounds.numel() < 1 or
            not torch.isfinite(retained_scores).all() or
            not torch.isfinite(omitted_score_upper_bounds).all()):
        raise ValueError("retained scores and omitted upper bounds must be finite non-empty vectors")
    r = torch.logsumexp(retained_scores.detach().double(), dim=0)
    u = torch.logsumexp(omitted_score_upper_bounds.detach().double(), dim=0)
    rho = torch.sigmoid(u - r)
    return min(1.0, math.nextafter(float(rho.item()) * (1.0 + 1e-12) + 1e-15, math.inf))


def softmax_tail_context_l2_bound(omitted_mass_upper: float, value_vector_l2_upper: float) -> float:
    """Bound attention output error by 2*rho*Vmax for convex value mixtures."""
    rho = _finite_scalar(omitted_mass_upper, "omitted_mass_upper")
    vmax = _finite_scalar(value_vector_l2_upper, "value_vector_l2_upper")
    if rho < 0.0 or rho > 1.0 or vmax < 0.0:
        raise ValueError("tail mass must be in [0,1] and Vmax non-negative")
    return math.nextafter(2.0 * rho * vmax * (1.0 + 1e-12) + 1e-15, math.inf)


def certified_linear_weight_error(weight_error_frobenius: float, input_l2: float) -> float:
    """Primitive adaptive-precision certificate: ||Delta W x||2 <= ||Delta W||F ||x||2."""
    dw = _finite_scalar(weight_error_frobenius, "weight_error_frobenius")
    x = _finite_scalar(input_l2, "input_l2")
    if dw < 0.0 or x < 0.0:
        raise ValueError("norm bounds must be non-negative")
    return math.nextafter(dw * x * (1.0 + 1e-12) + 1e-15, math.inf)


def final_residual_precision_logit_bound(
    *,
    weight_error_frobenius: float,
    input_l2: float,
    final_norm_weight: torch.Tensor,
    final_norm_eps: float,
    lm_head_weight: torch.Tensor,
) -> float:
    """Propagate a final-residual linear quantization error into a max-logit bound."""
    hidden_error = certified_linear_weight_error(weight_error_frobenius, input_l2)
    bound = (
        hidden_error
        * rmsnorm_lipschitz_bound(final_norm_weight, final_norm_eps)
        * lm_head_l2_to_linf_bound(lm_head_weight)
    )
    return math.nextafter(bound * (1.0 + 1e-12) + 1e-15, math.inf)


def certify_final_residual_precision(
    logits: torch.Tensor,
    *,
    weight_error_frobenius: float,
    input_l2: float,
    final_norm_weight: torch.Tensor,
    final_norm_eps: float,
    lm_head_weight: torch.Tensor,
) -> dict[str, Any]:
    bound = final_residual_precision_logit_bound(
        weight_error_frobenius=weight_error_frobenius,
        input_l2=input_l2,
        final_norm_weight=final_norm_weight,
        final_norm_eps=final_norm_eps,
        lm_head_weight=lm_head_weight,
    )
    return certify_greedy_argmax(logits, bound) | {
        "hidden_error_bound": certified_linear_weight_error(weight_error_frobenius, input_l2),
        "precision_logit_error_bound": bound,
    }
