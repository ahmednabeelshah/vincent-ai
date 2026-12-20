"""Synthetic-testable native learning research candidates.

These functions are isolated research primitives. They do not load or mutate
Vincent's private parent checkpoint and are not evidence of model improvement.
All training/evaluation use and acceptance remain controlled by signed A0-A4
campaign manifests and an independent evaluator.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any

import torch
import torch.nn.functional as F


def _finite_tensor(value: torch.Tensor, name: str) -> None:
    if not isinstance(value, torch.Tensor) or not torch.is_floating_point(value):
        raise ValueError(f"{name}_MUST_BE_FLOAT_TENSOR")
    if not torch.isfinite(value).all().item():
        raise ValueError(f"{name}_NONFINITE")


def _flatten_task_gradients(
    task_gradients: Sequence[Sequence[torch.Tensor | None]],
) -> tuple[list[torch.Tensor], list[torch.Size], list[torch.device], list[torch.dtype]]:
    if not isinstance(task_gradients, (list, tuple)) or len(task_gradients) < 2:
        raise ValueError("PCGRAD_REQUIRES_TWO_OR_MORE_TASKS")
    width = len(task_gradients[0])
    if width == 0 or any(len(row) != width for row in task_gradients):
        raise ValueError("PCGRAD_PARAMETER_LAYOUT_MISMATCH")
    reference = [next((row[i] for row in task_gradients if row[i] is not None), None) for i in range(width)]
    if any(item is None for item in reference):
        raise ValueError("PCGRAD_PARAMETER_NEVER_HAS_GRADIENT")
    if len({item.device for item in reference}) != 1:
        raise ValueError("PCGRAD_CROSS_DEVICE_LAYOUT_UNSUPPORTED")
    shapes, devices, dtypes = [], [], []
    for param_index, ref in enumerate(reference):
        _finite_tensor(ref, "PCGRAD_REFERENCE")
        shapes.append(ref.shape)
        devices.append(ref.device)
        dtypes.append(ref.dtype)
        for row in task_gradients:
            grad = row[param_index]
            if grad is None:
                continue
            _finite_tensor(grad, "PCGRAD_INPUT")
            if grad.shape != ref.shape or grad.device != ref.device:
                raise ValueError("PCGRAD_PARAMETER_LAYOUT_MISMATCH")
    flattened = []
    for row in task_gradients:
        pieces = [
            torch.zeros_like(reference[i]).reshape(-1)
            if grad is None else grad.detach().reshape(-1)
            for i, grad in enumerate(row)
        ]
        flattened.append(torch.cat(pieces))
    return flattened, shapes, devices, dtypes


def gradient_conflict_matrix(
    task_gradients: Sequence[Sequence[torch.Tensor | None]],
    *,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Return pairwise task-gradient cosine similarities in deterministic order."""
    if isinstance(eps, bool) or not isinstance(eps, (int, float)) or not math.isfinite(eps) or eps <= 0:
        raise ValueError("PCGRAD_EPS_INVALID")
    flat, _, _, _ = _flatten_task_gradients(task_gradients)
    rows = []
    for left in flat:
        values = []
        for right in flat:
            denominator = torch.linalg.vector_norm(left) * torch.linalg.vector_norm(right)
            if denominator.item() <= eps:
                values.append(torch.zeros((), dtype=torch.float64, device=left.device))
            else:
                values.append(torch.dot(left.double(), right.double()) / denominator.double())
        rows.append(torch.stack(values))
    return torch.stack(rows)


def pcgrad_project(
    task_gradients: Sequence[Sequence[torch.Tensor | None]],
    *,
    eps: float = 1e-12,
) -> list[torch.Tensor]:
    """Apply deterministic PCGrad projections and return averaged parameter gradients.

    Task order is stable and is therefore part of the experiment configuration.
    None gradients are treated as zeros. Input gradients are never mutated.
    """
    if isinstance(eps, bool) or not isinstance(eps, (int, float)) or not math.isfinite(eps) or eps <= 0:
        raise ValueError("PCGRAD_EPS_INVALID")
    flat, shapes, devices, dtypes = _flatten_task_gradients(task_gradients)
    originals = [row.clone() for row in flat]
    projected = []
    for task_index, source in enumerate(originals):
        current = source.clone()
        for other_index, other in enumerate(originals):
            if task_index == other_index:
                continue
            norm_sq = torch.dot(other, other)
            if norm_sq.item() <= eps:
                continue
            dot = torch.dot(current, other)
            if dot.item() < 0:
                current = current - (dot / norm_sq) * other
        projected.append(current)
    mean = torch.stack(projected).mean(dim=0)
    result, offset = [], 0
    for shape, device, dtype in zip(shapes, devices, dtypes):
        count = int(torch.tensor(shape).prod().item()) if len(shape) else 1
        result.append(mean[offset:offset + count].reshape(shape).to(device=device, dtype=dtype))
        offset += count
    return result


def representation_alignment_loss(
    student: torch.Tensor,
    teacher: torch.Tensor,
    *,
    mse_weight: float = 0.25,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Cosine-plus-MSE alignment; teacher features are treated as a frozen target."""
    _finite_tensor(student, "STUDENT_REPRESENTATION")
    _finite_tensor(teacher, "TEACHER_REPRESENTATION")
    if student.shape != teacher.shape or student.ndim < 2:
        raise ValueError("REPRESENTATION_SHAPE_MISMATCH")
    if (
        isinstance(mse_weight, bool) or not isinstance(mse_weight, (int, float))
        or not math.isfinite(mse_weight) or not 0 <= mse_weight <= 1
        or isinstance(eps, bool) or not isinstance(eps, (int, float))
        or not math.isfinite(eps) or eps <= 0
        or student.device != teacher.device or student.dtype != teacher.dtype
    ):
        raise ValueError("ALIGNMENT_WEIGHT_INVALID")
    student_f = F.normalize(student, p=2, dim=-1, eps=eps)
    teacher_f = F.normalize(teacher.detach(), p=2, dim=-1, eps=eps)
    cosine = (1.0 - (student_f * teacher_f).sum(dim=-1)).mean()
    mse = F.mse_loss(student, teacher.detach())
    return (1.0 - mse_weight) * cosine + mse_weight * mse


def knowledge_distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    *,
    temperature: float = 2.0,
    targets: torch.Tensor | None = None,
    supervised_weight: float = 0.0,
    ignore_index: int = -100,
) -> torch.Tensor:
    """KL distillation with optional supervised CE; teacher path is detached."""
    _finite_tensor(student_logits, "STUDENT_LOGITS")
    _finite_tensor(teacher_logits, "TEACHER_LOGITS")
    if student_logits.shape != teacher_logits.shape or student_logits.ndim < 2:
        raise ValueError("DISTILLATION_LOGIT_SHAPE_MISMATCH")
    if student_logits.device != teacher_logits.device or student_logits.dtype != teacher_logits.dtype:
        raise ValueError("DISTILLATION_LOGIT_LAYOUT_MISMATCH")
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("DISTILLATION_TEMPERATURE_INVALID")
    if isinstance(supervised_weight, bool) or not isinstance(supervised_weight, (int, float)) or not math.isfinite(supervised_weight) or not 0 <= supervised_weight <= 1:
        raise ValueError("DISTILLATION_SUPERVISED_WEIGHT_INVALID")
    temp = float(temperature)
    teacher_prob = F.softmax(teacher_logits.detach() / temp, dim=-1)
    student_log_prob = F.log_softmax(student_logits / temp, dim=-1)
    distill = F.kl_div(student_log_prob, teacher_prob, reduction="batchmean") * (temp ** 2)
    if targets is None:
        if supervised_weight:
            raise ValueError("DISTILLATION_TARGETS_REQUIRED")
        return distill
    if student_logits.ndim == 3 and targets.shape != student_logits.shape[:2]:
        raise ValueError("DISTILLATION_TARGET_SHAPE_MISMATCH")
    if student_logits.ndim == 2 and targets.shape != student_logits.shape[:1]:
        raise ValueError("DISTILLATION_TARGET_SHAPE_MISMATCH")
    if targets.dtype != torch.int64 or targets.device != student_logits.device:
        raise ValueError("DISTILLATION_TARGET_LAYOUT_MISMATCH")
    supervised = F.cross_entropy(
        student_logits.reshape(-1, student_logits.shape[-1]),
        targets.reshape(-1),
        ignore_index=ignore_index,
    )
    return (1.0 - supervised_weight) * distill + supervised_weight * supervised


def topk_expert_route(
    expert_outputs: torch.Tensor,
    router_logits: torch.Tensor,
    *,
    top_k: int = 2,
) -> dict[str, torch.Tensor]:
    """Mix token/batch expert outputs with top-k router weights and load diagnostics."""
    _finite_tensor(expert_outputs, "EXPERT_OUTPUTS")
    _finite_tensor(router_logits, "ROUTER_LOGITS")
    if expert_outputs.ndim < 3 or router_logits.ndim != 2:
        raise ValueError("ROUTER_RANK_INVALID")
    batch, experts = router_logits.shape
    if experts < 2 or expert_outputs.shape[:2] != (batch, experts):
        raise ValueError("ROUTER_EXPERT_SHAPE_MISMATCH")
    if expert_outputs.device != router_logits.device:
        raise ValueError("ROUTER_DEVICE_MISMATCH")
    if type(top_k) is not int or not 1 <= top_k <= experts:
        raise ValueError("ROUTER_TOP_K_INVALID")
    probabilities = F.softmax(router_logits, dim=-1)
    top_values, top_indices = torch.topk(router_logits, k=top_k, dim=-1)
    weights = F.softmax(top_values, dim=-1)
    gather_index = top_indices
    while gather_index.ndim < expert_outputs.ndim:
        gather_index = gather_index.unsqueeze(-1)
    gather_index = gather_index.expand(batch, top_k, *expert_outputs.shape[2:])
    selected = expert_outputs.gather(dim=1, index=gather_index)
    mixture = (selected * weights.reshape(batch, top_k, *([1] * (selected.ndim - 2)))).sum(dim=1)
    top1_load = F.one_hot(top_indices[:, 0], num_classes=experts).float().mean(dim=0)
    importance = probabilities.mean(dim=0)
    balance_loss = experts * torch.sum(importance * top1_load)
    return {
        "output": mixture,
        "top_indices": top_indices,
        "top_weights": weights,
        "expert_importance": importance,
        "expert_load": top1_load,
        "load_balance_loss": balance_loss,
    }


def ewc_penalty(
    parameters: Mapping[str, torch.Tensor],
    reference: Mapping[str, torch.Tensor],
    fisher_diagonal: Mapping[str, torch.Tensor],
    *,
    strength: float = 1.0,
) -> torch.Tensor:
    """Diagonal Fisher EWC retention penalty for a pinned parameter inventory."""
    if not isinstance(parameters, Mapping) or set(parameters) != set(reference) or set(parameters) != set(fisher_diagonal):
        raise ValueError("EWC_PARAMETER_INVENTORY_MISMATCH")
    if isinstance(strength, bool) or not isinstance(strength, (int, float)) or not math.isfinite(strength) or strength < 0:
        raise ValueError("EWC_STRENGTH_INVALID")
    terms = []
    for name, parameter in parameters.items():
        ref, fisher = reference[name], fisher_diagonal[name]
        _finite_tensor(parameter, "EWC_PARAMETER")
        _finite_tensor(ref, "EWC_REFERENCE")
        _finite_tensor(fisher, "EWC_FISHER")
        if parameter.shape != ref.shape or parameter.shape != fisher.shape:
            raise ValueError("EWC_TENSOR_SHAPE_MISMATCH")
        if parameter.device != ref.device or parameter.device != fisher.device or parameter.dtype != ref.dtype or parameter.dtype != fisher.dtype:
            raise ValueError("EWC_TENSOR_LAYOUT_MISMATCH")
        if torch.any(fisher < 0).item():
            raise ValueError("EWC_FISHER_NEGATIVE")
        terms.append(torch.sum(fisher * (parameter - ref.detach()) ** 2))
    if not terms:
        raise ValueError("EWC_EMPTY_PARAMETER_INVENTORY")
    return float(strength) * torch.stack(terms).sum()


def causal_lm_head_metrics(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    ignore_index: int = -100,
) -> dict[str, Any]:
    """Token-level LM-head CE, perplexity and coverage diagnostics."""
    _finite_tensor(logits, "LM_HEAD_LOGITS")
    if logits.ndim != 3 or not isinstance(targets, torch.Tensor) or targets.shape != logits.shape[:2]:
        raise ValueError("LM_HEAD_TARGET_SHAPE_MISMATCH")
    if targets.dtype != torch.int64 or targets.device != logits.device:
        raise ValueError("LM_HEAD_TARGET_TYPE_OR_DEVICE_INVALID")
    tokens = int((targets != ignore_index).sum().item())
    if tokens == 0:
        raise ValueError("LM_HEAD_NO_VALID_TARGET_TOKENS")
    loss = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        targets.reshape(-1),
        ignore_index=ignore_index,
    )
    perplexity = torch.exp(torch.clamp(loss.detach(), max=20.0))
    return {
        "loss": loss,
        "perplexity": perplexity,
        "valid_target_tokens": tokens,
        "total_positions": int(targets.numel()),
        "ignored_positions": int(targets.numel()) - tokens,
    }


def retention_summary(
    baseline: Mapping[str, float],
    candidate: Mapping[str, float],
) -> dict[str, Any]:
    """Compare named held-out task scores without hiding missing tasks."""
    if not isinstance(baseline, Mapping) or not isinstance(candidate, Mapping) or set(baseline) != set(candidate) or not baseline:
        raise ValueError("RETENTION_TASK_INVENTORY_MISMATCH")
    deltas = {}
    for task in sorted(baseline):
        before, after = baseline[task], candidate[task]
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 <= v <= 1 for v in (before, after)):
            raise ValueError("RETENTION_SCORE_INVALID")
        deltas[task] = float(after) - float(before)
    return {
        "task_count": len(deltas),
        "mean_delta": sum(deltas.values()) / len(deltas),
        "worst_delta": min(deltas.values()),
        "regressions": sorted(task for task, delta in deltas.items() if delta < 0),
        "task_deltas": deltas,
    }


def token_efficiency(
    *,
    valid_tokens: int,
    cpu_seconds: float,
    peak_memory_bytes: int,
) -> dict[str, float | int]:
    """Report measured throughput; does not infer or invent an intelligence gain."""
    if type(valid_tokens) is not int or valid_tokens <= 0:
        raise ValueError("EFFICIENCY_TOKEN_COUNT_INVALID")
    if isinstance(cpu_seconds, bool) or not isinstance(cpu_seconds, (int, float)) or not math.isfinite(cpu_seconds) or cpu_seconds <= 0:
        raise ValueError("EFFICIENCY_CPU_SECONDS_INVALID")
    if type(peak_memory_bytes) is not int or peak_memory_bytes <= 0:
        raise ValueError("EFFICIENCY_MEMORY_INVALID")
    return {
        "valid_tokens": valid_tokens,
        "cpu_seconds": float(cpu_seconds),
        "tokens_per_cpu_second": valid_tokens / float(cpu_seconds),
        "peak_memory_bytes": peak_memory_bytes,
    }
