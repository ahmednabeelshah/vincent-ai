"""Read-only native adaptation probe; not admission, training, or promotion.

The caller must use an admitted calibration split (never held-out evaluation
examples), a disposable model and the externally authorized campaign. Nothing
here loads a checkpoint, changes requires_grad, installs gradients or invokes an
optimizer. The returned scope proposal must be reviewed and signed before use.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
import torch


def _gradient(loss, parameters):
    if not loss.requires_grad:
        return (None,) * len(parameters)
    return torch.autograd.grad(loss, parameters, allow_unused=True,
                               retain_graph=True, create_graph=False)


def _moments(task, retention):
    # The probe supports native float32 CPU only. Accumulate in float64 to avoid
    # underflow/overflow, and never allocate an entire flattened parameter set.
    if task is None or retention is None:
        return None
    if task.layout != torch.strided or retention.layout != torch.strided:
        raise ValueError("PROBE_SPARSE_GRADIENT")
    a, b = task.detach().reshape(-1), retention.detach().reshape(-1)
    aa = bb = ab = 0.0
    for start in range(0, a.numel(), 65536):
        x, y = a[start:start+65536].double(), b[start:start+65536].double()
        if not torch.isfinite(x).all().item() or not torch.isfinite(y).all().item():
            raise ValueError("PROBE_NONFINITE_GRADIENT")
        aa += torch.dot(x, x).item()
        bb += torch.dot(y, y).item()
        ab += torch.dot(x, y).item()
    return aa, bb, ab


def audit_and_propose(
    task_loss: torch.Tensor,
    retention_calibration_loss: torch.Tensor,
    parameters: Mapping[str, torch.nn.Parameter],
    scopes: Mapping[str, list[str] | tuple[str, ...]],
    *,
    probe_coefficient_limit: int,
    update_coefficient_limit: int,
    minimum_cosine: float = 0.0,
) -> dict:
    """Audit explicit candidate groups and propose a deterministic bounded subset.

    The two losses must use separate admitted calibration tasks and the exact
    disposable graph (not the independent evaluator). Groups are indivisible:
    any frozen or disconnected coefficient makes its entire group ineligible.
    Zero task/retention norms are held, not treated as agreement. A positive
    dot product means only first-order compatibility, not an improvement claim.
    """
    if (type(probe_coefficient_limit) is not int or probe_coefficient_limit <= 0
            or type(update_coefficient_limit) is not int
            or not 0 < update_coefficient_limit <= probe_coefficient_limit):
        raise ValueError("PROBE_BUDGET_INVALID")
    if (type(minimum_cosine) not in (int, float)
            or not math.isfinite(minimum_cosine) or not 0 <= minimum_cosine <= 1):
        raise ValueError("PROBE_COSINE_INVALID")
    for loss in (task_loss, retention_calibration_loss):
        if (not isinstance(loss, torch.Tensor) or loss.ndim != 0
                or loss.dtype != torch.float32 or loss.device.type != "cpu"
                or not torch.isfinite(loss).item()):
            raise ValueError("PROBE_LOSS_INVALID")
    if not isinstance(parameters, Mapping) or not isinstance(scopes, Mapping) or not scopes:
        raise ValueError("PROBE_INVENTORY_INVALID")
    if any(type(name) is not str or not name for name in scopes):
        raise ValueError("PROBE_SCOPE_INVALID")
    seen, objects, active = set(), set(), []
    total = 0
    for group in sorted(scopes):
        names = scopes[group]
        if not isinstance(names, (list, tuple)) or not names:
            raise ValueError("PROBE_SCOPE_INVALID")
        for name in names:
            if type(name) is not str or name in seen or name not in parameters:
                raise ValueError("PROBE_SCOPE_OVERLAP_OR_UNKNOWN")
            p = parameters[name]
            if (not isinstance(p, torch.nn.Parameter) or p.dtype != torch.float32
                    or p.device.type != "cpu" or p.layout != torch.strided
                    or p.numel() == 0 or id(p) in objects):
                raise ValueError("PROBE_PARAMETER_INVALID_OR_ALIAS")
            seen.add(name)
            objects.add(id(p))
            total += p.numel()
            if total > probe_coefficient_limit:
                raise ValueError("PROBE_COEFFICIENT_LIMIT")
            if p.requires_grad:
                active.append(name)
    # Request gradients without accumulating into parameter.grad. A hard bound
    # applies before autograd to the exact candidate coefficient inventory.
    values = [parameters[name] for name in active]
    tg = dict(zip(active, _gradient(task_loss, values))) if active else {}
    rg = dict(zip(active, _gradient(retention_calibration_loss, values))) if active else {}
    reports = {}
    for group in sorted(scopes):
        count = sum(parameters[name].numel() for name in scopes[group])
        frozen = disconnected_task = disconnected_retention = 0
        aa = bb = ab = 0.0
        for name in scopes[group]:
            p = parameters[name]
            if not p.requires_grad:
                frozen += p.numel()
                continue
            t, r = tg[name], rg[name]
            if t is None:
                disconnected_task += p.numel()
            if r is None:
                disconnected_retention += p.numel()
            # Nonfinite values in a disconnected pair are still a hard error.
            if t is None and r is not None:
                _moments(r, r)
            elif r is None and t is not None:
                _moments(t, t)
            else:
                moments = _moments(t, r)
                if moments is not None:
                    x, y, z = moments
                    aa, bb, ab = aa+x, bb+y, ab+z
        cosine = max(-1.0, min(1.0, ab/(math.sqrt(aa)*math.sqrt(bb)))) if aa and bb else None
        reason = (
            "FROZEN" if frozen else
            "DISCONNECTED_TASK" if disconnected_task else
            "DISCONNECTED_RETENTION" if disconnected_retention else
            "ZERO_TASK_GRADIENT" if not aa else
            "ZERO_RETENTION_GRADIENT" if not bb else
            "CONFLICT" if cosine < minimum_cosine else
            "ELIGIBLE"
        )
        reports[group] = {
            "coefficients": count, "frozen_coefficients": frozen,
            "disconnected_task_coefficients": disconnected_task,
            "disconnected_retention_coefficients": disconnected_retention,
            "paired_task_norm": math.sqrt(aa), "paired_retention_norm": math.sqrt(bb),
            "paired_cosine": cosine, "task_rms": math.sqrt(aa/count),
            "status": reason,
        }
    selected, used = [], 0
    for group in sorted(reports, key=lambda g: (-reports[g]["task_rms"], g)):
        row = reports[group]
        if row["status"] == "ELIGIBLE" and used + row["coefficients"] <= update_coefficient_limit:
            selected.append(group)
            used += row["coefficients"]
    return {
        "status": "PROPOSAL_ONLY" if selected else "HOLD_NO_COMPATIBLE_SCOPE",
        "training_authorized": False, "optimizer_steps": 0,
        "probe_coefficients": total, "selected_coefficients": used,
        "selected_scopes": selected, "scope_reports": reports,
    }
