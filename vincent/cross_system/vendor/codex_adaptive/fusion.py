# Vendored actual implementation. Source: vincent/research/codex_adaptive/fusion.py @ research/codex-adaptive-neural-intelligence (e15b41879a89d73a1938bf409f67b4f3b696b835).
# Original SHA-256: a4d82b356858332aea13e4cad50f1744f660396497ef7abf2bb5c5edbe3c9b1c. Import rewrites: none.
"""Opt-in adaptive fusion operators; no native checkpoint mutation.

The native router already learns token-wise gates. These operators test whether
actual row-wise dispatch, bounded confidence fallback, and independently fitted
activation alignment improve useful output per compute. Do not interpret gate
sparsity or feature similarity as reasoning accuracy.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class RoutingDecision:
    gates: Tensor
    dense_probs: Tensor
    aux_loss: Tensor
    selected: Tensor
    fallback: Tensor
    enabled: bool


def route_banks(
    logits: Tensor, *, enabled: bool = False, top_k: int | None = None,
    confidence: float = 0.0, token_mask: Tensor | None = None,
) -> RoutingDecision:
    """Route from existing learned logits; add no trainable parameters.

    Confidence is *retained dense probability mass*, not calibrated answer
    confidence. Low mass activates all banks. Ties resolve in bank order.
    Aux statistics use full (pre-sparsification) gates. Padding is excluded
    only in explicitly enabled mode to retain exact disabled native behavior.
    """
    if logits.ndim < 2 or logits.shape[-1] == 0 or not logits.is_floating_point():
        raise ValueError("expected floating [..., banks] routing logits")
    n = logits.shape[-1]
    if logits.numel() == 0:
        raise ValueError("empty routing batch")
    if enabled:
        if not bool(torch.isfinite(logits).all()):
            raise ValueError("nonfinite router logits")
        if not math.isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError("confidence outside [0,1]")
        if top_k is not None and (type(top_k) is not int or not 1 <= top_k <= n):
            raise ValueError("invalid top_k")
        if token_mask is not None and (token_mask.shape != logits.shape[:-1]
                                       or token_mask.dtype != torch.bool
                                       or token_mask.device != logits.device):
            raise ValueError("invalid boolean token_mask")
    dense = torch.sigmoid(logits) if n == 1 else F.softmax(logits, dim=-1)
    aux = dense.new_zeros(())
    if n > 1:
        # Original native objective, with optional valid-token sampling.
        p = dense[token_mask] if enabled and token_mask is not None else dense
        if p.numel():
            dims = tuple(range(p.ndim - 1))
            freq = F.one_hot(p.argmax(-1), num_classes=n).float().mean(dim=dims)
            aux = n * torch.sum(p.mean(dim=dims) * freq)
        else:
            aux = dense.sum() * 0.0
    selected = torch.ones_like(dense, dtype=torch.bool)
    fallback = torch.zeros_like(dense[..., 0], dtype=torch.bool)
    if not enabled or n == 1 or top_k is None or top_k == n:
        return RoutingDecision(dense, dense, aux, selected, fallback, enabled)

    # Stable bank-order tie breaking. Select top-k by logits to avoid
    # artificial probability ties from softmax precision/underflow.
    order = torch.argsort(logits, dim=-1, descending=True, stable=True)[..., :top_k]
    selected = torch.zeros_like(selected).scatter(-1, order, True)
    mass = (dense * selected).sum(-1, keepdim=True)
    fallback = mass.squeeze(-1) < confidence
    selected = selected | fallback.unsqueeze(-1)
    masked_logits = logits.masked_fill(~selected, -torch.inf)
    sparse_gates = F.softmax(masked_logits, dim=-1)
    # Reuse the exact dense gate tensor values wherever we fell back.
    gates = torch.where(fallback.unsqueeze(-1), dense, sparse_gates)
    return RoutingDecision(gates, dense, aux, selected, fallback, enabled)


def _certified_rowwise(rowwise: bool | Sequence[bool], n: int) -> tuple[bool, ...]:
    if isinstance(rowwise, bool):
        return (rowwise,) * n
    out = tuple(rowwise)
    if len(out) != n or any(type(x) is not bool for x in out):
        raise ValueError("rowwise must certify each bank separately")
    return out


def dispatch_banks(
    hidden: Tensor, banks: Sequence[Callable[[Tensor], Tensor]],
    decision: RoutingDecision, *, sparse: bool = False,
    rowwise: bool | Sequence[bool] = False,
) -> Tensor:
    """Sum gate-weighted bank outputs in the original bank order.

    Disabled is the original native dense mixture: same full-shape calls,
    even if sparse=True. Enabled sparse dispatch calls explicitly certified
    row-independent banks on only their selected rows and scatters outputs.
    Unknown/sequence-coupled banks stay full shape; never infer certification
    from the presence of a Linear layer. Native PeerBlockBank callables must
    include all their expansion blocks; pass True only after graph review.
    """
    n = len(banks)
    if hidden.ndim < 2 or n == 0 or decision.gates.shape != (*hidden.shape[:-1], n):
        raise ValueError("hidden, banks and gates do not match")
    if (decision.selected.shape != decision.gates.shape
            or decision.selected.dtype != torch.bool):
        raise ValueError("invalid selected bank shape")
    mixed = torch.zeros_like(hidden)
    can_sparse = sparse and decision.enabled
    certified = _certified_rowwise(rowwise, n) if can_sparse else (False,) * n
    flat = hidden.reshape(-1, hidden.shape[-1])
    selected = decision.selected.reshape(-1, n)
    gates = decision.gates.reshape(-1, n)
    for i, bank in enumerate(banks):
        if can_sparse and certified[i]:
            ids = selected[:, i].nonzero(as_tuple=False).squeeze(-1)
            if ids.numel() == 0:
                continue
            if ids.numel() != flat.shape[0]:
                out = bank(flat.index_select(0, ids))
                if out.shape != (ids.numel(), flat.shape[-1]):
                    raise ValueError("rowwise bank output has wrong shape")
                weighted = out * gates[ids, i:i+1]
                scattered = weighted.new_zeros(flat.shape).index_copy(0, ids, weighted)
                mixed = mixed + scattered.reshape_as(hidden)
                continue
        out = bank(hidden)
        if out.shape != hidden.shape:
            raise ValueError("bank output shape differs from residual")
        mixed = mixed + decision.gates[..., i:i+1] * out
    return mixed


def routing_utilization(
    decision: RoutingDecision, *, sparse: bool = False,
    rowwise: bool | Sequence[bool] = False,
) -> dict[str, int | float | list[int]]:
    """Selected vs executed token-bank calls; counts not measured FLOPs."""
    n = decision.gates.shape[-1]
    selected = decision.selected.reshape(-1, n)
    counts = selected.sum(0).tolist()
    rows = selected.shape[0]
    certified = (_certified_rowwise(rowwise,n)
                 if sparse and decision.enabled else (False,) * n)
    executed = [int(c) if ok else rows for c, ok in zip(counts, certified)]
    return {"tokens": rows, "banks": n, "selected_per_bank": counts,
            "executed_per_bank": executed, "selected_calls": sum(counts),
            "executed_calls": sum(executed), "dense_calls": rows * n,
            "fallback_tokens": int(decision.fallback.sum()),
            "executed_fraction": sum(executed) / (rows * n)}


def forward_native_layer(
    layer: nn.Module, x: Tensor, *, enabled: bool = False,
    top_k: int | None = None, confidence: float = 0.0,
    token_mask: Tensor | None = None, sparse: bool = False,
    rowwise: bool | Sequence[bool] = False, omit_peer: str | None = None,
) -> tuple[Tensor, Tensor, dict[str, float]]:
    """Opt-in native HeterogeneousPeerMoELayer integration seam.

    Off delegates the existing layer method verbatim (including its existing
    top-k behavior and omission diagnostic). On keeps attention, the shared
    stream, the existing router/peer instances, and residual math unchanged.
    No monkeypatches, new model parameters, optimizer or checkpoint changes.

    Existing full-bank omission remains a separate diagnostic: when enabled,
    use a separately reviewed omission experiment, not simultaneous manual
    omission and dynamic dispatch, which would conflate interventions.
    """
    if not enabled:
        return layer(x, omit_peer=omit_peer)
    if omit_peer is not None:
        raise ValueError("adaptive routing and explicit omission are separate arms")
    if len(layer.peers) != len(layer.peer_ids) or not layer.peer_ids:
        raise ValueError("native layer peer identity mismatch")
    x = x + layer.attn(layer.attn_norm(x))
    h = layer.moe_norm(x)
    logits = layer.router(h)
    decision = route_banks(logits, enabled=True,
                           top_k=top_k if top_k is not None else layer.top_k,
                           confidence=confidence, token_mask=token_mask)
    mixed = dispatch_banks(h, layer.peers, decision, sparse=sparse, rowwise=rowwise)
    weights = {repo: float(decision.gates[...,i:i+1].mean().item())
               for i, repo in enumerate(layer.peer_ids)}
    return x + mixed, decision.aux_loss, weights


class AlignmentBridge(nn.Module):
    """Frozen, fitted bridge; separate experiment artifact, not parent state.

    Shape [source_features, target_features]. Buffers are counted as overhead,
    despite zero trainable parameters. Fit only on development-train anchors.
    """
    def __init__(self, matrix: Tensor, bias: Tensor):
        super().__init__()
        if matrix.ndim != 2 or bias.shape != (matrix.shape[1],):
            raise ValueError("invalid bridge dimensions")
        self.register_buffer("matrix", matrix.detach().clone())
        self.register_buffer("bias", bias.detach().clone())

    def forward(self, hidden: Tensor) -> Tensor:
        if hidden.shape[-1] != self.matrix.shape[0]:
            raise ValueError("bridge input dimension mismatch")
        return hidden @ self.matrix.to(hidden) + self.bias.to(hidden)

    @property
    def coefficient_count(self) -> int:
        return self.matrix.numel() + self.bias.numel()


def _paired_rows(
    source: Tensor, target: Tensor, token_mask: Tensor | None,
) -> tuple[Tensor, Tensor]:
    if (source.ndim < 2 or source.shape[:-1] != target.shape[:-1]
            or not source.is_floating_point() or not target.is_floating_point()
            or source.device != target.device):
        raise ValueError("paired activation shape/device mismatch")
    if token_mask is None:
        a = source.reshape(-1, source.shape[-1])
        b = target.reshape(-1, target.shape[-1])
    else:
        if (token_mask.shape != source.shape[:-1] or token_mask.dtype != torch.bool
                or token_mask.device != source.device):
            raise ValueError("invalid alignment token mask")
        a, b = source[token_mask], target[token_mask]
    if not a.numel() or not b.numel():
        raise ValueError("empty paired anchors")
    return a, b


@torch.no_grad()
def fit_ridge_alignment(
    source: Tensor, target: Tensor, *, ridge: float = 1e-3,
    token_mask: Tensor | None = None,
) -> AlignmentBridge:
    """Centered ridge regression; uses smaller primal/dual solve.
    
    Fit only paired training anchors, store separately, score fresh anchors
    and independently verified answers. No model weights or optimizer edited.
    """
    if not math.isfinite(ridge) or ridge <= 0:
        raise ValueError("ridge must be positive and finite")
    a, b = _paired_rows(source, target, token_mask)
    if a.shape[0] < 2 or not bool(torch.isfinite(a).all() and torch.isfinite(b).all()):
        raise ValueError("need at least two finite anchors")
    a, b = a.double(), b.double()
    ma, mb = a.mean(0), b.mean(0)
    x, y = a - ma, b - mb
    if x.shape[0] < x.shape[1]:
        gram = x @ x.T
        gram.diagonal().add_(ridge)
        w = x.T @ torch.linalg.solve(gram, y)
    else:
        gram = x.T @ x
        gram.diagonal().add_(ridge)
        w = torch.linalg.solve(gram, x.T @ y)
    bias = mb - ma @ w
    w, bias = w.to(source.dtype), bias.to(source.dtype)
    if not bool(torch.isfinite(w).all() and torch.isfinite(bias).all()):
        raise ValueError("nonfinite fitted bridge")
    return AlignmentBridge(w, bias)


def apply_alignment(
    hidden: Tensor, bridge: AlignmentBridge | None, *,
    enabled: bool = False, strength: float = 1.0,
) -> Tensor:
    """Opt-in convex same-width residual alignment, exact identity when off."""
    if not enabled:
        return hidden
    if not math.isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError("alignment strength outside [0,1]")
    if strength == 0:
        return hidden
    if bridge is None:
        raise ValueError("missing alignment bridge")
    mapped = bridge(hidden)
    if mapped.shape != hidden.shape:
        raise ValueError("residual alignment must preserve hidden width")
    return mapped if strength == 1 else torch.lerp(hidden, mapped, strength)


def alignment_loss(
    student: Tensor, teacher: Tensor, token_mask: Tensor | None = None, *,
    relational: bool = False, normalize: bool = False,
    max_relational_anchors: int = 256,
) -> Tensor:
    """Feature matching or cosine-relation matching; teacher never updated.

    Relational loss uses explicitly bounded, *caller-selected* anchors,
    excludes diagonal pairs and allows differing hidden widths. Neither
    objective establishes transfer of correct behavior by itself.
    """
    a, b = _paired_rows(student, teacher.detach(), token_mask)
    dtype = torch.promote_types(a.dtype,b.dtype)
    if dtype in (torch.float16,torch.bfloat16):
        dtype = torch.float32
    a, b = a.to(dtype), b.to(dtype)
    if relational:
        n = a.shape[0]
        if n < 2 or n > max_relational_anchors:
            raise ValueError("relational anchors must be preselected and bounded")
        a, b = F.normalize(a, dim=-1), F.normalize(b, dim=-1)
        mask = ~torch.eye(n, device=a.device, dtype=torch.bool)
        return F.mse_loss((a @ a.T)[mask], (b @ b.T)[mask])
    if a.shape != b.shape:
        raise ValueError("feature matching requires aligned widths")
    if normalize:
        a, b = F.normalize(a, dim=-1), F.normalize(b, dim=-1)
    return F.mse_loss(a, b)
