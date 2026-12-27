"""Exact bridge folding for the frozen peer banks and expansion blocks.

Every branch computes branch_scale * norm(W_out f(W_in x)) where f holds frozen weights. By associativity the constant products can be formed once
per weight update instead of once per token:

    swiglu / SiTU expert   G' = G W_in,  U' = U W_in,  D' = W_out D      y = D' act(G' x, U' x)
    matrix_proj            G' = W W_in                                   y = W_out silu(G' x)
    linear_projection_slice M  = W_out W W_in                            y = M x
    norm_spectral          unchanged (the frozen weight is a vector, folding saves nothing)

Training keeps the original parameters: the gradients that reach the folded matrices are turned back into bridge gradients with the chain rule
(for G' = G W_in the bridge gradient is G^T dG'; for D' = W_out D it is dD' D^T). The frozen int8 weights are dequantized only inside fold and
unfold and are never saved for backward. Checkpoints and state_dict are unchanged. Unknown block types raise; nothing is skipped silently.

    folder = BridgeFolder(model)          # installs folded forwards on every supported branch
    loss.backward(); ...                  # any number of micro batches
    folder.unfold()                       # adds the bridge gradients, then the next forward refolds from the current weights
    folder.close()                        # restores the original forwards
"""
from __future__ import annotations

import types
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from .kimi_situ_expansion import situ
from .compiled_artifact_store import CompiledArtifactStore, generate_key
from .vincent_native.architecture import HeterogeneousPeerBranch

SITU_BETA, SITU_LINEAR_BETA = 4.0, 25.0          # the only values kimi_situ_expansion.branch_factory accepts
FOLDABLE = ("situ", "swiglu", "matrix_proj", "slice")
BLOCK = 1 << 23                                     # elements per dequantization block (32 MiB of fp32), the best of 2^17 to 2^23


def branch_kind(b: HeterogeneousPeerBranch) -> str:
    cls = type(b).__name__.lstrip("_")
    if cls == "SiTUBranch":
        return "situ"
    if cls == "LinearSliceBranch":
        return "slice"
    if cls == "HeterogeneousPeerBranch" and b.kind in ("swiglu_expert", "matrix_proj", "norm_spectral"):
        return "swiglu" if b.kind == "swiglu_expert" else b.kind
    raise ValueError(f"unsupported branch {cls}/{getattr(b, 'kind', None)}")


class _Entry:
    __slots__ = ("kind", "branch", "key", "mats")

    def __init__(self, kind, branch):
        self.kind, self.branch, self.key, self.mats = kind, branch, None, {}


class BridgeFolder:
    def __init__(self, model: nn.Module, *, compute_dtype: Optional[torch.dtype] = None, activation_checkpoint: bool = False, artifact_store: Optional[CompiledArtifactStore] = None):
        """Persistent derived-artifact caching is opt-in; the default remains in-memory only."""
        self.compute_dtype, self.activation_checkpoint = compute_dtype, activation_checkpoint
        if artifact_store is not None and not isinstance(artifact_store, CompiledArtifactStore):
            raise TypeError("artifact_store must be a CompiledArtifactStore or None")
        self.artifact_store = artifact_store
        self.entries: List[_Entry] = []
        self._buf: Optional[torch.Tensor] = None
        branches = [m for m in model.modules() if isinstance(m, HeterogeneousPeerBranch)]
        for b in branches:                                  # validate everything before touching anything
            kind = branch_kind(b)
            for bridge in (b.in_bridge, b.out_bridge):
                if type(bridge) is not nn.Linear or bridge.bias is not None:
                    raise ValueError("bridges must be plain bias free nn.Linear")
            if "forward" in b.__dict__:
                raise ValueError("branch forward is already replaced; disable the other mode first")
            if kind in FOLDABLE:
                self.entries.append(_Entry(kind, b))
        for e in self.entries:
            e.branch.forward = types.MethodType(lambda _self, x, _e=e: self._forward(_e, x), e.branch)

    def close(self) -> None:
        for e in self.entries:
            e.branch.__dict__.pop("forward", None)
            e.key, e.mats = None, {}
        self._buf = None

    # ------------------------------------------------------------------------------------------ fold and unfold
    def _peer_trainable(self, e, name):
        p = None if e.branch.use_int8 else getattr(e.branch, name, None)
        return p is not None and p.requires_grad and p.dtype == torch.float32

    def _need(self, e, mat):
        b = e.branch
        if mat == "d":
            return b.out_bridge.weight.requires_grad or self._peer_trainable(e, "down")
        if mat == "m":
            return (b.in_bridge.weight.requires_grad or b.out_bridge.weight.requires_grad
                    or self._peer_trainable(e, "weight"))
        peer = {"g": "gate", "u": "up"}[mat] if e.kind in ("situ", "swiglu") else "weight"
        return b.in_bridge.weight.requires_grad or self._peer_trainable(e, peer)

    def _add_peer_grad(self, e, name, grad):
        if grad is None or not self._peer_trainable(e, name):
            return
        p = getattr(e.branch, name)
        grad = grad.to(dtype=p.dtype)
        p.grad = grad if p.grad is None else p.grad + grad

    @staticmethod
    def _names(e: _Entry):
        return ("gate", "up", "down") if e.kind in ("swiglu", "situ") else ("weight",)

    def _key(self, e: _Entry):
        b = e.branch
        tensors = [b.in_bridge.weight, b.out_bridge.weight]
        for n in self._names(e):
            tensors += [getattr(b, f"{n}_q"), getattr(b, f"{n}_scale")] if b.use_int8 else [getattr(b, n)]
        return tuple((id(t), t._version, t.dtype, t.requires_grad) for t in tensors)

    # Products with a frozen weight, dequantized one block of rows at a time into one reused buffer: no weight sized float tensor is ever
    # allocated. The per row scale is applied to the other operand or to the result, which is the same product up to rounding.
    def _blocks(self, b, name, dtype):
        q = getattr(b, f"{name}_q") if b.use_int8 else getattr(b, name)
        scale = getattr(b, f"{name}_scale").to(dtype) if b.use_int8 else None
        cols = q.shape[1]
        step = max(1, BLOCK // cols)
        if self._buf is None or self._buf.numel() < min(step, q.shape[0]) * cols or self._buf.dtype != dtype:
            self._buf = torch.empty(max(BLOCK, cols), dtype=dtype)
        for i in range(0, q.shape[0], step):
            part = q[i:i + step]
            view = self._buf[:part.numel()].view(part.shape)
            view.copy_(part)
            yield slice(i, i + part.shape[0]), view, scale

    def _w_x(self, b, name, x):                             # W @ x
        out = x.new_empty((getattr(b, f"{name}_q" if b.use_int8 else name).shape[0], x.shape[1]))
        for sl, w, scale in self._blocks(b, name, x.dtype):
            torch.mm(w, x, out=out[sl])
            if scale is not None:
                out[sl] *= scale[sl].unsqueeze(1)
        return out

    def _wt_x(self, b, name, x):                            # W^T @ x
        q = getattr(b, f"{name}_q" if b.use_int8 else name)
        out = x.new_zeros((q.shape[1], x.shape[1]))
        for sl, w, scale in self._blocks(b, name, x.dtype):
            out.addmm_(w.t(), x[sl] if scale is None else x[sl] * scale[sl].unsqueeze(1))
        return out

    def _x_w(self, x, b, name):                             # x @ W
        q = getattr(b, f"{name}_q" if b.use_int8 else name)
        out = x.new_zeros((x.shape[0], q.shape[1]))
        for sl, w, scale in self._blocks(b, name, x.dtype):
            out.addmm_(x[:, sl] if scale is None else x[:, sl] * scale[sl], w)
        return out

    def _x_wt(self, x, b, name):                            # x @ W^T
        q = getattr(b, f"{name}_q" if b.use_int8 else name)
        out = x.new_empty((x.shape[0], q.shape[0]))
        for sl, w, scale in self._blocks(b, name, x.dtype):
            out[:, sl] = x @ w.t()
            if scale is not None:
                out[:, sl] *= scale[sl]
        return out

    @torch.no_grad()
    def _fold(self, e: _Entry) -> Dict[str, torch.Tensor]:
        b = e.branch
        wi, wo = b.in_bridge.weight, b.out_bridge.weight
        gin, gout = wi.requires_grad, wo.requires_grad
        if e.kind in ("swiglu", "situ"):
            mats = {"g": (self._w_x(b, "gate", wi), self._need(e, "g")), "u": (self._w_x(b, "up", wi), self._need(e, "u")), "d": (self._x_w(wo, b, "down"), self._need(e, "d"))}
        elif e.kind == "matrix_proj":
            mats = {"g": (self._w_x(b, "weight", wi), self._need(e, "g"))}
        else:
            mats = {"m": (self._x_w(wo, b, "weight") @ wi, self._need(e, "m"))}
        return {k: v.requires_grad_(need) for k, (v, need) in mats.items()}

    def pending(self) -> bool:
        return any(t.grad is not None for e in self.entries for t in e.mats.values())

    def _artifact_inputs(self, e: _Entry):
        b = e.branch
        values = {"in_bridge": b.in_bridge.weight, "out_bridge": b.out_bridge.weight}
        for name in self._names(e):
            if b.use_int8:
                values[name + "_q"] = getattr(b, name + "_q")
                values[name + "_scale"] = getattr(b, name + "_scale")
            else:
                values[name] = getattr(b, name)
        metadata = {"kind": e.kind, "compute_dtype": str(self.compute_dtype), "format": "bridge-fold-v1"}
        return values, metadata

    def _current(self, e: _Entry) -> Dict[str, torch.Tensor]:
        key = self._key(e)
        if key != e.key:
            if any(t.grad is not None for t in e.mats.values()):
                raise RuntimeError("bridge weights changed while folded gradients are pending; call unfold() before updating")
            if self.artifact_store is None:
                mats = self._fold(e)
            else:
                inputs, metadata = self._artifact_inputs(e)
                artifact_key = generate_key(inputs, metadata)
                cached = self.artifact_store.get(artifact_key, key_tensors=inputs, metadata=metadata)
                if cached is None:
                    mats = self._fold(e)
                    self.artifact_store.put(artifact_key, mats, metadata, key_tensors=inputs)
                else:
                    device = e.branch.in_bridge.weight.device
                    mats = {name: tensor.to(device=device).requires_grad_(self._need(e, name)) for name, tensor in cached.items()}
            e.key, e.mats = key, mats
        return e.mats

    @torch.no_grad()
    def unfold(self) -> None:
        """Add the bridge gradients implied by the folded gradients to the bridge parameters and drop the folded cache."""
        for e in self.entries:
            if not any(t.grad is not None for t in e.mats.values()):
                e.key, e.mats = None, {}
                continue
            if self._key(e) != e.key:
                raise RuntimeError("bridge weights changed between backward and unfold")
            b = e.branch
            wi, wo = b.in_bridge.weight, b.out_bridge.weight
            gi = go = None
            if e.kind in ("swiglu", "situ"):
                for k, name in (("g", "gate"), ("u", "up")):
                    g = e.mats[k].grad
                    if g is not None:
                        part = self._wt_x(b, name, g)
                        gi = part if gi is None else gi + part
                    self._add_peer_grad(e, name, g @ wi.t())
                if e.mats["d"].grad is not None:
                    go = self._x_wt(e.mats["d"].grad, b, "down")
                self._add_peer_grad(e, "down", wo.t() @ e.mats["d"].grad)
            elif e.kind == "matrix_proj":
                if e.mats["g"].grad is not None:
                    gi = self._wt_x(b, "weight", e.mats["g"].grad)
                self._add_peer_grad(e, "weight", e.mats["g"].grad @ wi.t())
            else:
                gm = e.mats["m"].grad
                if gm is not None:
                    self._add_peer_grad(e, "weight", wo.t() @ gm @ wi.t())
                    if wi.requires_grad:
                        gi = self._wt_x(b, "weight", wo.t() @ gm)
                    if wo.requires_grad:
                        go = gm @ self._w_x(b, "weight", wi).t()
            for p, grad in ((wi, gi), (wo, go)):
                if grad is not None and p.requires_grad:
                    p.grad = grad if p.grad is None else p.grad + grad
            e.key, e.mats = None, {}

    # ------------------------------------------------------------------------------------------ forward
    def _peer(self, kind: str, x: torch.Tensor, *mats: torch.Tensor) -> torch.Tensor:
        if self.compute_dtype is not None:
            x, mats = x.to(self.compute_dtype), tuple(m.to(self.compute_dtype) for m in mats)
        if kind == "swiglu":
            g, u, d = mats
            return F.linear(F.silu(F.linear(x, g)) * F.linear(x, u), d)
        if kind == "situ":
            g, u, d = mats
            return F.linear(situ(F.linear(x, g), F.linear(x, u), SITU_BETA, SITU_LINEAR_BETA), d)
        return F.linear(x, mats[0])

    def _forward(self, e: _Entry, x: torch.Tensor) -> torch.Tensor:
        b = e.branch
        m = self._current(e)
        mats = (m["g"], m["u"], m["d"]) if e.kind in ("swiglu", "situ") else (m["m" if e.kind == "slice" else "g"],)
        if self.activation_checkpoint and torch.is_grad_enabled():
            y = checkpoint(self._peer, e.kind, x, *mats, use_reentrant=False)
        else:
            y = self._peer(e.kind, x, *mats)
        y = y.to(x.dtype)
        if e.kind == "matrix_proj":
            y = b.out_bridge(F.silu(y))
        return b.branch_scale * b.branch_norm(y)


def arithmetic(model: nn.Module, tokens: int, d_model: Optional[int] = None) -> Dict[str, float]:
    """Multiply add counts for the branch path only, from the tensor shapes (not a timing): dense versus folded, per forward and per training step
    of `tokens` tokens. Training counts backward as twice the forward for the weights that need gradients, plus fold and unfold."""
    dense = folded = fold = unfold = frozen = bridge = 0
    for b in (m for m in model.modules() if isinstance(m, HeterogeneousPeerBranch)):
        kind = branch_kind(b)
        d, i, mid, o = b.in_bridge.in_features, b.in_dim, b.mid_dim, b.out_dim
        br = d * i + o * d
        bridge += br
        if kind in ("swiglu", "situ"):
            frozen += 2 * i * mid + mid * o
            folded += 3 * mid * d
            fold += 2 * mid * i * d + d * o * mid
            unfold += 2 * mid * i * d + d * o * mid
        elif kind == "matrix_proj":
            frozen += i * o
            folded += 2 * o * d
            fold += o * i * d
            unfold += o * i * d
        elif kind == "slice":
            frozen += i * o
            folded += d * d
            fold += d * o * i + d * i * d
            unfold += 2 * (d * d * o) + 2 * (o * i * d)
        else:                                               # norm_spectral: elementwise frozen vector, not folded
            frozen += i
            folded += br + i
    dense = frozen + bridge
    step_dense = tokens * (2 * frozen + 3 * bridge)          # forward, input gradient through frozen, input and weight gradient through bridges
    step_folded = tokens * 3 * folded + fold + unfold
    return {"branch_forward_dense_per_token": float(dense), "branch_forward_folded_per_token": float(folded), "frozen_per_token": float(frozen),
            "bridge_per_token": float(bridge), "fold_once": float(fold), "unfold_once": float(unfold),
            "step_dense": float(step_dense), "step_folded": float(step_folded), "forward_ratio": dense / folded, "step_ratio": step_dense / step_folded}
