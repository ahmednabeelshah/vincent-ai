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
import time
import hashlib
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from .kimi_situ_expansion import situ
from .vincent_native.architecture import HeterogeneousPeerBranch

SITU_BETA, SITU_LINEAR_BETA = 4.0, 25.0          # the only values kimi_situ_expansion.branch_factory accepts
FOLDABLE = ("situ", "swiglu", "matrix_proj", "slice")
BLOCK = 1 << 23                                     # elements per dequantization block (32 MiB of fp32), the best of 2^17 to 2^23


def branch_kind(b: HeterogeneousPeerBranch) -> str:
    cls = type(b).__name__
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
    def __init__(
        self,
        model: nn.Module,
        *,
        compute_dtype: Optional[torch.dtype] = None,
        activation_checkpoint: bool = False,
        install: bool = True,
        gemm_backend: Optional[object] = None,
    ):
        """Compile exact bridge products.

        install=True preserves the training-time monkey-patched path.
        install=False creates a read-only inference compiler: model modules and
        state_dict are never modified, and compiled branch calls use forward_branch.
        """
        self.compute_dtype, self.activation_checkpoint = compute_dtype, activation_checkpoint
        self._install_forward = bool(install)
        if gemm_backend is not None and not callable(gemm_backend):
            raise TypeError("gemm_backend must be callable or None")
        self.gemm_backend = gemm_backend
        self.portable_gemm_calls = 0
        self.portable_gemm_failures = 0
        self.entries: List[_Entry] = []
        self._by_id = {}
        self._buf: Optional[torch.Tensor] = None
        self._branch_signatures = {}
        self._signature_source_keys = {}
        self._duplicate_signatures = set()
        self._activation_cache = {}
        self.branch_cse_hits = 0
        self.duplicate_branch_candidates = 0
        self.duplicate_matrix_bytes = 0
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
        self._by_id = {id(e.branch): e for e in self.entries}
        if self._install_forward:
            for e in self.entries:
                e.branch.forward = types.MethodType(lambda _self, x, _e=e: self._forward(_e, x), e.branch)

    @staticmethod
    def _tensor_signature(t: torch.Tensor):
        v = t.detach().contiguous().cpu()
        digest = hashlib.sha256()
        digest.update(str(v.dtype).encode("ascii"))
        digest.update(repr(tuple(v.shape)).encode("ascii"))
        digest.update(v.view(torch.uint8).numpy().tobytes())
        return (str(v.dtype), tuple(v.shape), digest.hexdigest()), v.numel() * v.element_size()

    def _branch_signature(self, e: _Entry, mats) -> tuple:
        signatures = tuple((name, self._tensor_signature(value)[0])
                           for name, value in sorted(mats.items()))
        tail = ()
        if e.kind == "matrix_proj":
            tail = (("out_bridge", self._tensor_signature(e.branch.out_bridge.weight)[0]),)
        return e.kind, signatures, tail

    def begin_forward(self) -> None:
        """Begin a new layer-stack forward; identical subexpressions may be reused only within it."""
        self._activation_cache.clear()

    def prepare(self) -> Dict[str, float]:
        """Compile operators, exactly deduplicate identical matrices, and index reusable branch subexpressions."""
        started = time.perf_counter()
        total_bytes = unique_bytes = duplicate_matrix_bytes = duplicate_matrix_count = 0
        canonical = {}
        grouped = {}
        self._branch_signatures.clear()
        self._signature_source_keys.clear()
        self._duplicate_signatures.clear()
        for e in self.entries:
            mats = self._current(e)
            total_bytes += sum(t.numel() * t.element_size() for t in mats.values())
            for name, tensor in list(mats.items()):
                signature, nbytes = self._tensor_signature(tensor)
                if signature in canonical:
                    duplicate_matrix_count += 1
                    duplicate_matrix_bytes += nbytes
                    e.mats[name] = canonical[signature]
                else:
                    canonical[signature] = tensor
                    unique_bytes += nbytes
            sig = self._branch_signature(e, e.mats)
            self._branch_signatures[id(e.branch)] = sig
            self._signature_source_keys[id(e.branch)] = e.key
            grouped[sig] = grouped.get(sig, 0) + 1
        self._duplicate_signatures = {sig for sig, count in grouped.items() if count > 1}
        self.duplicate_branch_candidates = sum(count - 1 for count in grouped.values() if count > 1)
        self.duplicate_matrix_bytes = duplicate_matrix_bytes
        return {
            "folded_branches": len(self.entries),
            "folded_bytes": total_bytes,
            "unique_folded_bytes": unique_bytes,
            "duplicate_matrix_count": duplicate_matrix_count,
            "duplicate_matrix_bytes": duplicate_matrix_bytes,
            "duplicate_branch_groups": len(self._duplicate_signatures),
            "duplicate_branch_candidates": self.duplicate_branch_candidates,
            "fold_compile_seconds": time.perf_counter() - started,
            "portable_gemm_calls": self.portable_gemm_calls,
            "portable_gemm_failures": self.portable_gemm_failures,
            "portable_gemm_backend": getattr(self.gemm_backend, "backend", None),
        }

    def close(self) -> None:
        if self._install_forward:
            for e in self.entries:
                e.branch.__dict__.pop("forward", None)
        for e in self.entries:
            e.key, e.mats = None, {}
        self._by_id.clear()
        self._branch_signatures.clear()
        self._signature_source_keys.clear()
        self._duplicate_signatures.clear()
        self._activation_cache.clear()
        self._buf = None

    def forward_branch(self, branch: nn.Module, x: torch.Tensor) -> torch.Tensor:
        """Run a compiled branch; reuse an identical raw subexpression within the same stack forward."""
        entry = self._by_id.get(id(branch))
        if entry is None:
            return branch(x)
        sig = self._branch_signatures.get(id(branch))
        if (sig is None or sig not in self._duplicate_signatures or
                self._signature_source_keys.get(id(branch)) != self._key(entry)):
            return self._apply(entry, x)
        x_key = (id(x), getattr(x, "_version", None), tuple(x.shape), x.dtype, x.device.type)
        cache_key = (x_key, sig)
        if cache_key in self._activation_cache:
            self.branch_cse_hits += 1
            raw = self._activation_cache[cache_key]
        else:
            raw = self._raw_apply(entry, x)
            self._activation_cache[cache_key] = raw
        b = entry.branch
        return b.branch_scale * b.branch_norm(raw)

    # ------------------------------------------------------------------------------------------ fold and unfold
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
            mats = {"g": (self._w_x(b, "gate", wi), gin), "u": (self._w_x(b, "up", wi), gin), "d": (self._x_w(wo, b, "down"), gout)}
        elif e.kind == "matrix_proj":
            mats = {"g": (self._w_x(b, "weight", wi), gin)}
        else:
            left = self._x_w(wo, b, "weight")
            folded = None
            if (e.kind == "slice" and self.gemm_backend is not None
                    and left.device.type == "cpu" and wi.device.type == "cpu"
                    and left.dtype == torch.float32 and wi.dtype == torch.float32):
                try:
                    folded = self.gemm_backend(left.contiguous(), wi.contiguous())
                    if (not isinstance(folded, torch.Tensor) or folded.device.type != "cpu"
                            or folded.dtype != torch.float32
                            or tuple(folded.shape) != (left.shape[0], wi.shape[1])):
                        raise RuntimeError("portable GEMM returned an invalid output")
                    self.portable_gemm_calls += 1
                except Exception:
                    self.portable_gemm_failures += 1
                    folded = None
            if folded is None:
                folded = left @ wi
            mats = {"m": (folded, gin or gout)}
        if self._install_forward:
            return {k: v.requires_grad_(need) for k, (v, need) in mats.items()}
        # Inference compilation is detached and remains safe inside inference_mode().
        return {k: v for k, (v, _) in mats.items()}

    def pending(self) -> bool:
        return any(t.grad is not None for e in self.entries for t in e.mats.values())

    def _current(self, e: _Entry) -> Dict[str, torch.Tensor]:
        key = self._key(e)
        if key != e.key:
            if any(t.grad is not None for t in e.mats.values()):
                raise RuntimeError("bridge weights changed while folded gradients are pending; call unfold() before updating")
            e.key, e.mats = key, self._fold(e)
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
                if e.mats["d"].grad is not None:
                    go = self._x_wt(e.mats["d"].grad, b, "down")
            elif e.kind == "matrix_proj":
                if e.mats["g"].grad is not None:
                    gi = self._wt_x(b, "weight", e.mats["g"].grad)
            else:
                gm = e.mats["m"].grad
                if gm is not None:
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

    def _raw_apply(self, e: _Entry, x: torch.Tensor) -> torch.Tensor:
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
        return y

    def _apply(self, e: _Entry, x: torch.Tensor) -> torch.Tensor:
        b = e.branch
        y = self._raw_apply(e, x)
        return b.branch_scale * b.branch_norm(y)

    def _forward(self, e: _Entry, x: torch.Tensor) -> torch.Tensor:
        return self._apply(e, x)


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
