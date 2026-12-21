"""Low memory exact training step for the native model on a small CPU host.

Why: autograd saves the dequantized fp32 copy of every frozen int8 peer and expansion weight for the backward pass. On the full size
fixture that is 129 tensors, 1.93 GiB, 62 percent of everything saved for backward at batch 4 and 192 tokens (measured, see
experiments/learning_control/results/lowmem_verification_20261221.json). Two exact remedies, neither changes the objective, the trainable
scope, the optimizer or the effective batch size:

1. recompute: a custom autograd function for the frozen int8 matmul saves only references to the existing int8 buffers (the weight is
   frozen, so not even the input is needed) and calls the existing dequantize_int8_per_channel again in backward. The forward
   arithmetic is the same operation as before and the input gradient is the same matmul, so results are bitwise identical.
   checkpoint: the alternative that reuses torch.utils.checkpoint (as vincent/training/tinylm.py does) per branch, kept for comparison.
2. micro batches: gradients are accumulated over micro batches with weights that make the sum equal the full batch loss exactly
   (token CE by valid token count, choice loss by row count, router aux loss with the global top1 fraction from one no grad pass).

fp32 only. No autocast, no bf16: the owner asked for the fp32 optimizer reference and bf16 quality is unmeasured.
"""
from __future__ import annotations

import types
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from vincent.neural_fusion.kimi_situ_expansion import situ
from vincent.neural_fusion.vincent_native.alignment_and_compression import dequantize_int8_per_channel
from vincent.neural_fusion.vincent_native.architecture import HeterogeneousPeerBranch

from . import control as C

MODES = ("off", "recompute", "checkpoint")
SITU_BETA, SITU_LINEAR_BETA = 4.0, 25.0          # the only values kimi_situ_expansion.branch_factory accepts


class Int8Linear(torch.autograd.Function):
    """y = x @ dequant(q, scale).T with the frozen int8 weight dequantized again in backward instead of saved."""

    @staticmethod
    def forward(ctx, x, q, scale):
        ctx.save_for_backward(q, scale)          # the existing int8 buffers, no copy; the input is not needed because the weight is frozen
        ctx.x_dtype = x.dtype
        return F.linear(x, dequantize_int8_per_channel(q, scale, dtype=x.dtype))

    @staticmethod
    def backward(ctx, grad_out):
        q, scale = ctx.saved_tensors
        w = dequantize_int8_per_channel(q, scale, dtype=ctx.x_dtype)
        return grad_out.matmul(w), None, None


def _lin(b: HeterogeneousPeerBranch, name: str, v: torch.Tensor) -> torch.Tensor:
    if b.use_int8:
        return Int8Linear.apply(v, getattr(b, f"{name}_q"), getattr(b, f"{name}_scale"))
    return F.linear(v, b._get_weight(name, v.dtype))


def recompute_forward(b: HeterogeneousPeerBranch, x: torch.Tensor) -> torch.Tensor:
    """The same arithmetic as each branch class forward, with Int8Linear in place of F.linear(v, dequantized weight)."""
    cls = type(b).__name__
    v = b.in_bridge(x)
    if cls == "SiTUBranch":
        y = _lin(b, "down", situ(_lin(b, "gate", v), _lin(b, "up", v), SITU_BETA, SITU_LINEAR_BETA))
    elif cls == "LinearSliceBranch":
        y = _lin(b, "weight", v)
    elif cls == "HeterogeneousPeerBranch":
        if b.kind == "swiglu_expert":
            y = _lin(b, "down", F.silu(_lin(b, "gate", v)) * _lin(b, "up", v))
        elif b.kind == "matrix_proj":
            y = F.silu(_lin(b, "weight", v))
        elif b.kind == "norm_spectral":
            y = F.silu(v * b._get_weight("norm_weight", x.dtype))
        else:
            raise ValueError(f"unsupported branch kind {b.kind}")
    else:
        raise ValueError(f"unsupported branch class {cls}")      # fail closed: never silently skip an unknown block type
    return b.branch_scale * b.branch_norm(b.out_bridge(y))


def enable(model: torch.nn.Module, mode: str = "recompute") -> int:
    """Install the low memory forward on every peer and expansion branch of the model. Returns the number of branches changed."""
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode}")
    disable(model)
    if mode == "off":
        return 0
    n = 0
    for m in model.modules():
        if isinstance(m, HeterogeneousPeerBranch):
            if mode == "recompute":
                m.forward = types.MethodType(recompute_forward, m)
            else:
                orig = type(m).forward
                m.forward = (lambda x, _m=m, _o=orig: checkpoint(_o, _m, x, use_reentrant=False))
            n += 1
    return n


def disable(model: torch.nn.Module) -> int:
    n = 0
    for m in model.modules():
        if isinstance(m, HeterogeneousPeerBranch) and "forward" in m.__dict__:
            del m.__dict__["forward"]
            n += 1
    return n


def peer_branches(model: torch.nn.Module) -> List[HeterogeneousPeerBranch]:
    return [m for m in model.modules() if isinstance(m, HeterogeneousPeerBranch)]


class LowMemTrainer(C.ControlTrainer):
    """ControlTrainer whose backward runs over micro batches. Optimizer, lr schedule, clipping, rng and the loss definition are inherited."""

    def __init__(self, model, enc, *, micro_bs: int = 1, aux_mode: str = "exact", branch_mode: str = "recompute", **kw):
        if kw.get("pcgrad_groups", 0) > 1:
            raise ValueError("PCGrad is not supported by the low memory trainer")
        if aux_mode not in ("exact", "local"):
            raise ValueError("aux_mode must be exact or local")
        super().__init__(model, enc, **kw)
        self.micro_bs, self.aux_mode = max(1, int(micro_bs)), aux_mode
        self.branch_mode = branch_mode
        self.branches_changed = enable(model, branch_mode)

    # ------------------------------------------------------------------------------------------ helpers
    def _layers(self):
        return list(self.model.base.layers)

    def _router_hooks(self, sink: List):
        hooks = []
        for i, layer in enumerate(self._layers()):
            if layer.num_peers > 1:
                hooks.append(layer.router.register_forward_hook(lambda _m, _i, out, i=i: sink.append((i, out))))
        return hooks

    @torch.no_grad()
    def _global_top1(self, x: torch.Tensor, chunks: Sequence[slice]) -> Dict[int, torch.Tensor]:
        """Fraction of all (row, position) tokens whose router argmax is each peer, per layer. Equals the top1 term of the full batch."""
        counts: Dict[int, torch.Tensor] = {}
        for sl in chunks:
            sink: List = []
            hooks = self._router_hooks(sink)
            try:
                self.model(x[sl])
            finally:
                for h in hooks:
                    h.remove()
            for i, logits in sink:
                probs = F.softmax(logits, dim=-1)
                oh = F.one_hot(probs.argmax(dim=-1), num_classes=probs.shape[-1]).float().sum(dim=(0, 1))
                counts[i] = counts.get(i, 0) + oh
        n_tok = float(x.shape[0] * x.shape[1])
        return {i: c / n_tok for i, c in counts.items()}

    # ------------------------------------------------------------------------------------------ the step
    def _backward(self, tasks, rots) -> float:
        x, y, w, lp = self.enc.batch(tasks, rots)
        B = x.shape[0]
        use_w = self.enc.answer_weight != 1.0
        valid = y[:, 1:] != -100
        den_all = (w[:, 1:] * valid).sum().clamp_min(1e-8) if use_w else valid.sum().clamp_min(1)
        n_choice = int((lp > 0).sum())
        chunks = [slice(i, min(i + self.micro_bs, B)) for i in range(0, B, self.micro_bs)]
        layers = self._layers()
        # one chunk: the local top1 fraction already is the global one, so the exact aux term needs no extra pass
        top1g = self._global_top1(x, chunks) if (self.aux_mode == "exact" and len(chunks) > 1) else None
        total = 0.0
        for sl in chunks:
            sink: List = []
            hooks = self._router_hooks(sink) if top1g is not None else []
            try:
                out = self.model(x[sl], labels=y[sl], token_weights=w[sl] if use_w else None)
            finally:
                for h in hooks:
                    h.remove()
            frac = (sl.stop - sl.start) / B
            den_m = (w[sl, 1:] * valid[sl]).sum() if use_w else valid[sl].sum()
            loss = out["ce_loss"] * (den_m / den_all) if float(den_m) > 0 else out["ce_loss"] * 0.0
            if top1g is None:
                aux = out["aux_loss"] * frac                    # exact for one chunk, a local approximation of the router aux term for aux_mode local
            else:
                aux = x.new_zeros((), dtype=torch.float32)
                for i, logits in sink:
                    mean_prob = F.softmax(logits, dim=-1).mean(dim=(0, 1))
                    aux = aux + layers[i].num_peers * torch.sum(mean_prob * top1g[i])
                aux = aux / max(len(layers), 1) * frac
            loss = loss + 0.01 * aux                            # aux_loss_coef default of ControlLM.forward
            if self.choice_aux > 0 and n_choice > 0:
                rows_m = int((lp[sl] > 0).sum())
                if rows_m:
                    loss = loss + self.choice_aux * C.choice_loss(out["logits"], x[sl], lp[sl], self.enc.letter_ids) * (rows_m / n_choice)
            if not torch.isfinite(loss):
                raise ValueError("non-finite training loss")
            loss.backward()
            total += float(loss.detach())
        return total
