"""GPU-resident placement for the RTX PRO 6000 optimized profile, on top of the unchanged V7 runtime.

ResidentRuntime(V7MemoryRuntime) changes placement only:
  * prepare() runs the validated V5/V7 prepare UNCHANGED (FP32 endpoint write with SHA-256 readback, adapter
    construction and every count/dtype check), then applies the endpoint placement:
      gpu_embed_cpu_head (the optimized profile): the FP32 embedding moves to the GPU (a row gather: bitwise the same
                          values); the FP32 output head and the loss stay on the validated CPU route.
      gpu_fp32           (diagnostic only): both endpoints on the GPU. NOT gradient-equivalent on the NF4/BF16 base:
                          see below.
      disk_fp32_cpu      : the validated placement unchanged.

Why the head stays on the CPU (GPU run 99030978833817, gate 10 in V8): with the head on the GPU, the adapter gradients
differed from the validated placement by relative L2 0.0127 (limit 1e-3); the control repeat was bitwise; 448/896
tensors were equal, and those are exactly the lora_A gradients, which are zero at initialisation (B = 0) in every
arm. The GPU head is not wrong: ANY change of rounding in the FP32 head (CPU vs GPU GEMM, or a more exact float64
accumulation) reaches the decoder backward, where every NF4 projection casts its input and gradient to BF16; a
rounding flip there changes an element by ~2^-8 and cascades through the layers to the BF16 noise floor. Reproduced
on CPU (tests/test_resident_head_rounding.py): with bitsandbytes-like BF16 projections, a correctly rounded head
moves the gradients by 2e-3 at 16 tiny layers while the loss stays identical. No placement that changes the head's
arithmetic can meet the 1e-3 bound, so the optimized profile keeps the head (and only the head) where it was
validated, and the check passes bitwise.
  * the AdamW masters and moments live on the GPU (`torch.optim.AdamW`, foreach=False, fused=False: the same
    single-tensor algorithm the CPU path runs). Gradients still leave the model through the validated per-parameter
    hook; _update moves each to its master's device.
  * activation offload defaults to off (checkpointed inputs stay on the GPU).

placement_equivalence() is the live check (gate 10 and the V8 notebook): on ONE loaded model and the same batch and
seed it computes gradients with the validated placement twice (reference + control: GPU nondeterminism) and once with
the profile's placement, then compares one AdamW step on CPU vs GPU masters from identical gradients. The criterion
(configs/rtx6000/rtx6000_optimized.yaml: equivalence) is unchanged: relative L2 <= 1e-3, or within 4x a NONZERO
control difference, and loss within 1e-4. FP32 matmuls run as IEEE FP32 (TF32 off) during the check and, for any
GPU-resident FP32 endpoint, during training too. noise_floor=True also measures how far a rounding-level change of
the head's gradient moves the adapter gradients on THIS model (diagnostic only, never part of the criterion).
"""
from __future__ import annotations

import contextlib
import types
from typing import Any, Dict, Iterator, Optional, Sequence, Tuple

import torch
from torch.nn import functional as F

from vincent.quant.training.v7_memory import V7MemoryRuntime

GiB = 2 ** 30
ENDPOINT_PLACEMENTS = ("gpu_embed_cpu_head", "gpu_fp32", "disk_fp32_cpu")


def _matmul_precision_state() -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    m = torch.backends.cuda.matmul
    for k in ("fp32_precision", "allow_tf32"):
        try:
            out[k] = getattr(m, k)
        except Exception as e:                      # mixed legacy/new API use raises on read in torch >= 2.9
            out[k] = f"unreadable: {type(e).__name__}"
    return out


@contextlib.contextmanager
def ieee_fp32() -> Iterator[Dict[str, Any]]:
    """FP32 matmuls as IEEE FP32 (no TF32) for the duration; restored afterwards. Uses the new precision API where
    torch has it (mixing it with the legacy flags raises in torch >= 2.9), the legacy flags otherwise."""
    m, c = torch.backends.cuda.matmul, torch.backends.cudnn
    if hasattr(m, "fp32_precision"):
        prev = (m.fp32_precision, getattr(getattr(c, "conv", None), "fp32_precision", None))
        m.fp32_precision = "ieee"
        if prev[1] is not None:
            c.conv.fp32_precision = "ieee"
        try:
            yield _matmul_precision_state()
        finally:
            m.fp32_precision = prev[0]
            if prev[1] is not None:
                c.conv.fp32_precision = prev[1]
    else:
        prev = (m.allow_tf32, c.allow_tf32)
        m.allow_tf32 = c.allow_tf32 = False
        try:
            yield _matmul_precision_state()
        finally:
            m.allow_tf32, c.allow_tf32 = prev


class _ScaleGrad(torch.autograd.Function):
    """Identity forward; backward multiplies the incoming gradient by a fixed factor tensor (the noise-floor probe)."""

    @staticmethod
    def forward(ctx, x, factor):
        ctx.save_for_backward(factor)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        (factor,) = ctx.saved_tensors
        return g * factor.to(device=g.device, dtype=g.dtype), None


class ResidentRuntime(V7MemoryRuntime):
    def __init__(self, locked: Dict[str, Any], *, endpoints: str = "gpu_embed_cpu_head", optimizer: str = "gpu_fp32_adamw",
                 defer_move: bool = False, **kw: Any):
        if endpoints not in ENDPOINT_PLACEMENTS or optimizer not in ("gpu_fp32_adamw", "cpu_fp32_adamw"):
            raise ValueError(f"endpoints {'|'.join(ENDPOINT_PLACEMENTS)}, optimizer gpu_fp32_adamw|cpu_fp32_adamw")
        kw.setdefault("activation_offload", False)
        super().__init__(locked, **kw)
        self.endpoint_placement, self.optimizer_placement = endpoints, optimizer
        self.endpoints_resident = False
        self.defer_move = bool(defer_move)        # staged validation: prepare keeps the validated placement first

    # ------------------------------------------------------------------ prepare: validated path, then move
    def prepare(self, model, tok, lora_dropout: float, *, move_endpoints: Optional[bool] = None, **kw):
        model, tok = super().prepare(model, tok, lora_dropout, **kw)
        if move_endpoints is None:
            move_endpoints = not self.defer_move
        if move_endpoints:
            self.move_endpoints()
        return model, tok

    def _moved(self) -> Tuple[Any, ...]:
        return {"gpu_fp32": (self.embed, self.head), "gpu_embed_cpu_head": (self.embed,),
                "disk_fp32_cpu": ()}[self.endpoint_placement]

    def move_endpoints(self) -> Dict[str, Any]:
        """Apply the profile's endpoint placement (idempotent). Values are copied, never recomputed."""
        if self.endpoints_resident:
            return self.record["resident_endpoints"]
        embed, head = self.embed, self.head
        moved = self._moved()
        for m in moved:
            w = m.weight
            if w.device.type != "cpu" or w.dtype != torch.float32 or w.requires_grad:
                raise RuntimeError("expected the validated frozen FP32 CPU endpoint before the move")
            m.weight = torch.nn.Parameter(w.detach().to(self.device, copy=True), requires_grad=False)
            del w

        def embedding_forward(m, ids):
            return F.embedding(ids.to(m.weight.device), m.weight, m.padding_idx, m.max_norm, m.norm_type,
                               m.scale_grad_by_freq, m.sparse)

        def head_forward(m, hidden):
            return F.linear(hidden.to(device=m.weight.device, dtype=m.weight.dtype), m.weight, m.bias)

        if embed in moved:
            embed.forward = types.MethodType(embedding_forward, embed)
        if head in moved:
            head.forward = types.MethodType(head_forward, head)
        if any(p.device != self.device or p.dtype != torch.float32 or p.requires_grad
               for m in moved for p in m.parameters()):
            raise RuntimeError("resident endpoint placement or precision mismatch")
        if head not in moved and (head.weight.device.type != "cpu" or head.weight.dtype != torch.float32
                                  or head.weight.requires_grad):
            raise RuntimeError("the output head must stay on the validated frozen FP32 CPU route")
        self.endpoints_resident = True
        info = {"placement": self.endpoint_placement, "device": str(self.device), "dtype": "float32",
                "moved": [("embed_tokens" if m is embed else "lm_head") for m in moved],
                "head_device": str(head.weight.device),
                "bytes": sum(m.weight.numel() * 4 for m in moved), "memory": self.snapshot()}
        self.record["resident_endpoints"] = info
        self.probe("after_resident_endpoints")
        self.guard()
        return info

    def restore_cpu_endpoints(self) -> Dict[str, Any]:
        """Back to the validated placement (FP32 CPU endpoints, V5 routes) with the same values; used by the staged
        validation so the baseline stress runs on the validated placement after the equivalence check."""
        from vincent.quant.training.v5_offload import attach_frozen_endpoint_routes
        if not self.endpoints_resident:
            return {"already": "cpu"}
        for m in self._moved():
            w = m.weight
            m.weight = torch.nn.Parameter(w.detach().to("cpu", copy=True), requires_grad=False)
            del w
        attach_frozen_endpoint_routes(self.embed, self.head, self.device)
        self.endpoints_resident = False
        if self.cuda:
            torch.cuda.empty_cache()
        self.probe("after_restore_cpu_endpoints")
        return {"restored": "cpu"}

    # ------------------------------------------------------------------ loss: IEEE FP32 wherever a GPU head runs
    def _loss(self, model, x, y, kw):
        if self.endpoints_resident and self.head.weight.device.type != "cpu":
            with ieee_fp32():                       # the check ran without TF32; training must match it
                return super()._loss(model, x, y, kw)
        return super()._loss(model, x, y, kw)

    # ------------------------------------------------------------------ optimizer on the device
    def v5_make_optimizer(self, model, lr: float, weight_decay: float):
        if self.optimizer_placement == "cpu_fp32_adamw":
            return super().v5_make_optimizer(model, lr, weight_decay)
        self._same_model(model)
        self.release_optimizer()
        masters = {name: torch.nn.Parameter(p.detach().clone(), requires_grad=True) for name, p in self.named_params}
        opt = torch.optim.AdamW(list(masters.values()), lr=lr, betas=(0.9, 0.999), eps=1e-8,
                                weight_decay=weight_decay, foreach=False, fused=False)
        self.cpu_params, self.opt = masters, opt          # attribute name kept: V5 helpers index it by name
        self.record["optimizer_plan"] = {"algorithm": "AdamW", "device": str(self.device), "lr": lr,
                                         "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": weight_decay,
                                         "clip_global_norm": self.grad_clip, "master_dtype": "float32",
                                         "master_bytes": self.grad_bytes, "micro_batch": 1, "accumulation": 1}
        self.guard()
        return opt

    def _update(self, optimizer, grads: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        if self.optimizer_placement == "cpu_fp32_adamw":
            return super()._update(optimizer, grads)
        import time
        started = time.perf_counter()
        self.guard()
        masters = self.cpu_params
        if set(grads) != set(masters):
            raise RuntimeError("incomplete gradient set")
        for name, p in masters.items():
            p.grad = grads[name].to(p.device, non_blocking=False)
        norm = float(torch.nn.utils.clip_grad_norm_(list(masters.values()), self.grad_clip, foreach=False,
                                                    error_if_nonfinite=True))
        optimizer.step()
        changed = 0
        with torch.no_grad():
            for name, p in self.named_params:
                w = masters[name]
                if not bool(torch.isfinite(w).all()):
                    raise RuntimeError("nonfinite updated adapter: " + name)
                if not torch.equal(w, p.detach().to(w.device)):
                    changed += 1
                p.copy_(w, non_blocking=False)
        optimizer.zero_grad(set_to_none=True)
        grads.clear()
        self.guard()
        if changed == 0:
            raise RuntimeError("optimizer made no parameter changes")
        if len(optimizer.state) != len(masters):
            raise RuntimeError("incomplete AdamW state")
        return {"clip_norm": norm, "changed_tensors": changed, "state_entries": len(optimizer.state),
                "update_seconds": time.perf_counter() - started, "optimizer_device": str(self.device)}

    # ------------------------------------------------------------------ gate 10: live placement equivalence
    def placement_equivalence(self, model, ids: Sequence[int], labels: Sequence[int],
                              segments: Optional[Sequence[int]] = None, *, seed: int = 8401, lr: float = 2e-5,
                              weight_decay: float = 0.01, max_relative_l2: float = 1e-3,
                              control_multiplier: float = 4.0, max_loss_abs_diff: float = 1e-4,
                              noise_floor: bool = False) -> Dict[str, Any]:
        """Must be called after prepare(move_endpoints=False). Leaves the endpoints in the profile placement."""
        if self.endpoints_resident:
            raise RuntimeError("placement_equivalence needs the validated CPU placement first "
                               "(prepare(move_endpoints=False))")
        with ieee_fp32() as precision:
            ref, l_ref = self._gradients(model, ids, labels, segments, seed)
            ctl, l_ctl = self._gradients(model, ids, labels, segments, seed)
            floor = self._noise_floor(model, ids, labels, segments, seed, ref) if noise_floor else None
            self.move_endpoints()
            res, l_res = self._gradients(model, ids, labels, segments, seed)
        control, resident = self._diff(ref, ctl), self._diff(ref, res)
        zero = sorted(n for n, g in ref.items() if not bool(g.any()))
        resident["zero_reference_tensors"] = len(zero)
        resident["nonzero_bitwise_equal_tensors"] = sum(1 for n in ref if n not in set(zero)
                                                        and torch.equal(ref[n], res[n]))
        bound = max_relative_l2 if control["relative_l2"] == 0 else \
            max(max_relative_l2, control_multiplier * control["relative_l2"])
        grads_ok = resident["relative_l2"] <= bound and abs(l_ref - l_res) <= max_loss_abs_diff
        opt = self._optimizer_equivalence(ref, lr=lr, weight_decay=weight_decay, max_relative_l2=max_relative_l2)
        out = {"passed": bool(grads_ok and opt["passed"]), "gradient_bound": bound,
               "bound_source": "absolute" if bound == max_relative_l2 else "control",
               "placement": {"endpoints": self.endpoint_placement, "optimizer": self.optimizer_placement,
                             "activation_offload": bool(getattr(self, "offload_info", None)
                                                        and any(w.enabled for w in self.offload_info["wrappers"]))},
               "head_device": str(self.head.weight.device), "matmul_precision": precision,
               "loss": {"reference": l_ref, "control": l_ctl, "resident": l_res},
               "control": control, "resident": resident, "optimizer": opt,
               "bitwise_equal": resident["bitwise_equal_tensors"] == resident["tensors"] and opt["bitwise_equal"]}
        if floor is not None:
            out["noise_floor"] = floor
        self.record["placement_equivalence"] = out
        return out

    def _noise_floor(self, model, ids, labels, segments, seed: int, ref: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        """Validated placement, with the head's gradient dL/dh scaled elementwise by 1 +/- 2^-22 (a rounding-level
        change, as any other correct FP32 head implementation makes): how far the adapter gradients move on this
        model. Diagnostic only: it explains a failed check, it never widens the bound."""
        from vincent.quant.training import v5_offload as V5
        original = V5.supervised_head_loss

        def perturbed(hidden, y, weight, chunk=V5.LOSS_CHUNK_TOKENS):
            g = torch.Generator().manual_seed(seed)
            sign = torch.randint(0, 2, hidden.shape, generator=g).float().mul_(2).sub_(1)
            factor = 1.0 + sign * 2.0 ** -22
            return original(_ScaleGrad.apply(hidden, factor), y, weight, chunk)

        V5.supervised_head_loss = perturbed
        try:
            per, loss = self._gradients(model, ids, labels, segments, seed)
        finally:
            V5.supervised_head_loss = original
        d = self._diff(ref, per)
        return {"relative_l2": d["relative_l2"], "bitwise_equal_tensors": d["bitwise_equal_tensors"],
                "tensors": d["tensors"], "loss": loss,
                "perturbation": "dL/dh x (1 +/- 2^-22), validated placement",
                "meaning": "adapter-gradient change from a rounding-level change in the FP32 head on this model"}

    def _optimizer_equivalence(self, grads: Dict[str, torch.Tensor], *, lr: float, weight_decay: float,
                               max_relative_l2: float) -> Dict[str, Any]:
        """One clipped AdamW step from identical weights and gradients: CPU masters vs device masters."""
        arms = []                                   # by position: both arms are "cpu" in CPU tests
        w0 = self.named_params_dict()
        for dev in ("cpu", str(self.device)):
            ps = {n: torch.nn.Parameter(p.detach().to(dev, copy=True)) for n, p in self.named_params}
            opt = torch.optim.AdamW(list(ps.values()), lr=lr, betas=(0.9, 0.999), eps=1e-8,
                                    weight_decay=weight_decay, foreach=False, fused=False)
            for n, p in ps.items():
                p.grad = grads[n].to(dev, copy=True)
            torch.nn.utils.clip_grad_norm_(list(ps.values()), self.grad_clip, foreach=False, error_if_nonfinite=True)
            opt.step()
            arms.append({n: p.detach().to("cpu", copy=True) for n, p in ps.items()})
            del opt, ps
        a, b = arms
        d = self._diff({n: a[n] - w0[n] for n in a}, {n: b[n] - w0[n] for n in b})
        return {"passed": d["relative_l2"] <= max_relative_l2, "update_relative_l2": d["relative_l2"],
                "bitwise_equal": all(torch.equal(a[n], b[n]) for n in a), "tensors": d["tensors"]}

    def named_params_dict(self) -> Dict[str, torch.Tensor]:
        return {n: p.detach().to("cpu") for n, p in self.named_params}


def runtime_for_profile(profile: Dict[str, Any], locked: Dict[str, Any], **kw: Any):
    """The runtime a profile names, with the profile's stop fraction and placement. Unknown runtimes refused."""
    pl, lim = profile["placement"], profile["limits"]
    kw.setdefault("vram_stop_fraction", lim["vram_stop_fraction"])
    kw.setdefault("activation_offload", bool(pl["activation_offload"]))
    if profile["runtime"] == "v7_memory":
        if pl["endpoints"] != "disk_fp32_cpu" or pl["optimizer"] != "cpu_fp32_adamw":
            raise ValueError("v7_memory runtime implements only the validated offload placement")
        return V7MemoryRuntime(locked, **kw)
    if profile["runtime"] == "resident":
        return ResidentRuntime(locked, endpoints=pl["endpoints"], optimizer=pl["optimizer"], **kw)
    raise ValueError(f"unknown runtime {profile['runtime']!r}")


__all__ = ["ResidentRuntime", "runtime_for_profile"]
