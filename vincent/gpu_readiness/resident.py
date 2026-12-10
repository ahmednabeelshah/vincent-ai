"""GPU-resident placement for the RTX PRO 6000 optimized profile, on top of the unchanged V7 runtime.

ResidentRuntime(V7MemoryRuntime) changes placement only:
  * prepare() runs the validated V5/V7 prepare UNCHANGED (FP32 endpoint write with SHA-256 readback, adapter
    construction and every count/dtype check), then moves the two FP32 endpoint tensors (the same values) to the GPU
    and routes embedding / head on the GPU. The head stays FP32, so the loss math is unchanged.
  * the AdamW masters and moments live on the GPU (`torch.optim.AdamW`, foreach=False, fused=False: the same
    single-tensor algorithm the CPU path runs). Gradients still leave the model through the validated per-parameter
    hook; _update moves each to its master's device.
  * activation offload defaults to off (checkpointed inputs stay on the GPU).

placement_equivalence() is the live check (gate 10): on ONE loaded model and the same batch and seed it computes
gradients with the validated CPU placement twice (reference + control: GPU nondeterminism) and once with the GPU
placement, then compares one AdamW step on CPU vs GPU masters from identical gradients. On CPU (the tests) every arm is
bitwise equal; on a GPU the FP32 matmuls of the head run on a different device, so the criterion is a relative L2
bound or a multiple of the control difference (configs/rtx6000/rtx6000_optimized.yaml: equivalence).
"""
from __future__ import annotations

import types
from typing import Any, Dict, Optional, Sequence, Tuple

import torch
from torch.nn import functional as F

from vincent.quant.training.v7_memory import V7MemoryRuntime

GiB = 2 ** 30


class ResidentRuntime(V7MemoryRuntime):
    def __init__(self, locked: Dict[str, Any], *, endpoints: str = "gpu_fp32", optimizer: str = "gpu_fp32_adamw",
                 defer_move: bool = False, **kw: Any):
        if endpoints not in ("gpu_fp32", "disk_fp32_cpu") or optimizer not in ("gpu_fp32_adamw", "cpu_fp32_adamw"):
            raise ValueError("endpoints gpu_fp32|disk_fp32_cpu, optimizer gpu_fp32_adamw|cpu_fp32_adamw")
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
        if self.endpoint_placement == "gpu_fp32" and move_endpoints:
            self.move_endpoints()
        return model, tok

    def move_endpoints(self) -> Dict[str, Any]:
        if self.endpoints_resident:
            return self.record["resident_endpoints"]
        embed, head = self.embed, self.head
        for m in (embed, head):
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

        embed.forward = types.MethodType(embedding_forward, embed)
        head.forward = types.MethodType(head_forward, head)
        if any(p.device != self.device or p.dtype != torch.float32 or p.requires_grad
               for m in (embed, head) for p in m.parameters()):
            raise RuntimeError("resident endpoint placement or precision mismatch")
        self.endpoints_resident = True
        info = {"device": str(self.device), "dtype": "float32",
                "bytes": sum(m.weight.numel() * 4 for m in (embed, head)), "memory": self.snapshot()}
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
        for m in (self.embed, self.head):
            w = m.weight
            m.weight = torch.nn.Parameter(w.detach().to("cpu", copy=True), requires_grad=False)
            del w
        attach_frozen_endpoint_routes(self.embed, self.head, self.device)
        self.endpoints_resident = False
        if self.cuda:
            torch.cuda.empty_cache()
        self.probe("after_restore_cpu_endpoints")
        return {"restored": "cpu"}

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
                              control_multiplier: float = 4.0, max_loss_abs_diff: float = 1e-4) -> Dict[str, Any]:
        """Must be called after prepare(move_endpoints=False). Leaves the endpoints resident afterwards."""
        if self.endpoints_resident:
            raise RuntimeError("placement_equivalence needs the validated CPU placement first "
                               "(prepare(move_endpoints=False))")
        tf32 = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        try:
            ref, l_ref = self._gradients(model, ids, labels, segments, seed)
            ctl, l_ctl = self._gradients(model, ids, labels, segments, seed)
            self.move_endpoints()
            res, l_res = self._gradients(model, ids, labels, segments, seed)
        finally:
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32
        control, resident = self._diff(ref, ctl), self._diff(ref, res)
        bound = max(max_relative_l2, control_multiplier * control["relative_l2"])
        grads_ok = resident["relative_l2"] <= bound and abs(l_ref - l_res) <= max_loss_abs_diff
        opt = self._optimizer_equivalence(ref, lr=lr, weight_decay=weight_decay, max_relative_l2=max_relative_l2)
        out = {"passed": bool(grads_ok and opt["passed"]), "gradient_bound": bound,
               "loss": {"reference": l_ref, "control": l_ctl, "resident": l_res},
               "control": control, "resident": resident, "optimizer": opt,
               "bitwise_equal": resident["bitwise_equal_tensors"] == resident["tensors"] and opt["bitwise_equal"]}
        self.record["placement_equivalence"] = out
        return out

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
