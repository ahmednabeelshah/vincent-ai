"""Device boundary for the verified FP32 learning-control trainer.

No submission, persistence, new objective or native quality claim. The caller
must have a separately reviewed and authorized private workload. The CPU trainer
and its source pins are unchanged. GPU capacity and numerical parity are not
established by the CPU contract suite.
"""
from __future__ import annotations

import os
import resource
import time

import torch
from torch import nn

from . import lowmem as LM


def admit_a10g(min_free_bytes: int) -> dict:
    """Local device check only; never a substitute for provider/free admission."""
    if os.environ.get("GITHUB_ACTIONS") == "true" or os.environ.get("VINCENT_CPU_PROFILE") == "github-public":
        raise RuntimeError("private GPU workload only")
    if min_free_bytes <= 0:
        raise ValueError("positive reviewed memory requirement required")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("exactly one admitted CUDA device required")
    if "A10G" not in torch.cuda.get_device_name(0):
        raise RuntimeError("A10G required; no device fallback")
    free, total = torch.cuda.mem_get_info(0)
    if free < min_free_bytes:
        raise MemoryError("insufficient GPU headroom")
    if torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32:
        raise RuntimeError("disable TF32 before FP32 qualification")
    return {"free_bytes": free, "total_bytes": total, "cuda_devices": 1}


def model_device(model: nn.Module) -> torch.device:
    params = list(model.parameters())
    if not params:
        raise ValueError("model has no parameters")
    dev = params[0].device
    if dev.type not in ("cpu", "cuda"):
        raise ValueError("unsupported device")
    if any(t.device != dev for t in (*params, *model.buffers())):
        raise ValueError("mixed model devices")
    if any(p.requires_grad and p.dtype != torch.float32 for p in params):
        raise ValueError("FP32 trainable reference required")
    return dev


class DeviceEncoder:
    """Move a batch, not the tokenizer or its data cache, onto the model device."""
    def __init__(self, encoder, device):
        self.encoder = encoder
        self.device = torch.device(device)

    def __getattr__(self, name):
        return getattr(self.encoder, name)

    def batch(self, *args, **kw):
        batch = self.encoder.batch(*args, **kw)
        if not isinstance(batch, (tuple, list)) or not all(isinstance(t, torch.Tensor) for t in batch):
            raise TypeError("expected a tensor batch")
        return tuple(t.to(self.device) for t in batch)


class CpuMetricView(nn.Module):
    """Reuse existing CPU evaluation code without CPU/GPU label mismatch.

    Copies logits only, in inference mode. Use bounded evaluation batches.
    This is a compatibility path, not a claimed GPU evaluation optimization.
    """
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.device = model_device(model)
        self.max_seq_len = model.max_seq_len

    def forward(self, ids, **kw):
        if torch.is_grad_enabled() or self.model.training:
            raise RuntimeError("evaluation view is read only, eval/no_grad required")
        kw = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in kw.items()}
        return {"logits": self.model(ids.to(self.device), **kw)["logits"].detach().cpu()}


class DeviceLowMemTrainer(LM.LowMemTrainer):
    """Same FP32 AdamW, clipping, schedule and CE/router objective.

    choice_aux is deliberately excluded: the native matched study did not
    qualify it, and the old implementation builds its targets on CPU.
    No automatic changes to trainable tensor ownership.
    """
    def __init__(self, model, encoder, **kw):
        self.device = model_device(model)
        if kw.get("choice_aux", 0.0) != 0.0:
            raise ValueError("unqualified choice_aux objective is not supported")
        if kw.get("aux_mode", "exact") != "exact":
            raise ValueError("exact router objective required")
        if not any(p.requires_grad for p in model.parameters()):
            raise ValueError("no trainable tensors")
        super().__init__(model, DeviceEncoder(encoder, self.device), **kw)

    def _backward(self, tasks, rots):
        loss = super()._backward(tasks, rots)
        active = [p.grad for p in self.params if p.grad is not None]
        if not active or not bool(torch.stack([torch.isfinite(g).all() for g in active]).all()):
            raise FloatingPointError("missing or nonfinite gradients; no optimizer step")
        return loss

    def timed_step(self, tasks, total: int) -> dict:
        """Synchronized timing including transfers and optimizer; no persistence."""
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        start = time.monotonic()
        loss = self.step(tasks, total)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        out = {"steps": self.step_count, "loss": float(loss),
               "elapsed_s": time.monotonic() - start,
               "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}
        if self.device.type == "cuda":
            out.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(self.device),
                       peak_reserved_bytes=torch.cuda.max_memory_reserved(self.device))
        return out
