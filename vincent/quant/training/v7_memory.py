"""V7 memory runtime: the V5/V6 A10G disk-offload path with allocator, activation and measurement changes motivated by
the owner-run V6 failure (runs/gpu_smoke/quant_32b_a10_v6_stress_fail_20261209.json).

V6 stopped in the 1024-token stress test with "reserved VRAM exceeds stop fraction" and recorded NO stress
measurement (the guard raised inside RT.stress before anything was written). What the exit JSON does show, before the
first training step (`diagnose_v6_failure` derives each figure from that file):

* after the embedding / lm_head moved to CPU FP32, allocated fell by 2.898 GiB (exactly the two BF16 endpoints,
  2 x 151,936 x 5,120 x 2 bytes) while reserved stayed at 18.695 GiB and free device memory did not change, although
  `torch.cuda.empty_cache()` ran after each endpoint: the freed blocks sat inside a segment that still held live
  weights, so the caching allocator could not return them. transformers' `caching_allocator_warmup` reserves one
  allocation of roughly the model size before loading, so the weights share very few large segments (hypothesis
  consistent with the numbers; the segment layout itself was not recorded);
* after the adapter (2 GiB FP32 LoRA) reserved was 19.154 GiB with 17.068 GiB allocated: 2.086 GiB cached but unused,
  and only 0.700 GiB between reserved and the 19.854 GiB limit (0.90 x 22.06 GiB);
* the analytic activation model below puts one 1024-token step at ~1.7 GiB above the adapter state (checkpointed layer
  inputs 0.625 GiB + one layer's recompute ~0.7 GiB + dequant/gradient transients ~0.4 GiB), i.e. ~18.8 GiB allocated:
  under the limit as allocations, over it as reservations once the 2.09 GiB of unusable cache is added.

V7 changes (all numerically exact unless stated):

1. allocator: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` set before CUDA initialises (`configure_allocator`).
   Expandable segments map memory in pages that `empty_cache` can unmap individually, so freed endpoint blocks are
   returned; whether segments really are expandable is read back from `torch.cuda.memory_snapshot()`;
2. cache release after `prepare` (endpoints offloaded + adapter built) and before the stress test;
3. hard cap: `torch.cuda.set_per_process_memory_fraction(VRAM_STOP_FRACTION)` from `prepare` onward, so the
   allocator frees cached blocks and retries before it would reserve past the 0.90 limit (an allocation that still does
   not fit is an OutOfMemoryError, captured with the allocator's own numbers) - the limit itself is unchanged;
4. activation offload of the checkpointed decoder-layer inputs to host memory (`OffloadedCheckpoint`; 64 x 1024 x 5120
   BF16 = 0.625 GiB at 1024 tokens). Values are copied bit for bit; a zero-size tensor on the compute device is passed
   to the checkpoint function as an RNG anchor, because torch.utils.checkpoint only stashes/restores the CUDA RNG of
   devices it sees among the tensor ARGUMENTS - without it, LoRA dropout masks would differ between the forward pass
   and the recompute and the gradients would be silently wrong. CPU tests prove bitwise gradient equality; the
   notebook re-checks it on the GPU (`activation_offload_equivalence`) against the run-to-run nondeterminism of the
   same model before any training step, and stops if it does not hold;
5. measurement: exact byte counts at every phase (`cuda_memory_probe`: allocated/reserved/peaks, device free/used,
   inactive split bytes, alloc retries, OOM count, segment count, expandable segments, largest free block), a
   per-decoder-layer forward / backward / recompute peak profile (`LayerMemoryProfiler`, interval peaks from
   torch.cuda peak counters that are reset at every event; the guard keeps the true peak across resets with
   `PeakTracker`), optional allocator history (`torch.cuda.memory._record_memory_history`) dumped to the checkpoint
   destination, and `capture_failure` on EVERY exception the runtime raises (load, prepare, guard, train step,
   evaluation, generation, stress): written to the exit JSON and as a JSON file in the checkpoint destination, with the
   allocator's out-of-memory message parsed into numbers.

Considered and NOT done: BF16 GPU copies of the LoRA weights with FP32 CPU masters (would save ~1 GiB) - it changes the
forward/backward numerics (not gradient-equivalent), and checkpoints would have to be written from the masters; with
the exact changes above the analytic budget fits, so the recipe stays FP32 LoRA. Qwen3-32B, NF4, rank 64 / alpha 128
on 448 targets, 1024 tokens and the 0.90 limit are unchanged.

Nothing here has been executed on a GPU by this repository. CPU tests: tests/test_quant_v7_memory.py.
"""
from __future__ import annotations

import gc
import json
import math
import os
import re
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

from vincent.quant.training.v5_offload import (GiB, MiB, V5OffloadRuntime, host_memory, install_gradient_offload,
                                               summarize_gradients, supervised_tokens)

ALLOC_CONF_V7 = "expandable_segments:True"
V6_FAILURE_RECORD = "runs/gpu_smoke/quant_32b_a10_v6_stress_fail_20261209.json"
QWEN3_32B = {"layers": 64, "hidden": 5120, "intermediate": 25600, "heads": 64, "kv_heads": 8, "head_dim": 128,
             "vocab": 151_936}


# ====================================================================================================================
# 1. Allocator configuration (must run before CUDA initialises)
# ====================================================================================================================
def _parse_conf(conf: str) -> Dict[str, str]:
    out = {}
    for part in (conf or "").split(","):
        part = part.strip()
        if part:
            k, _, v = part.partition(":")
            out[k.strip()] = v.strip()
    return out


def configure_allocator(conf: str = ALLOC_CONF_V7, environ: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """Merge `conf` into PYTORCH_CUDA_ALLOC_CONF. The caching allocator reads the variable once, when CUDA initialises:
    call this in the first notebook cell, before anything allocates on the GPU. A value the environment already sets
    differently for the same key is refused (the run would not be the configuration it records). If CUDA is already
    initialised the runtime setter is tried and the record says so (`applied_via`)."""
    env = os.environ if environ is None else environ
    before = env.get("PYTORCH_CUDA_ALLOC_CONF", "")
    have, want = _parse_conf(before), _parse_conf(conf)
    clash = {k: (have[k], v) for k, v in want.items() if k in have and have[k] != v}
    if clash:
        raise ValueError(f"PYTORCH_CUDA_ALLOC_CONF already sets {clash} differently; refusing to override silently")
    merged = {**have, **want}
    after = ",".join(f"{k}:{v}" for k, v in merged.items())
    initialised = bool(torch.cuda.is_available() and torch.cuda.is_initialized())
    env["PYTORCH_CUDA_ALLOC_CONF"] = after
    applied_via = "environment (before CUDA initialisation)"
    if initialised:
        try:
            torch.cuda.memory._set_allocator_settings(conf)
            applied_via = "torch.cuda.memory._set_allocator_settings (CUDA was already initialised)"
        except Exception as e:  # pragma: no cover - depends on the torch build
            applied_via = f"NOT applied: CUDA already initialised and runtime setter failed ({type(e).__name__})"
    return {"requested": conf, "env_before": before or None, "env_after": after,
            "cuda_initialised_before": initialised, "applied_via": applied_via}


def allocator_state() -> Dict[str, Any]:
    """What the allocator is configured with now (environment) and, if CUDA has allocated, whether its segments are
    actually expandable (read from memory_snapshot: the evidence, not the request)."""
    out: Dict[str, Any] = {"env": os.environ.get("PYTORCH_CUDA_ALLOC_CONF") or None}
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        try:
            segs = torch.cuda.memory_snapshot()
            out["segments"] = len(segs)
            out["expandable_segments"] = sum(1 for s in segs if s.get("is_expandable"))
        except Exception as e:  # pragma: no cover
            out["snapshot_error"] = f"{type(e).__name__}: {e}"
    return out


# ====================================================================================================================
# 2. Exact measurements
# ====================================================================================================================
_STAT_KEYS = ("allocated_bytes.all.current", "allocated_bytes.all.peak", "reserved_bytes.all.current",
              "reserved_bytes.all.peak", "active_bytes.all.current", "active_bytes.all.peak",
              "inactive_split_bytes.all.current", "inactive_split_bytes.all.peak", "requested_bytes.all.current",
              "num_alloc_retries", "num_ooms", "num_device_alloc", "num_device_free", "num_sync_all_streams",
              "segment.all.current", "segment.large_pool.current", "segment.small_pool.current",
              "reserved_bytes.large_pool.current", "reserved_bytes.small_pool.current", "oversize_allocations.current")


def segment_summary(snapshot: Sequence[Dict[str, Any]], top: int = 5) -> Dict[str, Any]:
    """From torch.cuda.memory_snapshot() segments: count, expandable count, total/allocated/free bytes inside segments,
    the largest free (inactive) block - the biggest allocation that fits without growing the reservation - and the
    largest segments. Pure function (CPU-tested with synthetic snapshots)."""
    sizes, free_blocks, alloc_in, total, expandable = [], [], 0, 0, 0
    for s in snapshot:
        size = int(s.get("total_size", 0))
        total += size
        sizes.append(size)
        expandable += 1 if s.get("is_expandable") else 0
        alloc_in += int(s.get("allocated_size", 0))
        for b in s.get("blocks", []):
            if b.get("state") == "inactive":
                free_blocks.append(int(b.get("size", 0)))
    return {"segments": len(snapshot), "expandable_segments": expandable, "segment_bytes": total,
            "allocated_in_segments_bytes": alloc_in, "free_in_segments_bytes": total - alloc_in,
            "free_blocks": len(free_blocks), "largest_free_block_bytes": max(free_blocks, default=0),
            "largest_segments_bytes": sorted(sizes, reverse=True)[:top]}


def cuda_memory_probe(device: Any = None, detail: bool = True) -> Dict[str, Any]:
    """Exact allocator and device numbers in BYTES (GiB alongside for reading). CPU-only builds return a marker."""
    if not (torch.cuda.is_available() and torch.cuda.is_initialized()):
        return {"cuda": False, "ts": time.time()}
    dev = torch.device(device) if device is not None else torch.device("cuda", torch.cuda.current_device())
    torch.cuda.synchronize(dev)
    free, total = torch.cuda.mem_get_info(dev)
    alloc, res = torch.cuda.memory_allocated(dev), torch.cuda.memory_reserved(dev)
    out: Dict[str, Any] = {
        "cuda": True, "ts": time.time(), "allocated_bytes": alloc, "reserved_bytes": res,
        "max_allocated_bytes": torch.cuda.max_memory_allocated(dev), "max_reserved_bytes": torch.cuda.max_memory_reserved(dev),
        "device_free_bytes": free, "device_total_bytes": total, "device_used_bytes": total - free,
        "cached_unused_bytes": res - alloc, "fragmentation": (res - alloc) / res if res else 0.0,
        "non_pytorch_device_bytes": (total - free) - res}
    stats = torch.cuda.memory_stats(dev)
    out["stats"] = {k: stats.get(k) for k in _STAT_KEYS if k in stats}
    if detail:
        try:
            out["segments"] = segment_summary(torch.cuda.memory_snapshot())
        except Exception as e:  # pragma: no cover
            out["segments"] = {"error": f"{type(e).__name__}: {e}"}
    out["gib"] = {k[:-6]: round(v / GiB, 4) for k, v in out.items() if k.endswith("_bytes") and isinstance(v, int)}
    return out


_OOM_PATTERNS = {
    "tried_to_allocate": r"Tried to allocate ([\d.]+ [KMGT]?i?B)",
    "total_capacity": r"total capacity of ([\d.]+ [KMGT]?i?B)",
    "device_free": r"of which ([\d.]+ [KMGT]?i?B) is free",
    "allocated_by_pytorch": r"([\d.]+ [KMGT]?i?B) is allocated by PyTorch",
    "reserved_unallocated": r"([\d.]+ [KMGT]?i?B) is reserved by PyTorch but unallocated",
    "process_in_use": r"this process has ([\d.]+ [KMGT]?i?B) memory in use",
    "allowed_by_fraction": r"([\d.]+ [KMGT]?i?B) allowed",
}
_UNITS = {"B": 1, "KiB": 2 ** 10, "MiB": 2 ** 20, "GiB": 2 ** 30, "TiB": 2 ** 40, "KB": 1e3, "MB": 1e6, "GB": 1e9}


def parse_oom_message(text: str) -> Dict[str, Any]:
    """Numbers from the caching allocator's out-of-memory message (bytes; rounded as torch prints them)."""
    out: Dict[str, Any] = {}
    for k, pat in _OOM_PATTERNS.items():
        m = re.search(pat, text or "")
        if m:
            num, unit = m.group(1).split()
            out[k + "_bytes"] = int(float(num) * _UNITS.get(unit, 1))
    out["is_oom"] = bool(re.search(r"out of memory", text or "", re.I))
    return out


def failure_capture(stage: str, exc: BaseException, device: Any = None, **extra: Any) -> Dict[str, Any]:
    """Memory state AT the failure: call it inside the `except` clause, before the exception (whose traceback keeps
    the failing frames and their tensors alive) is released."""
    msg = f"{type(exc).__name__}: {exc}"
    cap = {"stage": stage, "error": msg[:2000], "error_type": type(exc).__name__,
           "is_out_of_memory": isinstance(exc, getattr(torch, "OutOfMemoryError", ())) or "out of memory" in msg.lower(),
           "oom": parse_oom_message(msg), "memory": cuda_memory_probe(device, detail=True),
           "host": _host_safe(), "traceback_tail": traceback.format_exception(type(exc), exc, exc.__traceback__)[-6:],
           "allocator": allocator_state()}
    cap.update(extra)
    return cap


def _host_safe() -> Dict[str, Any]:
    try:
        h = host_memory()
        return {k: h[k] for k in ("estimated_reclaim_aware_available_bytes", "estimated_reclaim_aware_available_gib")
                if k in h}
    except Exception as e:  # pragma: no cover
        return {"error": f"{type(e).__name__}: {e}"}


class PeakTracker:
    """True peak reserved / allocated bytes across torch.cuda.reset_peak_memory_stats() calls made by the layer
    profiler: the maximum over intervals of each interval's peak is the peak of their union (exact)."""

    def __init__(self, cuda: bool):
        self.cuda = cuda
        self.carried_reserved = self.carried_allocated = 0

    def carry_and_reset(self) -> Tuple[int, int]:
        if not self.cuda:
            return 0, 0
        pa, pr = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
        self.carried_allocated = max(self.carried_allocated, pa)
        self.carried_reserved = max(self.carried_reserved, pr)
        torch.cuda.reset_peak_memory_stats()
        return pa, pr

    def reset(self) -> None:
        self.carried_reserved = self.carried_allocated = 0
        if self.cuda:
            torch.cuda.reset_peak_memory_stats()

    def peak_reserved(self) -> int:
        return max(self.carried_reserved, torch.cuda.max_memory_reserved()) if self.cuda else 0

    def peak_allocated(self) -> int:
        return max(self.carried_allocated, torch.cuda.max_memory_allocated()) if self.cuda else 0


# ====================================================================================================================
# 3. Per-decoder-layer activation profiler
# ====================================================================================================================
def decoder_layers(model) -> List[torch.nn.Module]:
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    layers = getattr(base.get_decoder(), "layers", None)
    if layers is None or len(layers) == 0:
        raise RuntimeError("decoder layers not found")
    return list(layers)


def _in_backward() -> bool:
    try:
        return torch._C._current_autograd_node() is not None
    except Exception:  # pragma: no cover
        return False


def _first_tensor(args: Sequence[Any], fn: Optional[Callable] = None) -> Optional[torch.Tensor]:
    if args and torch.is_tensor(args[0]):
        return args[0]
    kw = getattr(fn, "keywords", None) if fn is not None else None
    if isinstance(kw, dict):
        h = kw.get("hidden_states")
        if torch.is_tensor(h):
            return h
    for a in args:
        if torch.is_tensor(a):
            return a
    return None


class LayerMemoryProfiler:
    """Events per decoder layer: forward start/end (module hooks), backward start (gradient w.r.t. the layer output
    is ready) / backward end (gradient w.r.t. the layer input is ready) (tensor hooks), and recompute start/end (module
    hooks that fire again inside the backward pass when the checkpoint implementation calls the module; transformers
    versions differ).

    For gradient-checkpointed decoder layers (`use_reentrant=True` or `use_reentrant=False`, with or without
    `OffloadedCheckpoint`), reentrant `CheckpointFunction.forward` executes the inner `nn.Module.__call__` under
    `torch.no_grad()`, so tensors seen by module hooks have `requires_grad=False`. Wrapping each layer's
    `_gradient_checkpointing_func` attaches the tensor hooks to the real outer autograd input/output tensors without
    altering values, RNG state, or hook firing order; `_in_ckpt` prevents duplicate inner registrations while keeping
    module hooks active for uncheckpointed layers.

    At every event the interval peak since the previous event is read and the torch peak counters are reset
    (PeakTracker keeps the true overall peak). On CPU the events are recorded without numbers."""

    def __init__(self, model, peaks: PeakTracker, keep_events: int = 4096):
        self.peaks, self.cuda = peaks, peaks.cuda
        self.layers = decoder_layers(model)
        self.events: List[Dict[str, Any]] = []
        self.keep_events = keep_events
        self.step: Any = None
        self.handles = []
        self._in_ckpt: List[int] = [0] * len(self.layers)
        self._wrapped_ckpt: List[Tuple[torch.nn.Module, bool, Callable, Callable]] = []
        for i, layer in enumerate(self.layers):
            self.handles.append(layer.register_forward_pre_hook(self._pre(i), with_kwargs=True))
            self.handles.append(layer.register_forward_hook(self._post(i), with_kwargs=True, always_call=True))
            ckpt_fn = getattr(layer, "_gradient_checkpointing_func", None)
            if ckpt_fn is not None:
                had_attr = "_gradient_checkpointing_func" in layer.__dict__
                wrapped = self._wrap_checkpoint(i, ckpt_fn)
                layer._gradient_checkpointing_func = wrapped
                self._wrapped_ckpt.append((layer, had_attr, ckpt_fn, wrapped))

    def begin_step(self, step: Any) -> None:
        self.step = step
        self._event("step_begin", -1)

    def _event(self, kind: str, layer: int) -> None:
        ev: Dict[str, Any] = {"step": self.step, "kind": kind, "layer": layer}
        if self.cuda:
            pa, pr = self.peaks.carry_and_reset()
            ev.update(allocated=torch.cuda.memory_allocated(), reserved=torch.cuda.memory_reserved(),
                      interval_peak_allocated=pa, interval_peak_reserved=pr)
        if len(self.events) < self.keep_events:
            self.events.append(ev)

    def _register_backward_hook(self, tensor: Any, kind: str, layer: int) -> None:
        if torch.is_grad_enabled() and torch.is_tensor(tensor) and tensor.requires_grad:
            tensor.register_hook(lambda g, kind=kind, layer=layer: self._event(kind, layer))

    def _wrap_checkpoint(self, i: int, ckpt_fn: Callable) -> Callable:
        def wrapped(fn, *args, **kwargs):
            bwd = _in_backward()
            if not bwd:
                self._register_backward_hook(_first_tensor(args, fn), "backward_end", i)
            self._in_ckpt[i] += 1
            try:
                out = ckpt_fn(fn, *args, **kwargs)
            finally:
                self._in_ckpt[i] -= 1
            if not bwd:
                o = out[0] if isinstance(out, (tuple, list)) else out
                self._register_backward_hook(o, "backward_start", i)
            return out
        return wrapped

    def _pre(self, i):
        def hook(module, args, kwargs):
            bwd = _in_backward()
            self._event("recompute_start" if bwd else "forward_start", i)
            if not bwd and self._in_ckpt[i] == 0:
                h = args[0] if args else kwargs.get("hidden_states")
                self._register_backward_hook(h, "backward_end", i)
        return hook

    def _post(self, i):
        def hook(module, args, kwargs, out):
            bwd = _in_backward()
            # Non-reentrant checkpointing can stop recomputation early via an internal exception.
            # always_call closes that interval; a failed ordinary forward is not a completed forward.
            if not bwd and out is None:
                return
            self._event("recompute_end" if bwd else "forward_end", i)
            if not bwd and self._in_ckpt[i] == 0:
                o = out[0] if isinstance(out, (tuple, list)) else out
                self._register_backward_hook(o, "backward_start", i)
        return hook

    def close(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles = []
        for layer, had_attr, orig, wrapped in self._wrapped_ckpt:
            if getattr(layer, "_gradient_checkpointing_func", None) is wrapped:
                if had_attr:
                    layer._gradient_checkpointing_func = orig
                else:
                    delattr(layer, "_gradient_checkpointing_func")
        self._wrapped_ckpt = []

    def tail(self, n: int = 12) -> List[Dict[str, Any]]:
        return self.events[-n:]

    def summary(self) -> Dict[str, Any]:
        """Per layer: forward / backward (incl. recompute) peak allocated above the allocated bytes at the phase start,
        maximised over steps; plus the interval holding the overall peak reserved."""
        if not self.cuda:
            kinds: Dict[str, int] = {}
            for e in self.events:
                kinds[e["kind"]] = kinds.get(e["kind"], 0) + 1
            return {"cuda": False, "events": len(self.events), "event_kinds": kinds}
        per: Dict[int, Dict[str, int]] = {}
        open_fwd: Dict[Tuple[Any, int], int] = {}
        open_bwd: Dict[Tuple[Any, int], Tuple[int, int]] = {}
        worst = None
        prev = None
        bwd_peak_running: Dict[Tuple[Any, int], int] = {}
        for e in self.events:
            if prev is not None and (worst is None or e["interval_peak_reserved"] > worst["interval_peak_reserved"]):
                worst = {"after": {k: prev[k] for k in ("step", "kind", "layer")},
                         "before": {k: e[k] for k in ("step", "kind", "layer")},
                         "interval_peak_reserved": e["interval_peak_reserved"],
                         "interval_peak_allocated": e["interval_peak_allocated"]}
            for key in list(bwd_peak_running):
                bwd_peak_running[key] = max(bwd_peak_running[key], e["interval_peak_allocated"])
            k = (e["step"], e["layer"])
            if e["kind"] == "forward_start":
                open_fwd[k] = e["allocated"]
            elif e["kind"] == "forward_end" and k in open_fwd:
                d = per.setdefault(e["layer"], {"forward_peak_over_start": 0, "backward_peak_over_start": 0,
                                                "forward_retained": 0})
                d["forward_peak_over_start"] = max(d["forward_peak_over_start"], e["interval_peak_allocated"] - open_fwd[k])
                d["forward_retained"] = max(d["forward_retained"], e["allocated"] - open_fwd.pop(k))
            elif e["kind"] == "backward_start":
                open_bwd[k] = (e["allocated"], 0)
                bwd_peak_running[k] = 0
            elif e["kind"] == "backward_end" and k in open_bwd:
                start, _ = open_bwd.pop(k)
                peak = max(bwd_peak_running.pop(k, 0), e["interval_peak_allocated"])
                d = per.setdefault(e["layer"], {"forward_peak_over_start": 0, "backward_peak_over_start": 0,
                                                "forward_retained": 0})
                d["backward_peak_over_start"] = max(d["backward_peak_over_start"], peak - start)
            prev = e
        fw = [v["forward_peak_over_start"] for v in per.values()]
        bw = [v["backward_peak_over_start"] for v in per.values()]
        ret = [v["forward_retained"] for v in per.values()]
        return {"cuda": True, "events": len(self.events), "layers_seen": len(per),
                "max_forward_layer_peak_bytes": max(fw, default=0), "max_backward_layer_peak_bytes": max(bw, default=0),
                "sum_forward_retained_bytes": sum(ret), "max_forward_retained_bytes": max(ret, default=0),
                "overall_peak_interval": worst,
                "per_layer": {str(i): per[i] for i in sorted(per)}}


# ====================================================================================================================
# 4. Exact activation offload of the checkpointed decoder-layer inputs
# ====================================================================================================================
class OffloadedCheckpoint:
    """Wraps a decoder layer's `_gradient_checkpointing_func(fn, hidden, *rest)`: the checkpoint keeps a host copy of
    `hidden` instead of the device tensor, and the recomputed function copies it back. Exact: the copies are bitwise
    and their gradients are identity copies. `anchor` (zero-size, on the compute device) makes torch.utils.checkpoint
    stash and restore that device's RNG (it only considers devices of tensor arguments), so dropout masks in the
    recompute equal the forward pass. `enabled=False` passes straight through (used for the live equivalence check)."""

    def __init__(self, inner: Callable, host: str = "cpu"):
        self.inner, self.host = inner, host
        self.enabled = True
        self.calls = 0
        self.offloaded_bytes = 0

    def __call__(self, fn, *args):
        if not self.enabled or not args or not torch.is_tensor(args[0]):
            return self.inner(fn, *args)
        hidden, rest = args[0], args[1:]
        dev = hidden.device
        h_host = hidden.to(self.host, copy=True)
        anchor = torch.empty(0, device=dev)
        self.calls += 1
        self.offloaded_bytes += h_host.numel() * h_host.element_size()

        def run(h, _anchor, *r):
            return fn(h.to(dev, copy=True), *r)

        return self.inner(run, h_host, anchor, *rest)


def install_activation_offload(model) -> Dict[str, Any]:
    """Wrap the checkpoint function of every decoder layer (the modules transformers checkpoints; the top-level model
    also carries the attribute but does not call it). Refuses if checkpointing is not enabled on all of them."""
    wrapped, kwargs_seen = [], set()
    layers = decoder_layers(model)
    for name, m in ((str(i), layer) for i, layer in enumerate(layers)):
        f = getattr(m, "_gradient_checkpointing_func", None)
        if f is None or not getattr(m, "gradient_checkpointing", False):
            continue
        if isinstance(f, OffloadedCheckpoint):
            wrapped.append((name, m, f))
            continue
        kw = getattr(f, "keywords", None)
        kwargs_seen.add(json.dumps(kw, sort_keys=True, default=str) if kw is not None else "unknown")
        w = OffloadedCheckpoint(f)
        m._gradient_checkpointing_func = w
        wrapped.append((name, m, w))
    if len(wrapped) != len(layers):
        raise RuntimeError(f"{len(wrapped)}/{len(layers)} decoder layers are gradient-checkpointed: activation offload "
                           "needs gradient checkpointing on every layer")
    return {"modules": len(wrapped), "wrappers": [w for _, _, w in wrapped],
            "checkpoint_kwargs": sorted(kwargs_seen)}


def set_activation_offload(info: Optional[Dict[str, Any]], enabled: bool) -> None:
    for w in (info or {}).get("wrappers", []):
        w.enabled = bool(enabled)


# ====================================================================================================================
# 5. Analytic activation model and the V6 diagnosis
# ====================================================================================================================
def activation_memory_estimate(seq_len: int = 1024, arch: Optional[Dict[str, int]] = None, lora_rank: int = 64,
                               lora_dropout: float = 0.05, activation_offload: bool = False,
                               base_allocated_bytes: Optional[int] = None,
                               limit_bytes: Optional[int] = None) -> Dict[str, Any]:
    """Dominant GPU tensors of one checkpointed 1024-token training step on the V5 path (BF16 activations, FP32
    RMSNorm weights after prepare_model_for_kbit_training -> FP32 norm outputs, FP32 LoRA with FP32 input casts,
    NF4 weights dequantised to BF16 one projection at a time, loss head on the CPU). An ESTIMATE from the operations
    the modules perform, not a measurement; the profiler measures the same quantities on the GPU."""
    a = dict(QWEN3_32B, **(arch or {}))
    L, H, I = int(seq_len), a["hidden"], a["intermediate"]
    nh, nkv, hd, n = a["heads"], a["kv_heads"], a["head_dim"], a["layers"]
    bf, f32 = 2, 4
    boundary_layer = L * H * bf
    lora_in = (3 * H + nh * hd + 2 * H + I) * L           # q,k,v (each casts its own input), o, gate, up, down
    layer = {
        "rms_norms_fp32": 2 * (2 * L * H * f32),
        "qkv_outputs": L * (nh + 2 * nkv) * hd * bf,
        "qk_norm_fp32": L * (nh + nkv) * hd * f32,
        "rope_outputs": L * (nh + nkv) * hd * bf,
        "repeat_kv": 2 * L * nh * hd * bf,
        "attention_output_and_o_input": 2 * L * nh * hd * bf,
        "lora_inputs_fp32": lora_in * f32,
        "lora_dropout_masks": lora_in if lora_dropout > 0 else 0,
        "lora_a_outputs_fp32": 7 * L * lora_rank * f32,
        "mlp_gate_up_act_product": 4 * L * I * bf,
    }
    transients = {
        "nf4_dequantised_weight_bf16": I * H * bf,
        "residual_stream_gradients": 2 * L * H * f32,
        "mlp_intermediate_gradients": 2 * L * I * bf,
        "largest_lora_gradient_fp32": lora_rank * (I + H) * f32,
        "final_norm_and_last_hidden": L * H * (f32 + bf),
    }
    boundary_on_device = (2 if activation_offload else n) * boundary_layer
    per_layer = sum(layer.values())
    total = boundary_on_device + per_layer + sum(transients.values())
    out = {"seq_len": L, "arch": a, "lora_rank": lora_rank, "lora_dropout": lora_dropout,
           "activation_offload": activation_offload,
           "checkpoint_boundary_bytes_per_layer": boundary_layer, "checkpoint_boundaries_on_device_bytes": boundary_on_device,
           "checkpoint_boundaries_offloaded_bytes": (n - 2) * boundary_layer if activation_offload else 0,
           "one_layer_recompute_saved_bytes": per_layer, "one_layer_terms": layer, "transients": transients,
           "step_above_adapter_state_bytes": total, "step_above_adapter_state_gib": total / GiB,
           "note": "analytic estimate of dominant tensors; not an allocator measurement"}
    if base_allocated_bytes is not None:
        out["projected_peak_allocated_bytes"] = base_allocated_bytes + total
        out["projected_peak_allocated_gib"] = (base_allocated_bytes + total) / GiB
        if limit_bytes is not None:
            out["projected_headroom_to_limit_gib"] = (limit_bytes - base_allocated_bytes - total) / GiB
    return out


def diagnose_v6_failure(exit_json: Dict[str, Any]) -> Dict[str, Any]:
    """Figures behind the V6 stress failure, computed from the owner-run exit JSON (no assumptions beyond it)."""
    st = exit_json["stages"]
    load, off, ad = st["load"], st["offloaded"]["memory"], st["adapter"]["memory"]
    limit = load["limit_gib"]
    after_load = load["after_cache_release"]
    endpoint_bytes = 2 * QWEN3_32B["vocab"] * QWEN3_32B["hidden"] * 2
    freed = after_load["allocated_gib"] - off["allocated_gib"]
    released = after_load["reserved_gib"] - off["reserved_gib"]
    stress = st.get("stress_1024")
    est = activation_memory_estimate(1024, base_allocated_bytes=int(ad["allocated_gib"] * GiB),
                                     limit_bytes=int(limit * GiB))
    est_off = activation_memory_estimate(1024, activation_offload=True, base_allocated_bytes=int(ad["allocated_gib"] * GiB),
                                         limit_bytes=int(limit * GiB))
    findings = {
        "stopped_reason": exit_json.get("stopped_reason"),
        "stress_measurement_recorded": bool(stress),
        "limit_gib": limit,
        "load_transient_peak_reserved_gib": load["before_cache_release"]["peak_reserved_gib"],
        "load_cached_unused_after_release_gib": after_load["reserved_gib"] - after_load["allocated_gib"],
        "endpoint_offload_freed_allocated_gib": freed,
        "endpoint_bf16_bytes_gib": endpoint_bytes / GiB,
        "endpoint_offload_released_reserved_gib": released,
        "endpoint_offload_device_free_change_gib": off["free_gib"] - after_load["free_gib"],
        "adapter_allocated_gib": ad["allocated_gib"], "adapter_reserved_gib": ad["reserved_gib"],
        "adapter_cached_unused_gib": ad["reserved_gib"] - ad["allocated_gib"],
        "adapter_reserved_headroom_to_limit_gib": limit - ad["reserved_gib"],
        "adapter_allocated_headroom_to_limit_gib": limit - ad["allocated_gib"],
        "estimated_step_above_adapter_gib": est["step_above_adapter_state_gib"],
        "estimated_peak_allocated_gib": est["projected_peak_allocated_gib"],
        "estimated_peak_allocated_with_offload_gib": est_off["projected_peak_allocated_gib"],
        "estimated_peak_reserved_if_v6_cache_gap_persists_gib":
            est["projected_peak_allocated_gib"] + (ad["reserved_gib"] - ad["allocated_gib"]),
    }
    findings["endpoint_blocks_not_returned"] = abs(freed - endpoint_bytes / GiB) < 0.01 and abs(released) < 0.01
    findings["conclusion"] = (
        "fragmentation: the endpoint blocks freed by the offload (%.3f GiB) were not returned to the device; with "
        "%.3f GiB cached-but-unused after the adapter, the reservation had %.3f GiB left to the limit while one 1024-token "
        "step needs an estimated %.2f GiB of new allocations; allocations alone (est. %.2f GiB peak) fit under %.3f GiB. "
        "No per-step memory was recorded by V6, so this is the best-supported explanation, not a measurement."
        % (freed, findings["adapter_cached_unused_gib"], findings["adapter_reserved_headroom_to_limit_gib"],
           est["step_above_adapter_state_gib"], est["projected_peak_allocated_gib"], limit))
    return findings


# ====================================================================================================================
# 6. Runtime
# ====================================================================================================================
class V7MemoryRuntime(V5OffloadRuntime):
    """V5OffloadRuntime (the V5 functions verbatim, the V6 interface) plus the V7 memory changes. The V5 code path is
    called through `super()`; nothing of it is copied or edited."""

    def __init__(self, locked: Dict[str, Any], *, activation_offload: bool = True, profile_layers: bool = True,
                 memory_history_entries: int = 0, dump_dir: Optional[str] = None, cap_memory_fraction: bool = True,
                 allocator: Optional[Dict[str, Any]] = None, **kw):
        super().__init__(locked, **kw)
        self.activation_offload = bool(activation_offload)
        self.profile_layers = bool(profile_layers)
        self.memory_history_entries = int(memory_history_entries)
        self.cap_memory_fraction = bool(cap_memory_fraction)
        self.dump_dir = Path(dump_dir) if dump_dir else None
        self.peaks = PeakTracker(self.cuda)
        self.offload_info: Optional[Dict[str, Any]] = None
        self.mem = self.record.setdefault("memory_v7", {"allocator": allocator or allocator_state(), "phases": [],
                                                        "failures": []})
        self._dumps = 0

    # ------------------------------------------------------------------ measurement
    def probe(self, phase: str, detail: bool = True) -> Dict[str, Any]:
        p = {"phase": phase, **cuda_memory_probe(self.device if self.cuda else None, detail)}
        if self.cuda:
            p["true_peak_reserved_bytes"] = self.peaks.peak_reserved()
            p["true_peak_allocated_bytes"] = self.peaks.peak_allocated()
        self.mem["phases"].append(p)
        return p

    def snapshot(self) -> Dict[str, Any]:
        s = super().snapshot()
        if self.cuda:
            s["peak_reserved_gib"] = self.peaks.peak_reserved() / GiB
            s["peak_allocated_gib"] = self.peaks.peak_allocated() / GiB
            s["allocated_bytes"] = torch.cuda.memory_allocated()
            s["reserved_bytes"] = torch.cuda.memory_reserved()
            s["peak_reserved_bytes"] = self.peaks.peak_reserved()
        return s

    def guard(self) -> None:
        if self.minutes_left() < 1:
            raise RuntimeError("cooperative time budget reached")
        if self.cuda and self.peaks.peak_reserved() > self.vram_stop_fraction * self.total:
            e = RuntimeError("reserved VRAM exceeds stop fraction")
            self.capture_failure("guard", e)
            raise e

    def capture_failure(self, stage: str, exc: BaseException, profiler: Optional[LayerMemoryProfiler] = None
                        ) -> Dict[str, Any]:
        prev = getattr(exc, "_vincent_memory_capture", None)
        if prev is not None:
            return prev
        extra: Dict[str, Any] = {"limit_bytes": int(self.vram_stop_fraction * self.total) if self.cuda else None,
                                 "last_phase": self.mem["phases"][-1]["phase"] if self.mem["phases"] else None}
        if self.cuda:
            extra["true_peak_reserved_bytes"] = self.peaks.peak_reserved()
            extra["true_peak_allocated_bytes"] = self.peaks.peak_allocated()
        if profiler is not None:
            extra["layer_events_tail"] = profiler.tail(16)
        cap = failure_capture(stage, exc, self.device if self.cuda else None, **extra)
        self.mem["failures"].append(cap)
        try:
            exc._vincent_memory_capture = cap
        except Exception:  # pragma: no cover
            pass
        cap["file"] = self._dump_json(f"memory_failure_{stage}", cap)
        return cap

    def _dump_json(self, name: str, obj: Any) -> Optional[str]:
        if self.dump_dir is None:
            return None
        try:
            self.dump_dir.mkdir(parents=True, exist_ok=True)
            self._dumps += 1
            p = self.dump_dir / f"{name}_{int(time.time())}_{os.getpid()}_{self._dumps}.json"
            with open(p, "w") as f:
                json.dump(obj, f, indent=1, default=str)
                f.flush()
                os.fsync(f.fileno())
            return str(p)
        except Exception as e:  # never let a diagnostic write hide the original failure
            return f"not written: {type(e).__name__}: {e}"

    def _history(self, start: bool, tag: str = "stress") -> Optional[Dict[str, Any]]:
        if not (self.cuda and self.memory_history_entries > 0):
            return None
        rec = torch.cuda.memory._record_memory_history
        if start:
            try:
                rec(enabled="all", context="all", stacks="python", max_entries=self.memory_history_entries)
            except TypeError:  # pragma: no cover - older signature
                rec(max_entries=self.memory_history_entries)
            return {"recording": True, "max_entries": self.memory_history_entries}
        out: Dict[str, Any] = {"recording": False}
        try:
            if self.dump_dir is not None:
                self.dump_dir.mkdir(parents=True, exist_ok=True)
                p = self.dump_dir / f"memory_history_{tag}_{int(time.time())}.pickle"
                torch.cuda.memory._dump_snapshot(str(p))
                out.update(path=str(p), bytes=p.stat().st_size,
                           viewer="https://pytorch.org/memory_viz (drag the pickle in; nothing is uploaded)")
        except Exception as e:
            out["dump_error"] = f"{type(e).__name__}: {e}"
        finally:
            rec(enabled=None)
        return out

    # ------------------------------------------------------------------ load / prepare
    def v5_load_model(self, locked, lora_dropout: float):
        self.probe("before_load", detail=False)
        try:
            return super().v5_load_model(locked, lora_dropout)
        except BaseException as e:
            self.capture_failure("load", e)
            raise

    def prepare(self, model, tok, lora_dropout: float, **kw):
        self.peaks.reset()
        self.probe("after_load_cache_release")
        try:
            model, tok = super().prepare(model, tok, lora_dropout, **kw)
        except BaseException as e:
            self.capture_failure("prepare", e)
            raise
        gc.collect()
        if self.cuda:
            torch.cuda.empty_cache()
        self.probe("after_prepare_cache_release")
        if self.activation_offload:
            self.offload_info = install_activation_offload(model)
            self.record["activation_offload"] = {"modules": self.offload_info["modules"], "host": "cpu",
                                                 "checkpoint_kwargs": self.offload_info["checkpoint_kwargs"],
                                                 "rng_anchor": True}
        if self.cuda and self.cap_memory_fraction:
            if torch.cuda.memory_reserved() > self.vram_stop_fraction * self.total:
                e = RuntimeError("reserved VRAM already above the stop fraction before the cap")
                self.capture_failure("cap", e)
                raise e
            torch.cuda.set_per_process_memory_fraction(self.vram_stop_fraction, self.device)
            self.record["memory_cap"] = {"fraction": self.vram_stop_fraction,
                                         "bytes": int(self.vram_stop_fraction * self.total)}
        self.mem["allocator"] = {**self.mem["allocator"], "after_prepare": allocator_state()}
        self.peaks.reset()
        self.probe("ready")
        return model, tok

    # ------------------------------------------------------------------ failure capture on every runtime path
    def v5_train_step(self, model, optimizer, input_ids, labels, segments=None) -> float:
        try:
            return super().v5_train_step(model, optimizer, input_ids, labels, segments)
        except BaseException as e:
            self.capture_failure("train_step", e, getattr(self, "_profiler", None))
            raise

    def v5_eval_loss(self, model, input_ids, labels, segments=None) -> float:
        try:
            return super().v5_eval_loss(model, input_ids, labels, segments)
        except BaseException as e:
            self.capture_failure("eval_loss", e, getattr(self, "_profiler", None))
            raise

    def v5_generate(self, model, tokenizer, messages, max_new_tokens: int = 256, timeout_s=None) -> str:
        try:
            return super().v5_generate(model, tokenizer, messages, max_new_tokens, timeout_s)
        except BaseException as e:
            self.capture_failure("generate", e)
            raise

    # ------------------------------------------------------------------ live gradient equivalence of the offload
    def _gradients(self, model, ids, labels, segments, seed: int) -> Tuple[Dict[str, torch.Tensor], float]:
        self._same_model(model)
        model.train()
        x, y, kw = self._inputs(ids, labels, segments)
        grads, handles = install_gradient_offload(self.named_params, self.host_check)
        torch.manual_seed(seed)
        if self.cuda:
            torch.cuda.manual_seed_all(seed)
        try:
            loss = self._loss(model, x, y, kw)
            value = float(loss.detach())
            loss.backward()
            del loss
            summarize_gradients(self.named_params, grads)
        except BaseException:
            grads.clear()
            raise
        finally:
            for h in handles:
                h.remove()
        return grads, value

    @staticmethod
    def _diff(a: Dict[str, torch.Tensor], b: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        equal, max_abs, num, den = 0, 0.0, 0.0, 0.0
        for k in a:
            x, y = a[k].float(), b[k].float()
            if torch.equal(x, y):
                equal += 1
            else:
                max_abs = max(max_abs, float((x - y).abs().max()))
            num += float(torch.linalg.vector_norm(x - y)) ** 2
            den += float(torch.linalg.vector_norm(x)) ** 2
        return {"tensors": len(a), "bitwise_equal_tensors": equal, "max_abs_diff": max_abs,
                "relative_l2": math.sqrt(num / den) if den > 0 else 0.0}

    def activation_offload_equivalence(self, model, ids, labels, segments=None, seed: int = 8401,
                                       tolerance_factor: float = 4.0) -> Dict[str, Any]:
        """On THIS device: gradients with the offload vs. without it (same seed, dropout active), against a control
        pair without it, which measures the run-to-run nondeterminism of the GPU kernels. Pass: bitwise equal, or
        within `tolerance_factor` x the control's relative difference (a wrong RNG restore changes dropout masks and
        is orders of magnitude larger). The model's adapter is not changed (no optimizer step)."""
        if self.offload_info is None:
            return {"skipped": "activation offload disabled"}
        self.host_check(3 * self.grad_bytes + 2 * GiB)
        out: Dict[str, Any] = {"tokens": len(ids), "seed": seed, "tolerance_factor": tolerance_factor}
        try:
            set_activation_offload(self.offload_info, False)
            ref, loss_ref = self._gradients(model, ids, labels, segments, seed)
            ctl, loss_ctl = self._gradients(model, ids, labels, segments, seed)
            out["control"] = {**self._diff(ref, ctl), "loss_equal": loss_ref == loss_ctl}
            del ctl
            gc.collect()
            set_activation_offload(self.offload_info, True)
            off, loss_off = self._gradients(model, ids, labels, segments, seed)
            out["offload"] = {**self._diff(ref, off), "loss_equal": loss_ref == loss_off,
                              "loss_abs_diff": abs(loss_ref - loss_off)}
            del off, ref
        except BaseException as e:
            set_activation_offload(self.offload_info, True)
            self.capture_failure("offload_equivalence", e)
            raise
        finally:
            gc.collect()
            if self.cuda:
                torch.cuda.empty_cache()
        c, o = out["control"], out["offload"]
        out["bitwise_equal"] = o["bitwise_equal_tensors"] == o["tensors"] and o["loss_equal"]
        out["passed"] = bool(out["bitwise_equal"] or
                             o["relative_l2"] <= tolerance_factor * c["relative_l2"] + 1e-12)
        self.record["activation_offload_equivalence"] = out
        return out

    # ------------------------------------------------------------------ 1024-token stress with full measurement
    def stress(self, model, packed, *, steps: int, lr: float, weight_decay: float) -> Dict[str, Any]:
        """V6 stress semantics (full optimizer steps + one evaluation forward, adapter left CHANGED for the caller to
        restore) with: cache release first, phase probes, the per-layer profile, optional allocator history, and the
        memory captured at any failure (re-raised)."""
        ids, labels, seg = packed
        gc.collect()
        if self.cuda:
            torch.cuda.empty_cache()
        self.peaks.reset()
        self.probe("stress_start")
        hist = self._history(True)
        prof = self._profiler = LayerMemoryProfiler(model, self.peaks) if self.profile_layers else None
        per_step: List[Dict[str, Any]] = []
        out: Dict[str, Any] = {"sequence_tokens": len(ids), "supervised_tokens": supervised_tokens(labels),
                               "documents": len(set(seg)) if seg is not None else 1, "limit_gib": self.limit_gib(),
                               "activation_offload": self.offload_info is not None,
                               "memory_cap": self.record.get("memory_cap")}
        try:
            opt = self.v5_make_optimizer(model, lr, weight_decay)
            self.probe("stress_optimizer_ready", detail=False)
            for i in range(steps):
                if prof:
                    prof.begin_step(i)
                self.v5_train_step(model, opt, ids, labels, seg)
                per_step.append({**self.last_step, "probe": self.probe(f"stress_step_{i}")})
            if prof:
                prof.begin_step("eval")
            t = time.perf_counter()
            out["eval_loss"] = self.v5_eval_loss(model, ids, labels, seg)
            out["eval_seconds"] = time.perf_counter() - t
        except BaseException as e:
            cap = self.capture_failure("stress", e, prof)
            out.update(passed=False, steps=per_step, failure=cap)
            if prof:
                out["layer_profile"] = prof.summary()
            self.record["stress_1024_partial"] = out
            raise
        finally:
            if prof:
                prof.close()
            self._profiler = None
            h = self._history(False)
            if h is not None:
                out["memory_history"] = {**(hist or {}), **h}
            self.release_optimizer()
        mem = self.snapshot()
        out.update(steps=per_step, memory_after=mem, host_available_gib=host_memory()["estimated_reclaim_aware_available_gib"],
                   step_seconds_max=max(s["step_seconds"] for s in per_step), probe_after=self.probe("stress_end"))
        if prof:
            out["layer_profile"] = prof.summary()
        if self.cuda:
            out["peak_reserved_gib"] = mem["peak_reserved_gib"]
            out["peak_reserved_bytes"] = mem["peak_reserved_bytes"]
            out["peak_allocated_gib"] = mem["peak_allocated_gib"]
            out["headroom_to_limit_gib"] = self.limit_gib() - mem["peak_reserved_gib"]
            out["passed"] = mem["peak_reserved_gib"] <= self.limit_gib()
        else:
            out["passed"] = True
        return out

    def close(self) -> None:
        if self.cuda and self.cap_memory_fraction:
            try:
                torch.cuda.set_per_process_memory_fraction(1.0, self.device)
            except Exception:  # pragma: no cover
                pass
        super().close()
