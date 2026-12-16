"""Reusable CPU-only preflight and lossless frozen-inference acceleration."""
import os
import time
from pathlib import Path
from contextlib import contextmanager

def available_threads(cap=8):
    limits=[os.cpu_count() or 1, cap]
    if hasattr(os,"sched_getaffinity"):
        limits.append(len(os.sched_getaffinity(0)))
    try:
        quota,period=Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota!="max": limits.append(max(1,int(quota)//int(period)))
    except (OSError,ValueError):
        pass
    return max(1,min(limits))

def cache_budget():
    # Disable cache if bounded memory evidence is unavailable.
    try:
        limit=Path("/sys/fs/cgroup/memory.max").read_text().strip()
        if limit=="max": return 0
        remaining=int(limit)-int(Path("/sys/fs/cgroup/memory.current").read_text())
        return max(0,min(1024**3,(remaining-1024**3)//4))
    except (OSError,ValueError):
        return 0

def preflight():
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    os.environ.setdefault("OMP_NUM_THREADS",str(available_threads()))
    os.environ.setdefault("MKL_NUM_THREADS",str(available_threads()))
    # Numba's default "omp" layer starts a second OpenMP runtime beside PyTorch's;
    # after one parallel Numba kernel, measured PyTorch forwards ran 2.6-97x slower
    # and small-tensor logits changed. "workqueue" showed neither effect.
    os.environ.setdefault("NUMBA_THREADING_LAYER","workqueue")
    import sys
    if "numba" in sys.modules:  # already imported: effective until a parallel region starts
        sys.modules["numba"].config.THREADING_LAYER=os.environ["NUMBA_THREADING_LAYER"]
    import torch
    import numpy
    import safetensors.torch
    if torch.version.cuda is not None or torch.cuda.is_available():
        raise RuntimeError("CPU-only PyTorch build required")
    threads=available_threads()
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    assert torch.equal(torch.tensor([2.,3.]) * 2, torch.tensor([4.,6.]))
    from vincent.neural_fusion.expanded_fusion import restore_expanded_checkpoint
    from vincent.neural_fusion.paired_checkpoint_eval import build_panels,batch_greedy
    from vincent.fusion_research.quant_adapters import unified_branch_factory
    from vincent.neural_fusion.vincent_native.training_and_datasets import load_verified_trading_corpus,load_pinned_validation
    return threads

@contextmanager
def frozen_cache(model, probe, *, max_bytes=None):
    """Cache exact existing dequantization results for immutable CPU tensors.
    Bounded to known headroom; no dtype changes, approximation or weight edits.
    Disable on numerical mismatch or no measured speed benefit.
    """
    import torch
    if model.training or any(p.requires_grad or p.device.type!="cpu" for p in model.parameters()):
        raise ValueError("Frozen CPU model required")
    budget=cache_budget() if max_bytes is None else min(cache_budget(),max_bytes)
    cache={}
    installed=[]
    used=0
    report={"cache_bytes":0,"cache_enabled":False,"exact_probe":False,"probe_speedup":0.0}
    def undo():
        for module,name,old in reversed(installed): setattr(module,name,old)
        installed.clear()
        cache.clear()
    def wrapped(module,method,original):
        def get(name,dtype):
            nonlocal used
            q=getattr(module,name+"_q",None)
            scale=getattr(module,name+"_scale",None)
            if not getattr(module,"use_int8",False) or q is None or scale is None or q.device.type!="cpu":
                return original(name,dtype)
            key=(id(module),method,name,dtype)
            if key in cache: return cache[key]
            value=original(name,dtype)
            size=value.numel()*value.element_size()
            if used+size<=budget:
                cache[key]=value
                used+=size
            return value
        return get
    try:
        if budget:
            with torch.inference_mode():
                model(probe)
                t=time.perf_counter()
                baseline=model(probe)["logits"].clone()
                elapsed=time.perf_counter()-t
                for module in model.modules():
                    if not getattr(module,"use_int8",False): continue
                    for name in ("_get_weight","_get"):
                        old=getattr(module,name,None)
                        if callable(old):
                            installed.append((module,name,old))
                            setattr(module,name,wrapped(module,name,old))
                model(probe)
                t=time.perf_counter()
                actual=model(probe)["logits"]
                optimized=time.perf_counter()-t
                report.update(exact_probe=bool(torch.equal(baseline,actual)),probe_speedup=elapsed/max(optimized,1e-9))
                if not report["exact_probe"] or optimized>=elapsed or not cache:
                    undo()
                else:
                    report.update(cache_bytes=used,cache_enabled=True)
        yield report
    finally:
        undo()
