"""Allocation-level peak memory of a callable on CPU (torch profiler memory timeline).

Used to check the activation terms of ``memory.py`` on CPU. The profiler's memory timeline
records every tensor allocation and free with its timestamp, so the running sum gives the
peak of live tensor bytes created inside the callable (tensors that existed before it are
excluded). GPU kernels can add workspace and allocator rounding on top; the estimator covers
those with its fragmentation factor and fixed overhead.
"""
from __future__ import annotations

from typing import Callable, Dict


def peak_bytes(fn: Callable[[], object]) -> Dict[str, int]:
    from torch.profiler import ProfilerActivity, profile
    from torch.profiler._memory_profiler import Action
    with profile(activities=[ProfilerActivity.CPU], profile_memory=True, record_shapes=True, with_stack=True) as prof:
        fn()
    cur = peak = 0
    for _, action, _, size in sorted(prof._memory_profile().timeline, key=lambda r: r[0]):
        if action == Action.CREATE:
            cur += size
        elif action == Action.DESTROY:
            cur -= size
        peak = max(peak, cur)
    return {"peak": int(peak), "end": int(cur)}
