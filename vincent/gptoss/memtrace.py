"""Allocation-level peak memory of a callable on CPU (torch profiler allocation events).

Used to check the activation terms of ``memory.py`` on CPU. With ``profile_memory=True`` the profiler records every
tensor allocation and free (a negative size) with its timestamp, so the running sum in time order gives the peak of
live tensor bytes created inside the callable (tensors that existed before it are excluded). GPU kernels can add
workspace and allocator rounding on top; the estimator covers those with its fragmentation factor and fixed overhead.

``peak_bytes`` reads only the allocation events, with stack and shape recording off. Those are not needed for the
peak, and on some torch builds they add gigabytes of host memory to a full-width layer step (measured on CI runners:
over 5 GB). ``timeline_peak_bytes`` is the earlier method, the profiler's memory timeline, which needs both; the two
agree exactly (tests/test_gptoss_a10g.py checks it on a training step).
"""
from __future__ import annotations

from typing import Callable, Dict, Iterable, Tuple


def _running_peak(events: Iterable[Tuple[int, int]]) -> Dict[str, int]:
    cur = peak = 0
    for _, size in sorted(events, key=lambda r: r[0]):
        cur += size
        peak = max(peak, cur)
    return {"peak": int(peak), "end": int(cur)}


def _allocation_events(prof):
    from torch._C._profiler import _EventType
    stack = list(prof.profiler.kineto_results.experimental_event_tree())
    while stack:
        e = stack.pop()
        stack.extend(e.children)
        if e.tag == _EventType.Allocation:
            yield e.start_time_ns, e.extra_fields.alloc_size


def peak_bytes(fn: Callable[[], object]) -> Dict[str, int]:
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
        fn()
    return _running_peak(_allocation_events(prof))


def timeline_peak_bytes(fn: Callable[[], object]) -> Dict[str, int]:
    from torch.profiler import ProfilerActivity, profile
    from torch.profiler._memory_profiler import Action
    with profile(activities=[ProfilerActivity.CPU], profile_memory=True, record_shapes=True, with_stack=True) as prof:
        fn()
    sign = {Action.CREATE: 1, Action.DESTROY: -1}
    return _running_peak((t, sign.get(a, 0) * size) for t, a, _, size in prof._memory_profile().timeline)
