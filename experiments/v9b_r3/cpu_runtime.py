"""Vendored CPU runtime helpers (were only in dipsarlife workspace Git folder,
never committed -> SOURCE_ROOT StopIteration in fresh workspaces)."""
import os
from contextlib import contextmanager

def available_threads(cap=4):
    try:
        n = len(os.sched_getaffinity(0))
    except Exception:
        n = os.cpu_count() or 1
    return max(1, min(cap, n))

@contextmanager
def frozen_cache(model, probe):
    """Exact-output fallback: no caching, generation unchanged (speed only).
    Replace with original frozen-peer cache from dipsarlife workspace if
    recovered; parity gate in notebooks verifies exactness either way."""
    yield None
