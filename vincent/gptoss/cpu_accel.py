"""CPU data acceleration with exact deterministic packing and optional native backends.

NumPy is the common vectorized representation. Numba and Arrow are optional for
large workloads; no automatic downloads, no changes to model weights or labels.
The reference packing implementation remains available for parity tests.
"""
from __future__ import annotations

import os
import warnings
from typing import Sequence
import numpy as np


def worker_count(requested="auto"):
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    n = min(available, 4) if requested == "auto" else int(requested)
    if not 1 <= n <= 8:
        raise ValueError("CPU_WORKERS must be auto or 1..8")
    return min(n, available)


def _first_fit(lengths, order, width):
    n = len(order)
    row = np.empty(n, dtype=np.int64)
    start = np.empty(n, dtype=np.int64)
    remaining = np.empty(n, dtype=np.int64)
    count = 0
    for j in range(n):
        idx = order[j]
        size = lengths[idx]
        r = 0
        while r < count and remaining[r] < size:
            r += 1
        if r == count:
            remaining[r] = width
            count += 1
        row[j] = r
        start[j] = width - remaining[r]
        remaining[r] -= size
    return row, start, count


_jit_layout = None


def first_fit(lengths, order, width, backend="auto"):
    """Same first-fit order as Python, including equal-length and empty rows."""
    global _jit_layout
    if backend not in ("auto", "numpy", "numba"):
        raise ValueError("unknown layout backend")
    if backend == "numba" or (backend == "auto" and len(order) >= 4096):
        try:
            if _jit_layout is None:
                from numba import njit
                _jit_layout = njit(cache=False)(_first_fit)
            return _jit_layout(lengths, order, width)
        except Exception as exc:
            if backend == "numba":
                raise
            warnings.warn(f"Optional Numba layout unavailable: {type(exc).__name__}; using reference layout", RuntimeWarning)
    return _first_fit(lengths, order, width)


def columns(examples: Sequence[dict], use_arrow=False):
    """Flat token/label columns and offsets; Arrow supports typed columnar input.

    Arrow is opt-in until measured on the actual host, because conversion costs
    can outweigh gains on small datasets. No lossy casts or raw JSON schema inference.
    """
    lengths = np.fromiter((len(x["input_ids"]) for x in examples), dtype=np.int64, count=len(examples))
    offsets = np.zeros(len(lengths) + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])
    if use_arrow and len(examples):
        import pyarrow as pa
        def flat(name):
            a = pa.array([x[name] for x in examples], type=pa.large_list(pa.int64()))
            if a.null_count or a.values.null_count:
                raise ValueError("null token or label")
            return a.values.to_numpy(zero_copy_only=True)
        return lengths, offsets, flat("input_ids"), flat("labels")
    def flat(name):
        return np.concatenate([np.asarray(x[name], dtype=np.int64) for x in examples]) if len(examples) else np.empty(0, dtype=np.int64)
    return lengths, offsets, flat("input_ids"), flat("labels")


def pack_arrays(examples, width, pad_id, *, backend="auto", use_arrow=False):
    """Preserve stable FFD placement, exact label masks, positions and document IDs."""
    if not isinstance(width, int) or width < 1:
        raise ValueError("width must be positive")
    for i, ex in enumerate(examples):
        n = len(ex["input_ids"])
        if n > width:
            raise ValueError(f"example {i} has {n} tokens > max_len {width}")
        if len(ex["labels"]) != n:
            raise ValueError(f"example {i}: labels/input length mismatch")
    lengths, offsets, src_ids, src_labels = columns(examples, use_arrow)
    order = np.argsort(-lengths, kind="stable")
    row, start, count = first_fit(lengths, order, width, backend)
    ids = np.full((count, width), pad_id, dtype=np.int64)
    labels = np.full((count, width), -100, dtype=np.int64)
    pos = np.zeros((count, width), dtype=np.int64)
    docs = np.full((count, width), -1, dtype=np.int64)
    positions = np.arange(width, dtype=np.int64)
    # Stable row grouping reproduces reference document numbering, not sort order alone.
    for d, j in enumerate(np.argsort(row, kind="stable")):
        i, r, t = order[j], row[j], start[j]
        n = lengths[i]
        source = slice(offsets[i], offsets[i+1])
        dest = slice(t, t+n)
        ids[r, dest] = src_ids[source]
        labels[r, dest] = src_labels[source]
        pos[r, dest] = positions[:n]
        docs[r, dest] = d
    return ids, labels, pos, docs, len(examples)
