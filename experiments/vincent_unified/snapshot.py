"""Immutable scratch snapshot for Unified. A trusted external digest is mandatory.

Resumes the CPU graph and Torch RNG at an update boundary. A fixed, deterministic
curriculum must bind its own input, tokenizer, code and schedule via plan_sha.
No executor, upload, pickle or historical checkpoint replacement.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

import torch

from experiments.v9b_engine.workload import digest
from experiments.vincent_b.stream import check, view


def identity(e, parent, plan_sha):
    check(all(re.fullmatch("[0-9a-f]{64}", s) for s in (parent, plan_sha)), "identity")
    doc = dict(schema="unified-cpu-v1", parent=parent, plan=plan_sha,
                peers=list(e.model.peer_ids), graph=getattr(e, "parent_graph", digest(e.model.config)),
                buffers=e.buffers, fast=sorted(e.fast), ranks=e.ranks, lr=e.opt.lr,
                parameters=[[n, list(p.shape)] for n, p in e.opt.params.items()],
                torch=str(torch.__version__), threads=torch.get_num_threads())
    # Keep legacy residual-only snapshot identity byte-compatible.
    if getattr(e,"growth_specs",None):
        doc["growth_specs"]=e.growth_specs
    return doc


def save(e, parent, plan_sha, dest):
    e.ready()
    dest = Path(dest)
    header = dict(identity(e, parent, plan_sha), clocks=e.opt.count, steps=e.steps,
                  mode=e.mode, active=list(e.active), rng=torch.get_rng_state().tolist())
    raw = json.dumps(header, sort_keys=True, allow_nan=False).encode()+b"\n"
    check(len(raw) <= 2**20, "header size")
    h = hashlib.sha256()
    with tempfile.NamedTemporaryFile(dir=dest.parent) as f:
        def append(b):
            check(f.write(b) == len(b), "short write")
            h.update(b)
        append(raw)
        for n, p in e.opt.params.items():
            check(torch.isfinite(p).all(), "invalid weight")
            append(view(p))
            if n in e.opt.count:
                for moment in e.opt.read(n):
                    append(view(moment))
                del moment
        f.flush()
        os.fsync(f.fileno())
        os.link(f.name, dest)  # atomic create, never overwrite
        fd = os.open(dest.parent, os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    return h.hexdigest()


@torch.no_grad()
def restore(e, parent, plan_sha, src, expected):
    """Reconstruct the same expansion topology first. Discard on any failure."""
    e.ready()
    check(not e.steps and not e.opt.count, "fresh graph required")
    e.busy = True
    h = hashlib.sha256()
    with os.fdopen(os.open(src, os.O_RDONLY | os.O_NOFOLLOW), "rb") as f:
        raw = f.readline(2**20)
        check(raw.endswith(b"\n"), "header")
        h.update(raw)
        doc = json.loads(raw)
        check(all(doc[k] == v for k, v in identity(e, parent, plan_sha).items()), "lineage")
        steps, clocks = doc["steps"], doc["clocks"]
        check(type(steps) is int and steps >= 0 and set(clocks) <= set(e.opt.params)
              and all(type(t) is int and 0 < t <= steps for t in clocks.values())
              and bool(steps) == bool(clocks), "clock coverage")
        def read(x):
            b = view(x)
            check(f.readinto(b) == len(b) and torch.isfinite(x).all(), "tensor")
            h.update(b)
            return x
        for n, p in e.opt.params.items():
            read(p)
            if n in clocks:
                a, b = read(torch.empty_like(p)), read(torch.empty_like(p))
                check((b >= 0).all(), "variance")
                e.opt.write(n, clocks[n], a, b)
                del a, b
        check(not f.read(1) and h.hexdigest() == expected, "snapshot integrity")
    e.busy = False
    try:
        e.switch(doc["mode"], doc["active"])
        check(list(e.active) == doc["active"], "scope")
        torch.set_rng_state(torch.tensor(doc["rng"], dtype=torch.uint8))
        e.steps = steps
    except BaseException:
        e.busy = True
        raise
    return steps
