"""Append-only CPU AdamW snapshots for a *leased*, trusted private volume.

A committed generation is a zero-byte marker naming its immutable manifest
digest. A crash before marker creation leaves charged but uncommitted objects.
No rename, mmap, pickle, chmod, remote advisory lock or in-place update.
"""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
import tempfile
import uuid

import numpy as np
from safetensors.torch import load, save
import torch

from experiments.v9b_engine.checkpoint import SHARD, regular, sha
from experiments.v9b_engine.resources import MIB, require
from experiments.v9b_engine.workload import digest, tensors
from experiments.v9b_round5.scope import require_fixture_scope

ROOT = Path("/Volumes/workspace/default/vincent_checkpoints/round6")
LIMIT = 10 * 1024 * MIB
MAX_GENERATIONS = 10
HASH = re.compile("[0-9a-f]{64}")
MARK = re.compile(r"commit-(\d{12})-([0-9a-f]{64})")
OBJECT = re.compile(r"obj-[0-9a-f]{32}\.(json|safetensors)")


def _rng():
    kind, keys, pos, has, cached = np.random.get_state()
    return dict(python=random.getstate(), numpy=[kind, keys.tolist(), pos, has, cached],
                torch=torch.get_rng_state().tolist())


def _restore_rng(rng):
    version, keys, cached = rng["python"]
    random.setstate((version, tuple(keys), cached))
    kind, keys, pos, has, cached = rng["numpy"]
    np.random.set_state((kind, np.array(keys, dtype=np.uint32), pos, has, cached))
    torch.set_rng_state(torch.tensor(rng["torch"], dtype=torch.uint8))


def _layout(model, optimizer):
    """Bind names to AdamW groups, including ordering, frozen assets and CPU math."""
    require(type(optimizer) is torch.optim.AdamW, "AdamW control required")
    params = dict(model.named_parameters())
    require(params and all(p.grad is None and p.device.type == "cpu" and
                           p.dtype == torch.float32 for p in params.values()),
            "zero gradients after completed FP32 CPU update")
    train = {p: name for name, p in params.items() if p.requires_grad}
    groups, seen = [], []
    for g in optimizer.param_groups:
        require(not any(g.get(k) for k in ("amsgrad", "fused", "foreach", "capturable",
                                          "differentiable")) and
                type(g["lr"]) in (int, float) and 0 < g["lr"] < 1, "AdamW options")
        names = [train[p] for p in g["params"]]
        seen.extend(names)
        groups.append([names, {k: v for k, v in g.items() if k not in ("params", "lr")}])
    require(train and sorted(seen) == sorted(train.values()), "unbound optimizer")
    frozen = [(name, p) for name, p in params.items() if not p.requires_grad]
    modules = [(n, type(m).__module__, type(m).__qualname__) for n, m in model.named_modules()]
    layout = digest(dict(parameters=[[n, list(p.shape)] for n, p in params.items()],
                         modules=modules, frozen=tensors(frozen), buffers=tensors(model.named_buffers()),
                         groups=groups, torch=str(torch.__version__), numpy=np.__version__,
                         python=sys.version.split()[0], threads=torch.get_num_threads(),
                         cpu=torch.backends.cpu.get_cpu_capability(),
                         deterministic=torch.are_deterministic_algorithms_enabled()))
    return {name: p for p, name in train.items()}, layout


def _chunks(params, optimizer, step):
    chunk, size = {}, 0
    for name, p in params.items():
        state = optimizer.state.get(p)
        require(state and set(state) == {"step", "exp_avg", "exp_avg_sq"} and
                state["step"].device.type == "cpu" and state["step"].dtype == torch.float32
                and state["step"].shape == () and state["step"].item() == step,
                "AdamW coverage or step mismatch")
        for k, t in (("weight", p.detach()), ("mean", state["exp_avg"]),
                     ("variance", state["exp_avg_sq"])):
            require(t.shape == p.shape and t.dtype == p.dtype and t.device.type == "cpu"
                    and t.nbytes <= 128 * MIB and torch.isfinite(t).all().item(),
                    "invalid checkpoint tensor")
            if chunk and size + t.nbytes > SHARD:
                yield chunk
                chunk, size = {}, 0
            chunk[k + "." + name] = t.contiguous()
            size += t.nbytes
    if chunk:
        yield chunk


class Lineage:
    """The caller verifies the immutable parent before restore, even on an empty log.

    lease(path) must independently confirm current exclusive ownership, private ACLs,
    durable close and consistent create/list/read semantics. No optimistic fallback.
    """
    def __init__(self, path, parent_sha256, config, *, lease=None):
        require_fixture_scope(False)
        path = Path(path)
        require(path.parent == ROOT and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}", path.name)
                and path.resolve() == path and callable(lease), "leased private volume required")
        self._init(path, parent_sha256, config, lease, False)

    def _init(self, path, parent, config, lease, fixture):
        require(HASH.fullmatch(parent) and isinstance(config, dict) and config, "identity required")
        self.path, self.parent, self.config = path, parent, digest(config)
        self._lease, self.fixture = lease, fixture
        self.active = False
        self.bound = None

    @classmethod
    @contextmanager
    def synthetic(cls, config, parent_sha256=digest("round6 synthetic parent")):
        """No path argument, private files, uploads or artifacts in public tests."""
        with tempfile.TemporaryDirectory(prefix="r6-fixture-", dir="/tmp") as root:
            obj = cls.__new__(cls)
            obj._init(Path(root), parent_sha256, config, lambda path: path == Path(root), True)
            with obj:
                yield obj

    def _guard(self):
        require_fixture_scope(self.fixture)
        require(self.active and self.path.resolve() == self.path
                and self._lease(self.path) is True, "private writer lease or path invalid")

    def __enter__(self):
        require(not self.active, "already open")
        self.active = True
        try:
            self._guard()
            self.path.mkdir(mode=0o700, parents=True, exist_ok=True)
            self._guard()
            return self
        except BaseException:
            self.active = False
            raise

    def __exit__(self, *args):
        self.active, self.bound = False, None

    def _scan(self):
        self._guard()
        size, marks = 0, []
        for p in self.path.iterdir():
            regular(p)
            size += p.stat().st_size
            require(size <= LIMIT, "journal exceeds storage cap")
            if MARK.fullmatch(p.name):
                regular(p, 0)
                marks.append(p.name)
            else:
                require(OBJECT.fullmatch(p.name), "foreign journal file")
        require(len(marks) <= MAX_GENERATIONS, "journal generation cap")
        return sorted(marks), size

    def _put(self, name, data):
        require(self.size + len(data) <= LIMIT, "checkpoint storage cap")
        path = self.path / name
        with path.open("xb") as f:
            require(f.write(data) == len(data), "short checkpoint write")
            f.flush()
            if self.fixture:
                os.fsync(f.fileno())
        self.size += len(data)
        regular(path, len(data))
        h = hashlib.sha256(data).hexdigest()
        require(sha(path) == h, "checkpoint readback failed")
        return [name, len(data), h]

    def _chain(self):
        marks, self.size = self._scan()
        prior, step = self.parent, 0
        docs = []
        for marker in marks:
            match = MARK.fullmatch(marker)
            # Marker digest addresses the manifest, so no editable HEAD pointer.
            h = match[2]
            manifest = self.path / ("obj-" + h[:32] + ".json")
            regular(manifest)
            require(0 < manifest.stat().st_size <= 2*MIB and sha(manifest) == h,
                    "manifest integrity")
            doc = json.loads(manifest.read_bytes())
            require(doc["format"] == 1 and type(doc["step"]) is int
                    and step < doc["step"] == int(match[1]) < 10**12
                    and doc["parent_sha256"] == prior and doc["binding"] == self.binding,
                    "invalid chain, parent, architecture or run configuration")
            prior, step = h, doc["step"]
            docs.append(dict(doc, sha256=h))
        self.marks = marks
        return docs

    def _read(self, part):
        name, size, h = part
        require(OBJECT.fullmatch(name) and name.endswith(".safetensors")
                and type(size) is int and 0 < size <= 129*MIB, "unsafe shard")
        p = self.path / name
        regular(p, size)
        data = p.read_bytes()
        require(hashlib.sha256(data).hexdigest() == h, "checkpoint corruption")
        return data

    def audit(self):
        """Optional full historical byte audit. Ordinary resume reads only needed shards."""
        require(self.bound is not None, "restore first")
        checked = set()
        for doc in self._chain():
            for part in doc["parts"]:
                if tuple(part) not in checked:
                    self._read(part)
                    checked.add(tuple(part))
        return len(checked)

    def _receipt(self):
        if self.head is not None:
            return {k: self.head[k] for k in ("step", "progress", "sha256", "parent_sha256")}
        return None

    @torch.no_grad()
    def restore(self, model, optimizer, *, expected_sha256=None):
        """Use a disposable fresh parent. On any failure discard both objects."""
        self._guard()
        self.bound = None
        require(not optimizer.state, "fresh optimizer required")
        params, self.layout = _layout(model, optimizer)
        self.binding = digest([self.parent, self.config, self.layout, tensors(params.items()),
                               [g["lr"] for g in optimizer.param_groups], self.fixture])
        docs = self._chain()
        self.head = doc = docs[-1] if docs else None
        if expected_sha256 is not None:
            require((doc["sha256"] if doc else self.parent) == expected_sha256, "rollback or fork")
        if doc:
            wanted = {k + "." + n for n in params for k in ("weight", "mean", "variance")}
            # Native AdamW serializes parameters in model order and step first.
            # safetensors does not guarantee the order of the decoded keys.
            for p in params.values():
                optimizer.state[p] = dict(step=torch.tensor(doc["step"], dtype=torch.float32),
                                          exp_avg=None, exp_avg_sq=None)
            for part in doc["parts"]:
                for key, t in load(self._read(part)).items():
                    require(key in wanted, "duplicate or unknown tensor")
                    wanted.remove(key)
                    kind, name = key.split(".", 1)
                    p = params[name]
                    require(t.dtype == p.dtype and t.shape == p.shape and torch.isfinite(t).all().item(),
                            "invalid state tensor")
                    if kind == "weight":
                        p.copy_(t)
                    else:
                        optimizer.state[p]["exp_avg" if kind == "mean" else "exp_avg_sq"] = t
            require(not wanted, "incomplete checkpoint")
            require(all((optimizer.state[p]["exp_avg_sq"] >= 0).all().item()
                        for p in params.values()), "negative second moment")
            for group, lr in zip(optimizer.param_groups, doc["lr"], strict=True):
                group["lr"] = lr
            for m, mode in zip(model.modules(), doc["modes"], strict=True):
                m.training = mode
            _restore_rng(doc["rng"])
        self.bound = (id(model), id(optimizer))
        return self._receipt()

    def save(self, model, optimizer, step, progress):
        self._guard()
        require(self.bound == (id(model), id(optimizer)), "restore required")
        require(len(self.marks) < MAX_GENERATIONS and type(step) is int and
                (self.head["step"] if self.head else 0) < step <= 2**24 and
                isinstance(progress, dict), "step, progress or checkpoint limit")
        marks, self.size = self._scan()
        require(marks == self.marks, "journal advanced externally")
        params, layout = _layout(model, optimizer)
        require(layout == self.layout and len(optimizer.state) == len(params), "inventory drift")
        reusable = {x[2]: x for x in self.head["parts"]} if self.head else {}
        parts = []
        for chunk in _chunks(params, optimizer, step):
            raw = save(chunk)
            previous = reusable.get(hashlib.sha256(raw).hexdigest())
            if previous:
                self._read(previous)
                parts.append(previous)
            else:
                parts.append(self._put("obj-" + uuid.uuid4().hex + ".safetensors", raw))
        doc = dict(format=1, binding=self.binding, step=step, progress=progress, rng=_rng(),
                   parent_sha256=self.head["sha256"] if self.head else self.parent,
                   lr=[g["lr"] for g in optimizer.param_groups], parts=parts,
                   modes=[m.training for m in model.modules()])
        raw = json.dumps(doc, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
        require(len(raw) <= 2*MIB, "metadata bound")
        h = hashlib.sha256(raw).hexdigest()
        self._put("obj-" + h[:32] + ".json", raw)
        self._guard()
        require(self._scan()[0] == marks, "concurrent writer")
        marker = f"commit-{step:012d}-{h}"
        self._put(marker, b"")
        self.marks = marks + [marker]
        require(self._scan()[0] == self.marks, "publication conflict")
        self.head = dict(doc, sha256=h)
        return self._receipt()
