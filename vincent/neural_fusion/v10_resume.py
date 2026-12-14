"""Private, bounded, append-only V10 recovery state. No provider calls."""
import hashlib
import json
import re
import shutil
import tempfile
import time
import uuid
from pathlib import Path

import torch

MAX_STATE_BYTES = 1024**3
MAX_SNAPSHOTS = 12
CHECKPOINT_EVERY = 128
MAX_CANDIDATES = 3
MAX_RECORDS = 1024
MAX_JSON_BYTES = 2*1024**2
MAX_MARKER_BYTES = 4096
# Includes incomplete attempts, payloads, and completion markers, not provider
# filesystem metadata or transient local serialization. Never asserts quota.
MAX_TRAIN_STORE_BYTES = MAX_SNAPSHOTS * MAX_STATE_BYTES + MAX_RECORDS * (MAX_JSON_BYTES + MAX_MARKER_BYTES)
MAX_EVAL_STORE_BYTES = MAX_RECORDS * (MAX_JSON_BYTES + MAX_MARKER_BYTES)
MAX_CANDIDATE_PAYLOAD_BYTES = MAX_CANDIDATES * MAX_STATE_BYTES
FIRST_SLICE_MAX_BYTES = MAX_STATE_BYTES + 256*1024**2
FIRST_SLICE_STEPS = 128


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


class StagePaused(RuntimeError):
    pass


class Budget:
    def __init__(self, seconds=1500, clock=time.monotonic):
        if not 0 < seconds <= 1500:
            raise ValueError("Invalid V10 stage budget")
        self.clock, self.start, self.seconds = clock, clock(), seconds

    def remaining(self):
        return self.seconds - (self.clock() - self.start)

    def check(self, stage, reserve=0):
        if self.remaining() <= reserve:
            raise StagePaused(stage)


class Store:
    """Completion marker last; never overwrite a completed or interrupted file.

    A single reviewed executor lease is required. Incomplete attempts are
    preserved and ignored; malformed *completed* attempts fail closed.
    """
    def __init__(self, root, identity, *, allow_snapshots=True, first_slice=False):
        self.root = Path(root)
        self.allow_snapshots = allow_snapshots
        if first_slice and not allow_snapshots:
            raise ValueError("First slice requires training storage")
        self.snapshot_limit = 1 if first_slice else MAX_SNAPSHOTS
        self.byte_limit = FIRST_SLICE_MAX_BYTES if first_slice else (MAX_TRAIN_STORE_BYTES if allow_snapshots else MAX_EVAL_STORE_BYTES)
        self.identity = digest(identity)
        if self.root.is_symlink():
            raise ValueError("Invalid recovery directory")
        self.root.mkdir(parents=True, exist_ok=True)

    def _attempts(self, name):
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", name):
            raise ValueError("Invalid stage name")
        entries = sorted(self.root.glob(name + ".*"))
        if any(p.is_symlink() or not p.is_dir() for p in entries):
            raise ValueError("Invalid recovery member")
        return entries

    def _read(self, directory, name, limit):
        marker = directory / "complete.json"
        if not marker.exists():
            return None
        if marker.is_symlink() or marker.stat().st_size > 4096:
            raise ValueError("Invalid recovery marker")
        m = json.loads(marker.read_text())
        path = directory / "payload"
        if (m.get("identity") != self.identity or m.get("name") != name
                or path.is_symlink() or not path.is_file()
                or not 0 < m.get("bytes", 0) <= limit
                or path.stat().st_size != m["bytes"] or file_sha(path) != m.get("sha256")):
            raise ValueError("Recovery identity or integrity mismatch")
        return path

    def _get(self, name, limit):
        valid = [p for d in self._attempts(name) if (p := self._read(d, name, limit)) is not None]
        if len(valid) > 1:
            raise ValueError("Conflicting completed recovery attempts")
        return valid[0] if valid else None

    def stored_bytes(self):
        """Count actual logical bytes, including interrupted attempts; reject foreign members."""
        total = 0
        entries = list(self.root.iterdir())
        if len(entries) > MAX_RECORDS:
            raise ValueError("Recovery storage attempt bound")
        for d in entries:
            if d.is_symlink() or not d.is_dir():
                raise ValueError("Invalid recovery member")
            for p in d.iterdir():
                if p.is_symlink() or not p.is_file() or p.name not in ("payload", "complete.json"):
                    raise ValueError("Invalid recovery storage file")
                total += p.stat().st_size
        return total

    def _write(self, name, writer, limit):
        if self._get(name, limit) is not None:
            raise FileExistsError("Preserve completed recovery record")
        entries = list(self.root.iterdir())
        count = sum(p.name.startswith("step-") for p in entries)
        if len(entries) >= MAX_RECORDS or (name.startswith("step-") and count >= self.snapshot_limit):
            raise ValueError("Recovery storage attempt limit")
        if name.startswith("step-") and not self.allow_snapshots:
            raise ValueError("Snapshots not allowed in evaluation store")
        # Serialize off-volume, measure exact bytes, and reject before any
        # persistent write. A failed copy leaves an incomplete bounded record.
        # The existing single executor lease is required throughout.
        with tempfile.TemporaryDirectory(prefix="vincent-v10-stage-", dir="/tmp") as tmp:
            staged = Path(tmp) / "payload"
            writer(staged)
            n = staged.stat().st_size
            if not 0 < n <= limit:
                raise ValueError("Recovery payload exceeds bound")
            h = file_sha(staged)
            raw = canonical(dict(name=name, identity=self.identity, bytes=n, sha256=h))
            if len(raw) > MAX_MARKER_BYTES or self.stored_bytes() + n + len(raw) > self.byte_limit:
                raise ValueError("Recovery aggregate byte budget")
            d = self.root / (name + "." + uuid.uuid4().hex)
            d.mkdir()
            p = d / "payload"
            with staged.open("rb") as src, p.open("xb") as dst:
                shutil.copyfileobj(src, dst, 1024**2)
            if p.stat().st_size != n or file_sha(p) != h:
                raise ValueError("Recovery payload readback failed")
            with (d / "complete.json").open("xb") as f:
                f.write(raw)
            if self._read(d, name, limit) is None:
                raise ValueError("Recovery readback failed")
            return p

    def get_json(self, name):
        p = self._get(name, MAX_JSON_BYTES)
        return None if p is None else json.loads(p.read_text())

    def put_json(self, name, value):
        raw = canonical(value)
        if len(raw) > MAX_JSON_BYTES:
            raise ValueError("Oversized stage output")
        self._write(name, lambda p: p.write_bytes(raw), MAX_JSON_BYTES)

    def cached(self, name, budget, fn):
        prior = self.get_json(name)
        if prior is not None:
            return prior
        budget.check(name, reserve=90)
        started = budget.clock()
        print("V10_STAGE_START", name, flush=True)
        value = fn()
        self.put_json(name, value)
        elapsed = round(budget.clock()-started, 3)
        self.put_json("telemetry-"+name, dict(stage=name, seconds=elapsed))
        print("V10_STAGE_COMPLETE", name, elapsed, flush=True)
        return value

    def progress(self):
        """Count distinct completed records; not a substitute for payload readback."""
        entries=list(self.root.iterdir())
        if len(entries)>MAX_RECORDS:raise ValueError("Recovery storage attempt bound")
        complete=set()
        latest=0
        for d in entries:
            if d.is_symlink() or not d.is_dir():raise ValueError("Invalid recovery member")
            name=d.name.rsplit(".",1)[0]
            if not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}",name):raise ValueError("Invalid recovery name")
            m=d/"complete.json"
            if not m.exists():continue
            p=d/"payload"
            if m.is_symlink() or not m.is_file() or m.stat().st_size>4096 or p.is_symlink() or not p.is_file():
                raise ValueError("Invalid recovery marker")
            v=json.loads(m.read_text())
            limit=MAX_STATE_BYTES if name.startswith("step-") else MAX_JSON_BYTES
            if v.get("name")!=name or v.get("identity")!=self.identity or not 0<v.get("bytes",0)<=limit or p.stat().st_size!=v["bytes"] or not re.fullmatch(r"[a-f0-9]{64}",v.get("sha256","")) or name in complete:
                raise ValueError("Recovery marker mismatch")
            complete.add(name)
            if name.startswith("step-"):
                if not re.fullmatch(r"step-[0-9]{4}",name) or not 1<=int(name[5:])<=1024:
                    raise ValueError("Recovery step mismatch")
                latest=max(latest,int(name[5:]))
        return {"records":sum(not x.startswith("telemetry-") for x in complete),"steps":latest}

    def save_step(self, step, state):
        if not 1 <= step <= 1024 or state.get("next_step") != step:
            raise ValueError("Invalid snapshot step")
        def tensor_bytes(x):
            if isinstance(x, torch.Tensor):
                return x.numel()*x.element_size()
            if isinstance(x, dict):
                return sum(tensor_bytes(v) for v in x.values())
            if isinstance(x, (tuple, list)):
                return sum(tensor_bytes(v) for v in x)
            return 0
        if tensor_bytes(state) > MAX_STATE_BYTES - 16*1024**2:
            raise ValueError("Snapshot tensor budget")
        self._write(f"step-{step:04d}", lambda p: torch.save(state, p), MAX_STATE_BYTES)

    def latest_step(self):
        names = {p.name.split(".")[0] for p in self.root.glob("step-*.*")}
        for name in sorted(names, reverse=True):
            if not re.fullmatch(r"step-[0-9]{4}", name):
                raise ValueError("Invalid step directory")
            p = self._get(name, MAX_STATE_BYTES)
            if p is not None:
                state = torch.load(p, map_location="cpu", weights_only=True)
                if state.get("next_step") != int(name[5:]):
                    raise ValueError("Snapshot step mismatch")
                return state
        return None


def resumable_generation(store, budget, name, model, tok, prompts, generate, batch_size=4):
    """Same global length ordering and groups as batch_greedy; cache each batch."""
    lengths = [len(tok.encode(tok.render_chat([{"role":"user","content":p}], add_generation_prompt=True))) for p in prompts]
    order = sorted(range(len(prompts)), key=lambda i: (lengths[i], i))
    result = [None]*len(prompts)
    for start in range(0, len(order), batch_size):
        indexes = order[start:start+batch_size]
        key = f"{name}-{start:04d}"
        outputs = store.cached(key, budget, lambda: generate(model, tok, [prompts[i] for i in indexes], batch_size=batch_size))
        if len(outputs) != len(indexes):
            raise ValueError("Incomplete cached generation")
        for i, out in zip(indexes, outputs):
            result[i] = out
    return result


def inspect_original_checkpoint(path):
    """Read-only structural inventory; never attributes a checkpoint to a run.

    Use only the fixed original V10 path under an authorized volume identity.
    Missing files do not prove training failed or that driver-local files never existed.
    """
    root = Path(path)
    report = root / "v10-report.json"
    result = dict(checkpoint_status="ABSENT", report_present=False,
                  report_sha256=None, report_matches_manifest=False, provider_run_bound=False)
    if root.is_symlink():
        result["checkpoint_status"]="INVALID_PATH"
        return result
    if not root.exists():
        return result
    if not root.is_dir():
        result["checkpoint_status"]="INVALID_PATH"
        return result
    entries=list(root.iterdir())
    if len(entries)>64 or any(p.is_symlink() or not p.is_file() for p in entries):
        result["checkpoint_status"]="INVENTORY_BOUND_OR_INVALID_MEMBER"
        return result
    total=sum(p.stat().st_size for p in entries)
    result.update(file_count=len(entries), observed_bytes=total, report_present=report.is_file())
    if total>MAX_STATE_BYTES+MAX_JSON_BYTES:
        result["checkpoint_status"]="INVENTORY_SIZE_BOUND"
        return result
    marker=root/"VINCent_COMPLETE.json"
    manifest=root/"provenance_manifest.json"
    if not marker.is_file() or not manifest.is_file():
        result["checkpoint_status"]="PARTIAL_NO_COMPLETION_MARKER"
        return result
    if marker.stat().st_size>MAX_JSON_BYTES or manifest.stat().st_size>MAX_JSON_BYTES:
        result["checkpoint_status"]="INVALID_METADATA_SIZE"
        return result
    try:
        from .paired_checkpoint_eval import verified_checkpoint
        manifest_hash=file_sha(manifest)
        verified_checkpoint(root,manifest_hash)
    except (ValueError,KeyError,TypeError,OSError):
        result["checkpoint_status"]="INVALID_OR_INCOMPLETE"
        return result
    result.update(checkpoint_status="STRUCTURAL_READBACK_VERIFIED",manifest_sha256=manifest_hash)
    if report.is_file() and report.stat().st_size<=MAX_JSON_BYTES:
        try:
            metadata=json.loads(report.read_text())
            result["report_sha256"]=file_sha(report)
            result["report_matches_manifest"]=bool(isinstance(metadata,dict)
                and metadata.get("checkpoint_manifest_sha256")==manifest_hash
                and metadata.get("status")=="A10G_V10_FUNCTIONAL_FUSION_COMPLETED")
        except (ValueError,TypeError,OSError):
            pass
    return result
