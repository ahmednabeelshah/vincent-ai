"""Persistent, atomic, sharded safetensors checkpoints for large LoRA adapters (536,870,912 FP32 parameters = 2.15 GB for
the A10G 32B rank-64 run) with optional resumable CPU AdamW state (exp_avg + exp_avg_sq in FP32 = 8 bytes/parameter =
4,294,967,296 bytes ~ 4.29 GB, i.e. ~6.4 GB per checkpoint with optimizer state).

Memory bound: tensors are streamed to disk in bounded chunks (default 2 MiB, the same bound the owner's V3-V5 endpoint
writer used): each chunk is a slice of the live parameter copied to CPU, written and hashed, then dropped. The adapter is
never copied whole into host RAM. Loading reads one tensor at a time through safetensors' memory map.

Layout (destination is any path string; Databricks Volumes "/Volumes/<cat>/<schema>/<vol>/..." or "dbfs:/..." are
mapped to their FUSE paths by resolve_destination; no Databricks API is called):

  <root>/ckpt-<step:08d>-<id>/adapter-00001-of-0000N.safetensors ...   PEFT key names ("...q_proj.lora_A.weight")
                              optimizer-00001-of-0000M.safetensors ... (optional) "<key>::exp_avg|exp_avg_sq|step"
                              optimizer_groups.json                    (optional) hyper-parameters, keyed by name
                              trainer_state.json                       step, data position, RNG, early-stopper ...
                              adapter_config.json                      (optional) PEFT config for export
                              manifest.json                            per-file sha256 + bytes, config hash, dataset
                                                                       sha, spec sha, lineage, metrics
                              COMMITTED                                sha256 of manifest.json, written last
  <root>/.tmp-<id>/                                                    in-progress save; renamed when complete

Atomicity: everything is written and fsynced in .tmp-<id>, the manifest and COMMITTED marker last, then the directory is
renamed. On local POSIX file systems the rename is atomic; on FUSE mounts (Volumes/DBFS) a rename may be a copy, so
readers trust only directories whose COMMITTED marker matches the manifest hash and whose every file re-hashes to the
manifest. Corrupted or torn checkpoints are skipped (latest_valid / best_valid fall back to the next one).

Retention: keep the best (by the selection metric, validation only) and the last `keep_last` committed checkpoints.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import random
import shutil
import struct
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch

FORMAT = "vincent-quant-adapter-v1"
MANIFEST = "manifest.json"
COMMITTED = "COMMITTED"
MiB = 2 ** 20
DEFAULT_CHUNK = 2 * MiB
DEFAULT_SHARD = 512 * MiB
_DT = {torch.float32: "F32", torch.bfloat16: "BF16", torch.float16: "F16", torch.float64: "F64", torch.int64: "I64",
       torch.int32: "I32", torch.uint8: "U8", torch.int8: "I8", torch.bool: "BOOL"}


class CheckpointCorrupt(RuntimeError):
    pass


def resolve_destination(path: str) -> Path:
    """'dbfs:/Volumes/...' -> '/Volumes/...'; 'dbfs:/x' -> '/dbfs/x'; anything else unchanged. String mapping only."""
    s = str(path)
    if s.startswith("dbfs:/"):
        rest = "/" + s[len("dbfs:/"):].lstrip("/")
        return Path(rest if rest.startswith("/Volumes/") else "/dbfs" + rest)
    return Path(s)


def _sha_file(path: Path, chunk: int = DEFAULT_CHUNK) -> Tuple[str, int]:
    h, n = hashlib.sha256(), 0
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
            n += len(b)
    return h.hexdigest(), n


def _fsync_dir(d: Path) -> None:
    try:
        fd = os.open(str(d), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _write_json(path: Path, obj: Any) -> bytes:
    raw = json.dumps(obj, indent=2, sort_keys=True, default=str).encode()
    with open(path, "wb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    return raw


# ------------------------------------------------------------------ streaming safetensors writer
class StreamStats:
    def __init__(self):
        self.max_chunk_bytes = 0
        self.chunks = 0


def write_safetensors_streaming(path: Path, tensors: Sequence[Tuple[str, torch.Tensor]], chunk_bytes: int = DEFAULT_CHUNK,
                                metadata: Optional[Dict[str, str]] = None, stats: Optional[StreamStats] = None) -> Dict[str, Any]:
    """Write a valid .safetensors file without materialising the tensors: the header is computed from shapes/dtypes,
    then each tensor is copied to CPU and written chunk by chunk (<= chunk_bytes per chunk). Returns sha256 + bytes of
    the file, hashed while writing."""
    if chunk_bytes <= 0:
        raise ValueError("chunk_bytes must be positive")
    header: Dict[str, Any] = {}
    off = 0
    for name, t in tensors:
        if t.dtype not in _DT:
            raise TypeError(f"{name}: unsupported dtype {t.dtype}")
        nb = t.numel() * t.element_size()
        header[name] = {"dtype": _DT[t.dtype], "shape": list(t.shape), "data_offsets": [off, off + nb]}
        off += nb
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    hj = json.dumps(header, separators=(",", ":")).encode()
    hj += b" " * ((8 - len(hj) % 8) % 8)
    h = hashlib.sha256()
    total = 0
    with open(path, "wb") as f:
        for b in (struct.pack("<Q", len(hj)), hj):
            f.write(b)
            h.update(b)
            total += len(b)
        for _name, t in tensors:
            t = t.detach()
            if t.numel() == 0:
                continue
            for piece in _pieces(t, max(1, chunk_bytes // t.element_size())):
                cpu = piece.to("cpu", copy=True).contiguous()
                mv = memoryview(cpu.view(torch.uint8).numpy()) if cpu.dtype != torch.uint8 else memoryview(cpu.numpy())
                f.write(mv)
                h.update(mv)
                total += mv.nbytes
                if stats is not None:
                    stats.max_chunk_bytes = max(stats.max_chunk_bytes, mv.nbytes)
                    stats.chunks += 1
                del cpu, mv
        f.flush()
        os.fsync(f.fileno())
    return {"sha256": h.hexdigest(), "bytes": total, "tensors": [n for n, _ in tensors]}


def _pieces(t: torch.Tensor, per: int) -> Iterable[torch.Tensor]:
    """Row-major pieces of at most `per` elements. Contiguous tensors are sliced as views; non-contiguous ones copy at
    most `per` elements at a time (rows grouped when they fit, otherwise split recursively)."""
    if t.dim() == 0:
        yield t.reshape(1)
    elif t.is_contiguous():
        flat = t.reshape(-1)
        for s in range(0, flat.numel(), per):
            yield flat[s:s + per]
    elif t.dim() == 1:
        for s in range(0, t.numel(), per):
            yield t[s:s + per].contiguous()
    else:
        row = t[0].numel()
        if row <= per:
            step = per // max(1, row)
            for s in range(0, t.shape[0], step):
                yield t[s:s + step].contiguous().reshape(-1)
        else:
            for r in range(t.shape[0]):
                yield from _pieces(t[r], per)


def plan_shards(sizes: Sequence[int], max_shard_bytes: int) -> List[List[int]]:
    """Consecutive grouping (keeps key order) so each shard is <= max_shard_bytes unless a single tensor is larger."""
    shards: List[List[int]] = []
    cur: List[int] = []
    acc = 0
    for i, s in enumerate(sizes):
        if cur and acc + s > max_shard_bytes:
            shards.append(cur)
            cur, acc = [], 0
        cur.append(i)
        acc += s
    if cur:
        shards.append(cur)
    return shards


# ------------------------------------------------------------------ adapter / optimizer tensors
def peft_key(name: str, adapter: str = "default") -> str:
    """Parameter name -> PEFT adapter-file key (what get_peft_model_state_dict produces: adapter name removed)."""
    return name.replace(f".{adapter}", "")


def adapter_tensors(model, adapter: str = "default") -> List[Tuple[str, torch.Tensor]]:
    """Trainable parameters as (PEFT key, live tensor) sorted by key. No copies."""
    out = [(peft_key(n, adapter), p) for n, p in model.named_parameters() if p.requires_grad]
    keys = [k for k, _ in out]
    if len(set(keys)) != len(keys):
        raise ValueError("trainable parameter names collide after removing the adapter name")
    return sorted(out, key=lambda x: x[0])


def _opt_param_keys(model, optimizer, adapter: str = "default", param_keys: Optional[Sequence[str]] = None) -> List[str]:
    """Key of every optimizer parameter in the optimizer's own order (param_groups order)."""
    plist = [p for g in optimizer.param_groups for p in g["params"]]
    if param_keys is not None:
        if len(param_keys) != len(plist):
            raise ValueError("param_keys must align with the optimizer's parameters")
        return list(param_keys)
    by_id = {id(p): peft_key(n, adapter) for n, p in model.named_parameters()}
    try:
        return [by_id[id(p)] for p in plist]
    except KeyError:
        raise ValueError("optimizer holds parameters that are not model parameters (e.g. CPU master copies); pass "
                         "param_keys aligned with the optimizer order") from None


def _rng_state() -> Dict[str, Any]:
    st = {"python": json.loads(json.dumps(random.getstate())),
          "torch": base64.b64encode(torch.get_rng_state().numpy().tobytes()).decode()}
    if torch.cuda.is_available():
        st["cuda"] = [base64.b64encode(s.numpy().tobytes()).decode() for s in torch.cuda.get_rng_state_all()]
    return st


def _set_rng_state(st: Dict[str, Any]) -> None:
    py = st["python"]
    random.setstate((py[0], tuple(py[1]), py[2]))
    torch.set_rng_state(torch.frombuffer(bytearray(base64.b64decode(st["torch"])), dtype=torch.uint8))
    if "cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([torch.frombuffer(bytearray(base64.b64decode(s)), dtype=torch.uint8) for s in st["cuda"]])


# ------------------------------------------------------------------ store
class AdapterCheckpointStore:
    def __init__(self, root: str | Path, *, keep_last: int = 2, metric: str = "validation_loss", mode: str = "min",
                 chunk_bytes: int = DEFAULT_CHUNK, shard_bytes: int = DEFAULT_SHARD, verify_on_save: bool = True,
                 adapter_name: str = "default"):
        if mode not in ("min", "max") or keep_last < 1:
            raise ValueError("mode min|max and keep_last >= 1")
        self.root = resolve_destination(str(root))
        self.keep_last, self.metric, self.mode = keep_last, metric, mode
        self.chunk_bytes, self.shard_bytes, self.verify_on_save = chunk_bytes, shard_bytes, verify_on_save
        self.adapter_name = adapter_name
        self.stats = StreamStats()
        self.skipped: List[Dict[str, str]] = []
        self.protected: set = set()      # ids retention must keep (e.g. the early stopper's best, which uses min_delta)

    # -------------------------------------------------- save
    def _write_shards(self, d: Path, prefix: str, tensors: List[Tuple[str, torch.Tensor]],
                      metadata: Dict[str, str]) -> List[Dict[str, Any]]:
        sizes = [t.numel() * t.element_size() for _, t in tensors]
        groups = plan_shards(sizes, self.shard_bytes)
        out = []
        for k, g in enumerate(groups, 1):
            fname = f"{prefix}-{k:05d}-of-{len(groups):05d}.safetensors"
            info = write_safetensors_streaming(d / fname, [tensors[i] for i in g], self.chunk_bytes,
                                               {**metadata, "format": FORMAT}, self.stats)
            out.append({"file": fname, "sha256": info["sha256"], "bytes": info["bytes"], "tensors": info["tensors"]})
        return out

    def save(self, model, *, step: int, config_hash: str, dataset_sha256: str, metrics: Optional[Dict[str, float]] = None,
             lineage: Optional[Dict[str, Any]] = None, spec_sha256: str = "", optimizer=None,
             param_keys: Optional[Sequence[str]] = None, trainer_state: Optional[Dict[str, Any]] = None,
             adapter_config: Optional[Dict[str, Any]] = None, tag: str = "", cid: Optional[str] = None) -> Dict[str, Any]:
        """`cid` (12 lowercase hex) fixes the checkpoint id `ckpt-<step>-<cid>` in advance, so a caller can record the id
        inside the checkpoint's own trainer_state (e.g. the early stopper's best_ref) and a resumed run re-creates the
        same ids. A committed directory already holding that id (only possible after an interrupted run whose newer
        checkpoints were discarded) is replaced atomically."""
        self.root.mkdir(parents=True, exist_ok=True)
        if cid is None:
            cid = uuid.uuid4().hex[:12]
        elif len(cid) != 12 or any(ch not in "0123456789abcdef" for ch in cid):
            raise ValueError("cid must be 12 lowercase hex characters")
        tmp = self.root / f".tmp-{cid}"
        tmp.mkdir()
        try:
            tensors = adapter_tensors(model, self.adapter_name)
            meta = {"kind": "adapter", "step": str(step)}
            shards = self._write_shards(tmp, "adapter", tensors, meta)
            files = {s["file"]: {"sha256": s["sha256"], "bytes": s["bytes"]} for s in shards}
            opt_info = None
            if optimizer is not None:
                keys = _opt_param_keys(model, optimizer, self.adapter_name, param_keys)
                plist = [p for g in optimizer.param_groups for p in g["params"]]
                st_t: List[Tuple[str, torch.Tensor]] = []
                for key, p in zip(keys, plist):
                    for sk, sv in sorted(optimizer.state.get(p, {}).items()):
                        if not torch.is_tensor(sv):
                            sv = torch.tensor(sv)
                        st_t.append((f"{key}::{sk}", sv))
                oshards = self._write_shards(tmp, "optimizer", st_t, {"kind": "optimizer", "step": str(step)}) if st_t else []
                groups = []
                i = 0
                for g in optimizer.param_groups:
                    n = len(g["params"])
                    groups.append({**{k: v for k, v in g.items() if k != "params"}, "params": keys[i:i + n]})
                    i += n
                raw = _write_json(tmp / "optimizer_groups.json", {"class": type(optimizer).__name__, "groups": groups})
                files["optimizer_groups.json"] = {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
                files.update({s["file"]: {"sha256": s["sha256"], "bytes": s["bytes"]} for s in oshards})
                opt_info = {"class": type(optimizer).__name__, "shards": [s["file"] for s in oshards],
                            "state_bytes": sum(s["bytes"] for s in oshards), "parameters_with_state": len(
                                {k.split("::")[0] for k, _ in st_t})}
            ts = {**(trainer_state or {}), "step": step, "rng": _rng_state()}
            raw = _write_json(tmp / "trainer_state.json", ts)
            files["trainer_state.json"] = {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
            if adapter_config is not None:
                raw = _write_json(tmp / "adapter_config.json", adapter_config)
                files["adapter_config.json"] = {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
            if self.verify_on_save:      # SHA-256 readback of every file, streamed (V3-style readback verification)
                for fname, info in files.items():
                    if _sha_file(tmp / fname)[0] != info["sha256"]:
                        raise CheckpointCorrupt(f"readback hash mismatch for {fname}")
            final_name = f"ckpt-{step:08d}-{cid}"
            manifest = {"format": FORMAT, "id": final_name, "step": step, "tag": tag, "files": files,
                        "adapter": {"shards": [s["file"] for s in shards], "tensors": len(tensors),
                                    "parameters": sum(t.numel() for _, t in tensors),
                                    "bytes": sum(s["bytes"] for s in shards),
                                    "dtypes": sorted({_DT[t.dtype] for _, t in tensors})},
                        "optimizer": opt_info, "metrics": dict(metrics or {}), "selection_metric": self.metric,
                        "mode": self.mode, "config_hash": config_hash, "dataset_sha256": dataset_sha256,
                        "spec_sha256": spec_sha256, "lineage": dict(lineage or {}), "chunk_bytes": self.chunk_bytes,
                        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            mraw = _write_json(tmp / MANIFEST, manifest)
            msha = hashlib.sha256(mraw).hexdigest()
            with open(tmp / COMMITTED, "w") as f:
                f.write(msha)
                f.flush()
                os.fsync(f.fileno())
            _fsync_dir(tmp)
            final = self.root / final_name
            if final.exists():               # same fixed id from an abandoned branch of an interrupted run
                stale = self.root / f".stale-{cid}-{uuid.uuid4().hex[:6]}"
                os.replace(final, stale)
                shutil.rmtree(stale, ignore_errors=True)
            os.replace(tmp, final)
            _fsync_dir(self.root)
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        entry = {"id": final_name, "path": str(final), "step": step, "manifest_sha256": msha, "metrics": manifest["metrics"]}
        entry["deleted_by_retention"] = self.apply_retention()
        return entry

    # -------------------------------------------------- listing / verification
    def _manifest(self, d: Path) -> Optional[Dict[str, Any]]:
        try:
            raw = (d / MANIFEST).read_bytes()
            mark = (d / COMMITTED).read_text().strip()
        except OSError:
            return None
        if hashlib.sha256(raw).hexdigest() != mark:
            return None
        m = json.loads(raw)
        m["_manifest_sha256"] = mark
        m["_path"] = str(d)
        return m

    def entries(self) -> List[Dict[str, Any]]:
        """Committed checkpoints (manifest + marker consistent), oldest first. Files are NOT re-hashed here."""
        if not self.root.is_dir():
            return []
        out = [m for d in sorted(self.root.glob("ckpt-*")) if d.is_dir() and (m := self._manifest(d)) is not None]
        return sorted(out, key=lambda m: (m["step"], m["created"], m["id"]))

    def verify(self, entry: Dict[str, Any] | str | Path) -> Dict[str, Any]:
        d = Path(entry["_path"]) if isinstance(entry, dict) else Path(entry)
        m = self._manifest(d)
        if m is None:
            raise CheckpointCorrupt(f"{d}: manifest missing, or COMMITTED marker does not match it")
        if m.get("format") != FORMAT:
            raise CheckpointCorrupt(f"{d}: unknown format {m.get('format')}")
        for fname, info in m["files"].items():
            p = d / fname
            if not p.is_file():
                raise CheckpointCorrupt(f"{d}: missing {fname}")
            sha, n = _sha_file(p, self.chunk_bytes)
            if sha != info["sha256"] or n != info["bytes"]:
                raise CheckpointCorrupt(f"{d}: {fname} hash/size mismatch")
        extra = [p.name for p in d.glob("*.safetensors") if p.name not in m["files"]]
        if extra:
            raise CheckpointCorrupt(f"{d}: unlisted weight files {extra}")
        return m

    def _first_valid(self, ordered: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        for m in ordered:
            try:
                return self.verify(m)
            except CheckpointCorrupt as e:
                self.skipped.append({"id": m["id"], "reason": str(e)})
        return None

    def latest_valid(self, require_optimizer: bool = False) -> Optional[Dict[str, Any]]:
        cands = [m for m in reversed(self.entries()) if not require_optimizer or m.get("optimizer")]
        return self._first_valid(cands)

    def _metric_order(self, ms: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        scored = [m for m in ms if isinstance(m.get("metrics", {}).get(self.metric), (int, float))]
        return sorted(scored, key=lambda m: (m["metrics"][self.metric] if self.mode == "min" else -m["metrics"][self.metric],
                                             m["step"]))

    def get(self, ckpt_id: str, verify: bool = True) -> Dict[str, Any]:
        m = self._manifest(self.root / ckpt_id)
        if m is None:
            raise CheckpointCorrupt(f"{ckpt_id}: not a committed checkpoint")
        return self.verify(m) if verify else m

    def restore_selected(self, ckpt_id: Optional[str], model) -> Dict[str, Any]:
        """Load the selected checkpoint; if it is corrupt fall back to best_valid() and record the fallback."""
        if ckpt_id is not None:
            try:
                m = self.get(ckpt_id)
                self.load_adapter(m, model, verify=False)
                return {**m, "fallback": False}
            except CheckpointCorrupt as e:
                self.skipped.append({"id": ckpt_id, "reason": str(e)})
        m = self.best_valid()
        if m is None:
            raise CheckpointCorrupt("no valid checkpoint to restore")
        self.load_adapter(m, model, verify=False)
        return {**m, "fallback": True}

    def best_valid(self) -> Optional[Dict[str, Any]]:
        """Best checkpoint by the selection metric; falls back to the next best if it is corrupt."""
        return self._first_valid(self._metric_order(self.entries()))

    # -------------------------------------------------- retention
    def apply_retention(self) -> List[str]:
        ms = self.entries()
        keep = {m["id"] for m in ms[-self.keep_last:]} | set(self.protected)
        best = self._metric_order(ms)
        if best:
            keep.add(best[0]["id"])
        deleted = []
        for m in ms:
            if m["id"] not in keep:
                shutil.rmtree(m["_path"], ignore_errors=True)
                deleted.append(m["id"])
        for d in self.root.glob(".stale-*"):
            shutil.rmtree(d, ignore_errors=True)
        for d in self.root.glob(".tmp-*"):     # interrupted saves (only one writer per root is supported)
            if d.is_dir() and time.time() - d.stat().st_mtime > 3600:
                shutil.rmtree(d, ignore_errors=True)
        return deleted

    # -------------------------------------------------- loading
    def load_adapter(self, entry: Dict[str, Any], model, verify: bool = True) -> Dict[str, Any]:
        """Copy the stored adapter into the live model one tensor at a time (bounded host memory)."""
        from safetensors import safe_open
        m = self.verify(entry) if verify else entry
        d = Path(m["_path"])
        params = {k: p for k, p in adapter_tensors(model, self.adapter_name)}
        seen = set()
        with torch.no_grad():
            for shard in m["adapter"]["shards"]:
                with safe_open(str(d / shard), framework="pt") as f:
                    for k in f.keys():
                        if k not in params:
                            raise CheckpointCorrupt(f"stored tensor {k} has no matching trainable parameter")
                        t = f.get_tensor(k)
                        if tuple(t.shape) != tuple(params[k].shape):
                            raise CheckpointCorrupt(f"{k}: shape {tuple(t.shape)} != {tuple(params[k].shape)}")
                        params[k].copy_(t.to(params[k].dtype))
                        seen.add(k)
        if seen != set(params):
            raise CheckpointCorrupt(f"checkpoint missing {len(set(params) - seen)} trainable tensors")
        return m

    def load_optimizer(self, entry: Dict[str, Any], optimizer, model, param_keys: Optional[Sequence[str]] = None,
                       verify: bool = False) -> None:
        from safetensors import safe_open
        m = self.verify(entry) if verify else entry
        if not m.get("optimizer"):
            raise CheckpointCorrupt(f"{m['id']}: no optimizer state stored")
        d = Path(m["_path"])
        keys = _opt_param_keys(model, optimizer, self.adapter_name, param_keys)
        idx = {k: i for i, k in enumerate(keys)}
        groups = json.loads((d / "optimizer_groups.json").read_text())["groups"]
        if [k for g in groups for k in g["params"]] != keys:
            raise CheckpointCorrupt("optimizer parameter order/keys differ from the stored state")
        state: Dict[int, Dict[str, torch.Tensor]] = {}
        for shard in m["optimizer"]["shards"]:
            with safe_open(str(d / shard), framework="pt") as f:
                for k in f.keys():
                    pk, sk = k.split("::", 1)
                    state.setdefault(idx[pk], {})[sk] = f.get_tensor(k)
        pg = []
        for g in groups:
            g = dict(g)
            g["params"] = [idx[k] for k in g["params"]]
            if isinstance(g.get("betas"), list):
                g["betas"] = tuple(g["betas"])
            pg.append(g)
        optimizer.load_state_dict({"state": state, "param_groups": pg})

    def resume(self, model, optimizer=None, param_keys: Optional[Sequence[str]] = None,
               expect_config_hash: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """Restore the newest valid checkpoint (with optimizer state if an optimizer is given). Returns its trainer
        state (RNG restored) or None when there is nothing to resume."""
        m = self.latest_valid(require_optimizer=optimizer is not None)
        if m is None:
            return None
        if expect_config_hash is not None and m["config_hash"] != expect_config_hash:
            raise CheckpointCorrupt(f"{m['id']}: config_hash differs from the current run; use a fresh destination")
        self.load_adapter(m, model, verify=False)
        if optimizer is not None:
            self.load_optimizer(m, optimizer, model, param_keys)
        ts = json.loads((Path(m["_path"]) / "trainer_state.json").read_text())
        _set_rng_state(ts["rng"])
        ts["checkpoint"] = {"id": m["id"], "manifest_sha256": m["_manifest_sha256"], "metrics": m["metrics"],
                            "optimizer_restored": optimizer is not None}
        return ts

    # -------------------------------------------------- export / lineage
    def consolidate_to_peft(self, entry: Dict[str, Any], out_dir: str | Path,
                            adapter_config: Optional[Dict[str, Any]] = None) -> Path:
        """Stream all adapter shards into one adapter_model.safetensors (+ adapter_config.json) that
        peft.PeftModel.from_pretrained can load. Tensors are read one at a time from the memory-mapped shards."""
        from safetensors import safe_open
        m = self.verify(entry)
        d, out = Path(m["_path"]), Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        cfg = adapter_config
        if cfg is None and (d / "adapter_config.json").is_file():
            cfg = json.loads((d / "adapter_config.json").read_text())
        if cfg is None:
            raise ValueError("adapter_config required (none stored in the checkpoint)")
        handles = [safe_open(str(d / s), framework="pt") for s in m["adapter"]["shards"]]

        class _Lazy:   # tensor-like view that loads on first access: keeps only one tensor resident while writing
            def __init__(self, h, k):
                self.h, self.k = h, k
                sl = h.get_slice(k)
                self.shape, self.dtype = tuple(sl.get_shape()), {v: k2 for k2, v in _DT.items()}[sl.get_dtype()]
        lazy = [(k, _Lazy(h, k)) for h in handles for k in h.keys()]

        def materialise():
            for k, lz in lazy:
                yield k, lz.h.get_tensor(k)
        header_src = [(k, torch.empty(lz.shape, dtype=lz.dtype, device="meta")) for k, lz in lazy]
        _write_lazily(out / "adapter_model.safetensors", header_src, materialise(), self.chunk_bytes)
        (out / "adapter_config.json").write_text(json.dumps(cfg, indent=2, sort_keys=True))
        return out

    @staticmethod
    def lineage_fields(entry: Dict[str, Any]) -> Dict[str, str]:
        """Arguments for vincent.improve.lineage.LineageLedger.append('candidate', ...)."""
        lin = entry.get("lineage", {})
        return {"manifest_sha256": entry["_manifest_sha256"], "parent_sha256": lin.get("parent_manifest_sha256", ""),
                "data_sha256": entry["dataset_sha256"], "config_sha256": entry["config_hash"]}


def _write_lazily(path: Path, header_src: List[Tuple[str, torch.Tensor]], tensors: Iterable[Tuple[str, torch.Tensor]],
                  chunk_bytes: int) -> Dict[str, Any]:
    """Like write_safetensors_streaming but the header comes from meta tensors and data arrives one tensor at a time."""
    header: Dict[str, Any] = {}
    off = 0
    for name, t in header_src:
        nb = t.numel() * t.element_size()
        header[name] = {"dtype": _DT[t.dtype], "shape": list(t.shape), "data_offsets": [off, off + nb]}
        off += nb
    hj = json.dumps(header, separators=(",", ":")).encode()
    hj += b" " * ((8 - len(hj) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hj)))
        f.write(hj)
        for (name, t), (hn, _) in zip(tensors, header_src):
            if name != hn:
                raise RuntimeError("tensor order changed while consolidating")
            flat = t.reshape(-1)
            per = max(1, chunk_bytes // t.element_size())
            for s in range(0, flat.numel(), per):
                f.write(memoryview(flat[s:s + per].contiguous().view(torch.uint8).numpy()))
            del t, flat
        f.flush()
        os.fsync(f.fileno())
    return {"bytes": path.stat().st_size}
