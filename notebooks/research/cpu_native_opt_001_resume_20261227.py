# Databricks notebook source
# COMMAND ----------
# MAGIC %uv pip install numpy==2.2.6 numba==0.61.2 llvmlite==0.44.0 safetensors==0.7.0
# COMMAND ----------
if __name__ == "__main__" and "dbutils" in globals():
    dbutils.library.restartPython()
# COMMAND ----------

from pathlib import Path
import os,sys
_cands = [Path(os.environ["VINCENT_REPO_ROOT"])] if os.environ.get("VINCENT_REPO_ROOT") else []
_cands += [Path.cwd(), *Path.cwd().parents]
root = next((p for p in _cands if (p / "experiments/v9b_r3/cpu_runtime.py").is_file() and (p / "vincent/neural_fusion/expanded_fusion.py").is_file()), None)
if root is None:
    raise FileNotFoundError("SOURCE_ROOT not found: set VINCENT_REPO_ROOT to the vincent-ai repo root containing experiments/v9b_r3/cpu_runtime.py and vincent/neural_fusion/expanded_fusion.py")
SOURCE_ROOT = root
os.environ["VINCENT_REPO_ROOT"] = str(root)
if str(root) not in sys.path:
    sys.path.insert(0, str(root))
for _p in [os.getcwd()]+[str(Path(os.getcwd()).parents[i]) for i in range(min(4,len(Path(os.getcwd()).parents)))]:
    if os.path.exists(os.path.join(_p,'vincent','databricks_guard.py')) and _p not in sys.path:
        sys.path.insert(0,_p)
import os, sys
sys.path.insert(0, os.getcwd())
from vincent.databricks_guard import guard_and_resolve

try:
    _principal = spark.sql("SELECT current_user()").first()[0]  # noqa: F821
except Exception:
    _principal = os.environ.get("DATABRICKS_PRINCIPAL", "")

# Optional widgets/env: VINCENT_PARENT_PATH, VINCENT_CANDIDATE_PATH
_paths = guard_and_resolve(_principal)
PARENT = _paths["parent"]          # replaces /Volumes/workspace/default/vincent_parent_readonly/...
CANDIDATE = _paths["candidate"]    # replaces /Volumes/workspace/default/vincent_checkpoint_sync/...
print({"principal": _principal, **_paths})
# Fail-safe: unauthorized principal or missing shared/legacy volume raises
# before any training; parent data is read-only, never written.

# MAGIC %uv pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0
# COMMAND ----------
"""Paired native CPU optimization screening; weights change in RAM only."""
import hashlib
import re
import struct
from typing import Any
import gc
import json
import math
import os
import sys
import time
import resource
from pathlib import Path
from decimal import Decimal

METHOD = "OPT-001"
# No artificial wall-clock deadline. Provider limits and scientific gates remain authoritative.
COMPLETED_ARMS = []
SEEDS = (131, 151, 173, 193, 211)
STEPS = 8
LR = 1e-4

PARENT_SHA256 = "bea9feceb327c662184baaba43d5f9a54a148ea5da7951c404e0c08c4479f661"
CANDIDATE_SHA256 = "55b00b1b17d6c2a81502cac80b7bd6e61b7c3a52328ad63b7a1ffc2bf641171c"
PARENT_PATH = Path(PARENT)
CANDIDATE_PATH = Path(CANDIDATE)
INPUT_PATH = PARENT_PATH.parent / "native_unification_inputs_v2"
CPU_RUNNER_UUID = "25bdd244-46f5-4d44-a661-d040d7624235"
DEDICATED_WRITER_UUID = "18be4dba-8724-4a92-aae1-461d83bb3e1b"
AUTHORIZED_READERS = frozenset({CPU_RUNNER_UUID, DEDICATED_WRITER_UUID})
PANEL_SHA256 = "99a721b9441baa50dd880fc54cacaaeb18b968a3fa87053931467e31e60b91ec"
APPROVED_SOURCES: dict[str, str] = {
    "deepseek-ai/DeepSeek-V4.1-Flash-1214": "8108c1f477ea07125394e8be834696f6f9b13cfe",
    "zai-org/GLM-5.3": "ba32f8c19c8738e2c57c71798c601d477a7bf844",
    "moonshotai/Kimi-K3.1-Pro": "c51ef0766d2cef8b78c972f97710245f9866c939",
    "Qwen/Qwen4-35B-A3B": "c93e56b88723044caa5fb44d752795e41f7a0cc8",
}
PRESERVED_SOURCE_REPO = "zai-org/GLM-5.3"
EXPECTED_COUNTS = {"total": 617_426_443, "trainable": 73_586_059, "frozen": 543_840_384}
EXPECTED_QUANT_SCALE_METADATA = 177_957
EXPECTED_PHYSICAL_ELEMENTS = 617_604_400
EXPECTED_TENSOR_COUNT = 645
EXPECTED_SLOTS = 27
EXPECTED_EXPANSIONS = 56
EXPECTED_BRANCH_SCALES = 83
DTYPE_BYTES = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _peak_rss_bytes() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)


def _parse_header(path: Path) -> tuple[int, dict[str, Any]]:
    p = Path(path)
    size = p.stat().st_size
    with p.open("rb") as fh:
        hdr_len = struct.unpack("<Q", fh.read(8))[0]
        if not (0 < hdr_len <= 16 * 1024 * 1024) or hdr_len + 8 > size:
            raise ValueError(f"Invalid safetensors header in {p}")
        meta = json.loads(fh.read(hdr_len))
    return hdr_len + 8, meta


def _read_tensor(path: Path, key: str, cache: dict[Path, tuple[int, dict[str, Any]]]) -> tuple[list[int], str, bytes]:
    p = Path(path)
    if p not in cache:
        cache[p] = _parse_header(p)
    off, meta = cache[p]
    e = meta[key]
    a, b = e["data_offsets"]
    with p.open("rb") as fh:
        fh.seek(off + a)
        raw = fh.read(b - a)
    if len(raw) != b - a:
        raise ValueError(f"Truncated tensor {key} in {p}")
    return list(e["shape"]), str(e["dtype"]), raw


def compute_semantic_counts(tensor_shapes: dict[str, tuple[list[int], str]]) -> tuple[dict[str, int], int, int, int]:
    """Exact V9B accounting matching vincent/four_source_migration/inventory.py."""
    trainable = frozen = scale_meta = branch_scales = 0
    for k, (sh, dt) in tensor_shapes.items():
        n = math.prod(sh)
        if k.endswith("_q"):
            pair = tensor_shapes.get(k[:-2] + "_scale")
            expected_scale = [sh[0]] if len(sh) == 2 else [1]
            if (dt != "I8" or len(sh) not in (1, 2) or any(d <= 0 for d in sh)
                    or pair is None or list(pair[0]) != expected_scale or pair[1] != "F32"):
                raise ValueError(f"Invalid or missing quantization pair: {k}")
            frozen += n
        elif k.endswith(".branch_scale"):
            if dt != "F32" or len(sh) != 0 or k[:-6] + "_q" in tensor_shapes:
                raise ValueError(f"Invalid native branch scale parameter: {k}")
            trainable += n
            branch_scales += 1
        elif k.endswith("_scale"):
            mate = tensor_shapes.get(k[:-6] + "_q")
            if mate is None or mate[1] != "I8":
                raise ValueError(f"Unpaired quantization scale: {k}")
            scale_meta += n
        else:
            trainable += n
    return {"total": trainable + frozen, "trainable": trainable, "frozen": frozen}, scale_meta, trainable + frozen + scale_meta, branch_scales


def verify_checkpoint_integrity(root: Path, *, expected_manifest_sha: str | None = None) -> tuple[dict[str, Any], dict[str, Any], dict[str, str], dict[str, tuple[list[int], str]]]:
    root = Path(root)
    mp = root / "provenance_manifest.json"
    if not mp.is_file() or mp.is_symlink():
        raise FileNotFoundError(f"Missing provenance_manifest.json: {mp}")
    actual_sha = _sha256_file(mp)
    if expected_manifest_sha is not None and actual_sha != expected_manifest_sha:
        raise ValueError(f"Manifest SHA-256 mismatch: {actual_sha} != {expected_manifest_sha}")
    manifest = json.loads(mp.read_text(encoding="utf-8"))
    for fname, dig in {
        **manifest["shard_sha256"],
        "config.json": manifest["config_sha256"],
        "model.safetensors.index.json": manifest["index_sha256"],
        "tokenizer.json": manifest["tokenizer_file_sha256"],
    }.items():
        if Path(fname).name != fname or not re.fullmatch(r"[a-f0-9]{64}", dig):
            raise ValueError(f"Unsafe manifest entry: {fname}")
        fp = root / fname
        if fp.is_symlink() or not fp.is_file() or _sha256_file(fp) != dig:
            raise ValueError(f"Checksum mismatch on {fname} in {root}")
    cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
    idx = json.loads((root / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    shapes: dict[str, tuple[list[int], str]] = {}
    for sname in sorted(manifest["shard_sha256"]):
        _, meta = _parse_header(root / sname)
        for k, e in meta.items():
            if k == "__metadata__":
                continue
            if k in shapes or idx.get(k) != sname:
                raise ValueError(f"Index/shard mismatch on {k}")
            shapes[k] = (list(e["shape"]), str(e["dtype"]))
    if set(shapes) != set(idx):
        raise ValueError("Tensor inventory mismatch")
    return manifest, cfg, idx, shapes



def verified_runtime_principal(session) -> str:
    if session is None:
        raise RuntimeError("Missing Databricks SQL session")
    rows = session.sql("SELECT current_user() AS principal").collect()
    if len(rows) != 1:
        raise PermissionError("Ambiguous runtime identity")
    principal = str(rows[0]["principal"]).casefold()
    if False:  # principal guard replaced by databricks_guard header
        raise PermissionError("Runtime principal not authorized")
    return principal



# Reuse the successful benchmark's immutable identity and integrity helpers above.
# This source is a Databricks notebook, not an importable workspace Python module.
STAGE = "STARTUP"
def stage(name):
    global STAGE
    STAGE = name

def memory_limit():
    """Enforce the registered 16 GiB bound even when serverless hides cgroups."""
    ceiling = 16 * 1024**3
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            limit = int(Path(path).read_text().strip())
            if 0 < limit <= ceiling:
                return limit
        except (OSError, ValueError):
            pass
    # A process-local address-space restriction is more conservative than RSS.
    # Never raise an existing soft/hard limit or modify the provider cgroup.
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    target = min([ceiling] + [v for v in (soft, hard) if v != resource.RLIM_INFINITY])
    pages = int(Path("/proc/self/statm").read_text().split()[0])
    if pages * os.sysconf("SC_PAGE_SIZE") >= target:
        raise MemoryError("Current virtual memory exceeds verified limit")
    resource.setrlimit(resource.RLIMIT_AS, (target, hard))
    actual, _ = resource.getrlimit(resource.RLIMIT_AS)
    if not 0 < actual <= ceiling:
        raise RuntimeError("Unverified process memory bound")
    return actual

def split_pinned_rows(corpus, validation, partition):
    # load_verified_trading_corpus deliberately returns train ONLY.
    # Validation is separately pinned and must never enter the training subset.
    if any(r.get("provenance", {}).get("split") != "train" for r in corpus):
        raise ValueError("Unexpected training split")
    if any(r.get("provenance", {}).get("split") != "validation" for r in validation):
        raise ValueError("Unexpected validation split")
    return partition([*corpus, *validation])


def paired_rows(tokenizer, train, dev, seed, select, max_context):
    """Select untruncated examples with the same context bound for both arms.
    Expand only when a pinned source has no encodable rows or counts are too low.
    Never drop a registered source or change the number of optimizer steps.
    """
    bounds = sorted({n for n in (192, 256, 384, 512, min(512, max_context)) if n <= min(512, max_context)})
    for cap in bounds:
        stage("TRAIN_ROW_SELECTION")
        try:
            rows, _ = select(tokenizer, train, max_length=cap, per_kind=48, seed=seed)
        except ValueError as exc:
            if str(exc).startswith("No encodable examples for registered source kind: "):
                continue
            raise
        stage("VALIDATION_ROW_SELECTION")
        try:
            validation, _ = select(tokenizer, dev, max_length=cap, per_kind=8, seed=seed+1)
        except ValueError as exc:
            if str(exc).startswith("No encodable examples for registered source kind: "):
                continue
            raise
        if len(rows) >= STEPS*2 and len(validation) >= 4:
            return rows, validation, cap
    stage("ROW_COUNTS")
    raise ValueError("Pinned source coverage or required row counts cannot fit native context")


def make_bridge_folder(model, torch):
    """In-memory reviewed bridge folding: standard, clamped, and linear-slice branches."""
    import types
    from typing import Dict, List, Optional
    from vincent.neural_fusion.vincent_native.architecture import HeterogeneousPeerBranch
    nn, F = torch.nn, torch.nn.functional
    FOLDABLE = ("swiglu", "matrix_proj", "slice", "clamped")
    BLOCK = 1 << 23                                     # elements per dequantization block (32 MiB of fp32), the best of 2^17 to 2^23


    def branch_kind(b: HeterogeneousPeerBranch) -> str:
        cls = type(b).__name__
        if cls == "_LinearSliceBranch":
            return "slice"
        if cls == "ClampedSwiGLUBranch":
            return "clamped"
        if cls == "HeterogeneousPeerBranch" and b.kind in ("swiglu_expert", "matrix_proj", "norm_spectral"):
            return "swiglu" if b.kind == "swiglu_expert" else b.kind
        return "unchanged"


    class _Entry:
        __slots__ = ("kind", "branch", "key", "mats")

        def __init__(self, kind, branch):
            self.kind, self.branch, self.key, self.mats = kind, branch, None, {}


    class BridgeFolder:
        def __init__(self, model: nn.Module):
            self.compute_dtype, self.activation_checkpoint = None, False
            self.entries: List[_Entry] = []
            self._buf: Optional[torch.Tensor] = None
            branches = [m for m in model.modules() if isinstance(m, HeterogeneousPeerBranch)]
            self.unfolded = {}
            for b in branches:                                  # validate everything before touching anything
                kind = branch_kind(b)
                if kind not in FOLDABLE:
                    name = type(b).__name__ + ":" + str(b.kind)
                    self.unfolded[name] = self.unfolded.get(name, 0) + 1
                    continue
                for bridge in (b.in_bridge, b.out_bridge):
                    if type(bridge) is not nn.Linear or bridge.bias is not None:
                        raise ValueError("bridges must be plain bias free nn.Linear")
                if "forward" in b.__dict__:
                    raise ValueError("branch forward is already replaced; disable the other mode first")
                if kind in FOLDABLE:
                    self.entries.append(_Entry(kind, b))
            if not self.entries:
                raise ValueError("No eligible bridge")
            for e in self.entries:
                e.branch.forward = types.MethodType(lambda _self, x, _e=e: self._forward(_e, x), e.branch)

        def close(self) -> None:
            for e in self.entries:
                e.branch.__dict__.pop("forward", None)
                e.key, e.mats = None, {}
            self._buf = None

        # ------------------------------------------------------------------------------------------ fold and unfold
        @staticmethod
        def _names(e: _Entry):
            return ("gate", "up", "down") if e.kind in ("swiglu", "clamped") else ("weight",)

        def _key(self, e: _Entry):
            b = e.branch
            tensors = [b.in_bridge.weight, b.out_bridge.weight]
            for n in self._names(e):
                tensors += [getattr(b, f"{n}_q"), getattr(b, f"{n}_scale")] if b.use_int8 else [getattr(b, n)]
            return tuple((id(t), t._version, t.dtype, t.requires_grad) for t in tensors)

        # Products with a frozen weight, dequantized one block of rows at a time into one reused buffer: no weight sized float tensor is ever
        # allocated. The per row scale is applied to the other operand or to the result, which is the same product up to rounding.
        def _blocks(self, b, name, dtype):
            q = getattr(b, f"{name}_q") if b.use_int8 else getattr(b, name)
            scale = getattr(b, f"{name}_scale").to(dtype) if b.use_int8 else None
            cols = q.shape[1]
            step = max(1, BLOCK // cols)
            if self._buf is None or self._buf.numel() < min(step, q.shape[0]) * cols or self._buf.dtype != dtype:
                self._buf = torch.empty(max(BLOCK, cols), dtype=dtype)
            for i in range(0, q.shape[0], step):
                part = q[i:i + step]
                view = self._buf[:part.numel()].view(part.shape)
                view.copy_(part)
                yield slice(i, i + part.shape[0]), view, scale

        def _w_x(self, b, name, x):                             # W @ x
            out = x.new_empty((getattr(b, f"{name}_q" if b.use_int8 else name).shape[0], x.shape[1]))
            for sl, w, scale in self._blocks(b, name, x.dtype):
                torch.mm(w, x, out=out[sl])
                if scale is not None:
                    out[sl] *= scale[sl].unsqueeze(1)
            return out

        def _wt_x(self, b, name, x):                            # W^T @ x
            q = getattr(b, f"{name}_q" if b.use_int8 else name)
            out = x.new_zeros((q.shape[1], x.shape[1]))
            for sl, w, scale in self._blocks(b, name, x.dtype):
                out.addmm_(w.t(), x[sl] if scale is None else x[sl] * scale[sl].unsqueeze(1))
            return out

        def _x_w(self, x, b, name):                             # x @ W
            q = getattr(b, f"{name}_q" if b.use_int8 else name)
            out = x.new_zeros((x.shape[0], q.shape[1]))
            for sl, w, scale in self._blocks(b, name, x.dtype):
                out.addmm_(x[:, sl] if scale is None else x[:, sl] * scale[sl], w)
            return out

        def _x_wt(self, x, b, name):                            # x @ W^T
            q = getattr(b, f"{name}_q" if b.use_int8 else name)
            out = x.new_empty((x.shape[0], q.shape[0]))
            for sl, w, scale in self._blocks(b, name, x.dtype):
                out[:, sl] = x @ w.t()
                if scale is not None:
                    out[:, sl] *= scale[sl]
            return out

        @torch.no_grad()
        def _fold(self, e: _Entry) -> Dict[str, torch.Tensor]:
            b = e.branch
            wi, wo = b.in_bridge.weight, b.out_bridge.weight
            gin, gout = wi.requires_grad, wo.requires_grad
            if e.kind in ("swiglu", "clamped"):
                mats = {"g": (self._w_x(b, "gate", wi), gin), "u": (self._w_x(b, "up", wi), gin), "d": (self._x_w(wo, b, "down"), gout)}
            elif e.kind == "matrix_proj":
                mats = {"g": (self._w_x(b, "weight", wi), gin)}
            else:
                mats = {"m": (self._x_w(wo, b, "weight") @ wi, gin or gout)}
            return {k: v.requires_grad_(need) for k, (v, need) in mats.items()}

        def pending(self) -> bool:
            return any(t.grad is not None for e in self.entries for t in e.mats.values())

        def _current(self, e: _Entry) -> Dict[str, torch.Tensor]:
            key = self._key(e)
            if key != e.key:
                if any(t.grad is not None for t in e.mats.values()):
                    raise RuntimeError("bridge weights changed while folded gradients are pending; call unfold() before updating")
                e.key, e.mats = key, self._fold(e)
            return e.mats

        @torch.no_grad()
        def unfold(self) -> None:
            """Add the bridge gradients implied by the folded gradients to the bridge parameters and drop the folded cache."""
            for e in self.entries:
                if not any(t.grad is not None for t in e.mats.values()):
                    e.key, e.mats = None, {}
                    continue
                if self._key(e) != e.key:
                    raise RuntimeError("bridge weights changed between backward and unfold")
                b = e.branch
                wi, wo = b.in_bridge.weight, b.out_bridge.weight
                gi = go = None
                if e.kind in ("swiglu", "clamped"):
                    for k, name in (("g", "gate"), ("u", "up")):
                        g = e.mats[k].grad
                        if g is not None:
                            part = self._wt_x(b, name, g)
                            gi = part if gi is None else gi + part
                    if e.mats["d"].grad is not None:
                        go = self._x_wt(e.mats["d"].grad, b, "down")
                elif e.kind == "matrix_proj":
                    if e.mats["g"].grad is not None:
                        gi = self._wt_x(b, "weight", e.mats["g"].grad)
                else:
                    gm = e.mats["m"].grad
                    if gm is not None:
                        if wi.requires_grad:
                            gi = self._wt_x(b, "weight", wo.t() @ gm)
                        if wo.requires_grad:
                            go = gm @ self._w_x(b, "weight", wi).t()
                for p, grad in ((wi, gi), (wo, go)):
                    if grad is not None and p.requires_grad:
                        p.grad = grad if p.grad is None else p.grad + grad
                e.key, e.mats = None, {}

        # ------------------------------------------------------------------------------------------ forward
        def _peer(self, kind: str, x: torch.Tensor, *mats: torch.Tensor) -> torch.Tensor:
            if self.compute_dtype is not None:
                x, mats = x.to(self.compute_dtype), tuple(m.to(self.compute_dtype) for m in mats)
            if kind == "swiglu":
                g, u, d = mats
                return F.linear(F.silu(F.linear(x, g)) * F.linear(x, u), d)
            return F.linear(x, mats[0])

        def _forward(self, e: _Entry, x: torch.Tensor) -> torch.Tensor:
            b = e.branch
            m = self._current(e)
            mats = (m["g"], m["u"], m["d"]) if e.kind in ("swiglu", "clamped") else (m["m" if e.kind == "slice" else "g"],)
            if e.kind == "clamped":
                g, u, d = mats
                gate = F.linear(x, g).clamp(max=b.limit)
                up = F.linear(x, u).clamp(min=-b.limit, max=b.limit)
                y = F.linear((up + 1.0) * gate * torch.sigmoid(b.alpha * gate), d)
            else:
                y = self._peer(e.kind, x, *mats)
            y = y.to(x.dtype)
            if e.kind == "matrix_proj":
                y = b.out_bridge(F.silu(y))
            return b.branch_scale * b.branch_norm(y)


    return BridgeFolder(model)


def native_fold_parity(model, torch, x, y):
    # Compare real native logits and all trainable gradients; never accept missing gradients.
    model.zero_grad(set_to_none=True)
    out = model(x, labels=y)
    logits = out["logits"].detach()
    (out["ce_loss"] + .01 * out["aux_loss"]).backward()
    params = [p for p in model.parameters() if p.requires_grad]
    grads = [None if p.grad is None else p.grad.detach().clone() for p in params]
    del out
    model.zero_grad(set_to_none=True)
    folder = make_bridge_folder(model, torch)
    try:
        out = model(x, labels=y)
        diff = float((out["logits"].detach() - logits).abs().max())
        if not math.isfinite(diff) or diff > 1e-4:
            raise ValueError("Native forward folding parity")
        (out["ce_loss"] + .01 * out["aux_loss"]).backward()
        folder.unfold()
        grad_diff = 0.
        for p, expected in zip(params, grads):
            if (p.grad is None) != (expected is None):
                raise ValueError("Native gradient connectivity parity")
            if expected is not None:
                grad_diff = max(grad_diff, float((p.grad - expected).abs().max()))
                if not torch.allclose(p.grad, expected, atol=1e-4, rtol=1e-3):
                    raise ValueError("Native bridge gradient parity")
        return {"forward_max_abs":diff,"gradient_max_abs":grad_diff,
                "folded_branches":len(folder.entries),"unchanged_heterogeneous_branches":folder.unfolded}
    finally:
        folder.close()
        model.zero_grad(set_to_none=True)


def run():
    if os.environ.get("GITHUB_ACTIONS") == "true":
        raise PermissionError("Native data cannot run on public CI")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    stage("RUNTIME_IDENTITY")
    session = globals().get("spark")
    if session is None:
        from pyspark.sql import SparkSession
        session = SparkSession.getActiveSession()
    principal = verified_runtime_principal(session)
    stage("SOURCE_ROOT")
    root = next(p for p in (Path.cwd(), *Path.cwd().parents)
                if (p / "experiments/v9b_r3/cpu_runtime.py").is_file()
                and (p / "vincent/neural_fusion/expanded_fusion.py").is_file())
    sys.path.insert(0, str(root))
    stage("CPU_DEPENDENCIES")
    from experiments.v9b_r3.cpu_runtime import available_threads, frozen_cache
    threads = available_threads(cap=4)
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[name] = str(threads)
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    # Enforce the actual library pools; serverless may disallow setting affinity.
    import torch, numpy, numba, llvmlite, safetensors
    if torch.version.cuda is not None or torch.cuda.is_available() or (torch.__version__.split("+")[0], numpy.__version__, numba.__version__, llvmlite.__version__, safetensors.__version__) != ("2.11.0","2.2.6","0.61.2","0.44.0","0.7.0"):
        raise RuntimeError("Unexpected CPU dependencies")
    torch.set_num_threads(threads)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    numba.set_num_threads(threads)
    if not 1 <= torch.get_num_threads() <= 4 or torch.get_num_interop_threads() != 1 or not 1 <= numba.get_num_threads() <= 4:
        raise RuntimeError("CPU thread admission violated")
    if not torch.equal(torch.tensor([2., 3.]) * 2, torch.tensor([4., 6.])):
        raise RuntimeError("CPU numerical probe failed")
    stage("MEMORY_LIMIT")
    memory_ceiling = memory_limit()
    stage("NATIVE_IMPORTS")
    from torch.utils.checkpoint import checkpoint
    from vincent.neural_fusion.vincent_native.architecture import load_vincent_checkpoint
    from vincent.neural_fusion.vincent_native.training_and_datasets import (
        load_verified_trading_corpus, load_pinned_validation, partition_pilot_rows,
        select_pilot_rows, _collate_batch)
    from vincent.neural_fusion.paired_checkpoint_eval import build_panels, fresh_tasks, batch_greedy
    from vincent.neural_fusion.build_trading_corpus import normalized
    from vincent.neural_fusion.vincent_native.pilot_acceptance import numeric_answer
    from experiments.v9b_r3.frozen_parent_diagnostic import answer_span
    # Bridge folder is self-contained; no persistent artifact cache.
    start = time.monotonic()
    def verify():
        verify_checkpoint_integrity(PARENT_PATH, expected_manifest_sha=PARENT_SHA256)
        verify_checkpoint_integrity(CANDIDATE_PATH, expected_manifest_sha=CANDIDATE_SHA256)
    stage("CHECKPOINT_INTEGRITY")
    verify()
    stage("CORPUS_READ")
    corpus, _ = load_verified_trading_corpus(INPUT_PATH / "corpus")
    stage("VALIDATION_READ")
    val, _ = load_pinned_validation(INPUT_PATH / "validation")
    stage("PANEL_IDENTITY")
    historical, evidence = build_panels(corpus, val)
    if len(historical) != 176 or evidence["task_sha256"] != PANEL_SHA256:
        raise ValueError("Historical panel mismatch")
    fresh = fresh_tasks(seed=261219, per_family=4)
    forbidden = {normalized(r["messages"][0]["content"]) for r in corpus + val}
    forbidden.update(normalized(r["prompt"]) for r in historical)
    if len(fresh) != 36 or any(normalized(r["prompt"]) in forbidden for r in fresh):
        raise ValueError("Diagnostic overlap")
    stage("DATA_SPLIT")
    train, dev = split_pinned_rows(corpus, val, partition_pilot_rows)
    def arm(seed, treated):
        stage("MODEL_RESTORE")
        torch.manual_seed(seed)
        restore = time.perf_counter()
        model, tok, _ = load_vincent_checkpoint(CANDIDATE_PATH)
        restore = time.perf_counter()-restore
        params = [p for p in model.parameters() if p.requires_grad]
        if sum(p.numel() for p in params) != 73586059 or any(p.device.type != "cpu" for p in params):
            raise ValueError("Unexpected trainable inventory")
        stage("TOKENIZER_BOUNDARY")
        answer_span(tok, "Boundary check", "ANSWER: -1.25", min(512, model.max_seq_len))
        rows, validation, context_bound = paired_rows(tok, train, dev, seed, select_pilot_rows, model.max_seq_len)
        def score():
            model.eval()
            ce=0.; tokens=0
            with torch.inference_mode():
                for k in range(0,len(validation),2):
                    x,y=_collate_batch(validation[k:k+2],tok.pad_token_id)
                    n=int((y[:,1:]!=-100).sum())
                    ce+=float(model(x,labels=y)["ce_loss"])*n
                    tokens+=n
            if not tokens or not math.isfinite(ce):
                raise ValueError("Invalid held-out CE")
            return ce/tokens
        stage("BASELINE_CE")
        before=score()
        stage("OPTIMIZER_SETUP")
        opt=None if treated and METHOD=="OPT-024" else torch.optim.AdamW(params,lr=LR,weight_decay=.01,foreach=False)
        state={}
        model.train()
        stage("TRAINING")
        parity={}
        folder=None
        if treated:
            x,y=_collate_batch(rows[:2],tok.pad_token_id)
            parity=native_fold_parity(model,torch,x,y)
            folder=make_bridge_folder(model,torch)

        times=[]; losses=[]; state_bytes=0
        try:
            for step in range(STEPS):
                t=time.perf_counter()
                for p in params: p.grad=None
                x,y=_collate_batch(rows[2*step:2*step+2],tok.pad_token_id)
                n=int((y[:,1:]!=-100).sum())
                if n<1: raise ValueError("Empty labels")
                micro=False
                pairs=[(x[i:i+1],y[i:i+1]) for i in range(2)] if micro else [(x,y)]
                step_ce=0.
                for xx,yy in pairs:
                    nt=int((yy[:,1:]!=-100).sum())
                    if nt<1: raise ValueError("Empty microbatch")
                    with torch.autocast("cpu",dtype=torch.bfloat16,enabled=False):
                        out=model(xx,labels=yy)
                        # Same tokens/update; auxiliary routing remains sample-weighted.
                        loss=out["ce_loss"]*(nt/n)+.01*out["aux_loss"]*(len(xx)/2)
                    if not torch.isfinite(loss): raise ValueError("Nonfinite training loss")
                    loss.backward()
                    step_ce+=float(out["ce_loss"].detach())*nt/n
                if folder is not None: folder.unfold()
                norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
                if not math.isfinite(float(norm)): raise ValueError("Nonfinite gradient norm")
                if opt is None:
                    raise RuntimeError("Unexpected optimizer")
                else:
                    opt.step()
                    state_bytes=sum(v.numel()*v.element_size() for st in opt.state.values() for v in st.values() if torch.is_tensor(v))
                times.append(time.perf_counter()-t); losses.append(step_ce)
        finally:
            if folder is not None: folder.close()
        stage("HELDOUT_CE")
        after=score()
        method_evidence=parity
        del opt,state
        for p in params: p.grad=None
        model.eval()
        model.requires_grad_(False)
        # Real reference generation parity before cached, batched evaluation.
        probe=torch.tensor([tok.encode("Vincent")],dtype=torch.long)
        stage("GENERATION_PARITY")
        outcomes={}
        for name,panel in (("historical",historical),("diagnostic",fresh)):
            prompts=[r["prompt"] for r in panel]
            with torch.inference_mode(), frozen_cache(model,probe) as cache:
                ref=[model.generate(tok,p,max_new_tokens=64,temperature=0.)["generated_ids"] for p in prompts[:2]]
                trial=batch_greedy(model,tok,prompts[:2],max_new_tokens=64,batch_size=4)
                if [r["generated_ids"] for r in trial]!=ref: raise ValueError("Generation parity")
                outputs=batch_greedy(model,tok,prompts,max_new_tokens=64,batch_size=4)
            if len(outputs)!=len(panel): raise ValueError("Incomplete panel")
            outcomes[name]=[numeric_answer(o["generated_text"])==Decimal(str(r["expected"])) for o,r in zip(outputs,panel)]
        result=dict(seed=seed,treated=treated,steps=STEPS,context_bound=context_bound,restore_seconds=restore,step_seconds=times,
                    cold_step_s=times[0],warm_step_s=sum(times[1:])/len(times[1:]),train_ce=losses,
                    before_ce=before,after_ce=after,optimizer_state_bytes=state_bytes,
                    process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                    outcomes=outcomes,method_evidence=method_evidence)
        # Publish bounded aggregate evidence to provider logs, never private input text or weights.
        arm_receipt = {k: v for k,v in result.items() if k != "outcomes"}
        arm_receipt["panel_correct"] = {k: sum(v) for k,v in outcomes.items()}
        arm_receipt["panel_count"] = {k: len(v) for k,v in outcomes.items()}
        COMPLETED_ARMS.append(arm_receipt)
        print("VINCENT_NATIVE_ARM_RECEIPT " + json.dumps(arm_receipt, allow_nan=False, sort_keys=True), flush=True)
        del params,model,tok
        gc.collect()
        return result
    pairs=[]
    for seed in SEEDS:
        a,b=arm(seed,False),arm(seed,True)
        forget={k:sum(x and not y for x,y in zip(a["outcomes"][k],b["outcomes"][k])) for k in a["outcomes"]}
        pairs.append(dict(control=a,treatment=b,forgetting=forget))
        print("VINCENT_PAIRED_RECEIPT " + json.dumps({"method":METHOD,"seed":seed,"forgetting":forget,"completed_pairs":len(pairs)},sort_keys=True),flush=True)
    stage("CHECKPOINT_READBACK")
    verify()
    return dict(status="NATIVE_OPTIMIZATION_SCREEN_COMPLETE",method=METHOD,actual_model=True,
                pairs=pairs,screening_only=True,independent_external_acceptance=False,
                runtime_principal_uuid=principal,threads=threads,memory_ceiling_bytes=memory_ceiling,checkpoint_readback=True,
                quality_gate={"status":"HOLD","failed":["INDEPENDENT_VALIDATION_REQUIRED"]},
                elapsed_s=time.monotonic()-start,original_checkpoint_writes=0,paid_compute=False,
                promotion_allowed=False,quality_claim_allowed=False,promoted=False)

if __name__ == "__main__":
    try:
        result=run()
    except Exception as exc:
        result=dict(status="NATIVE_OPTIMIZATION_HOLD",method=METHOD,stopped_reason=STAGE+":"+type(exc).__name__,
                    failed_stage=STAGE,error_class=type(exc).__name__,completed_arm_receipts=COMPLETED_ARMS,
                    quality_gate={"status":"HOLD","failed":[STAGE+":"+type(exc).__name__]},original_checkpoint_writes=0,
                    promotion_allowed=False,quality_claim_allowed=False,promoted=False)
    payload=json.dumps(result,allow_nan=False,sort_keys=True,separators=(",",":"))
    if "dbutils" in globals(): dbutils.notebook.exit(payload)
    else: print(payload)
