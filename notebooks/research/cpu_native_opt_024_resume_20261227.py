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

METHOD = "OPT-024"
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


def projected_adamw_step(torch, params, state, seed, lr, rank=32):
    """Fixed orthonormal rank-r gradient projection with compressed AdamW moments."""
    with torch.no_grad():
        for index,p in enumerate(params):
            if p.grad is None:
                continue
            g = p.grad
            if p.dtype != torch.float32 or g.is_sparse:
                raise ValueError("Expected dense FP32 gradients")
            if index not in state:
                side = None
                basis = None
                if p.ndim == 2 and min(p.shape) >= 2 * rank:
                    side = "left" if p.shape[0] <= p.shape[1] else "right"
                    rng = torch.Generator(device="cpu").manual_seed(seed + 1009 * (index + 1))
                    basis = torch.linalg.qr(torch.randn((min(p.shape),rank),generator=rng),mode="reduced").Q.contiguous()
                    if not torch.allclose(basis.T @ basis, torch.eye(rank), atol=1e-4,rtol=1e-4):
                        raise ValueError("Projection orthonormality")
                z = basis.T @ g if side == "left" else g @ basis if side == "right" else g
                state[index] = dict(side=side,basis=basis,m=torch.zeros_like(z),v=torch.zeros_like(z),step=0)
            st = state[index]
            basis,side = st["basis"],st["side"]
            z = basis.T @ g if side == "left" else g @ basis if side == "right" else g
            st["step"] += 1
            t = st["step"]
            st["m"].lerp_(z,.1)
            st["v"].mul_(.999).addcmul_(z,z,value=.001)
            update = (st["m"] / (1-.9**t)) / ((st["v"] / (1-.999**t)).sqrt() + 1e-8)
            p.mul_(1-lr*.01)
            if side == "left":
                p.addmm_(basis,update,alpha=-lr)
            elif side == "right":
                p.addmm_(update,basis.T,alpha=-lr)
            else:
                p.add_(update,alpha=-lr)
    return sum(v.numel()*v.element_size() for st in state.values() for v in st.values() if torch.is_tensor(v))


def projected_optimizer_selftest(torch):
    # Identity subspace (dense fallback) must match actual AdamW over two updates.
    a=torch.nn.Parameter(torch.ones(3)); b=torch.nn.Parameter(a.detach().clone())
    ref=torch.optim.AdamW([a],lr=LR,weight_decay=.01,foreach=False)
    state={}
    for _ in range(2):
        a.grad=torch.tensor([.1,-.2,.3]); b.grad=a.grad.clone()
        ref.step(); projected_adamw_step(torch,[b],state,131,LR)
    if not torch.allclose(a,b,atol=1e-7,rtol=1e-6):
        raise ValueError("Dense AdamW reference mismatch")
    for shape in ((8,12),(12,8)):
        p=torch.nn.Parameter(torch.ones(shape)); p.grad=torch.arange(p.numel(),dtype=torch.float32).reshape(shape)/100
        state={}
        size=projected_adamw_step(torch,[p],state,131,LR,rank=2)
        st=state[0]; basis=st["basis"]
        z=basis.T@p.grad if st["side"]=="left" else p.grad@basis
        u=z/(z.abs()+1e-8)
        expected=torch.ones_like(p)*(1-LR*.01)-LR*(basis@u if st["side"]=="left" else u@basis.T)
        if size>=p.numel()*8 or not torch.allclose(p,expected,atol=2e-7,rtol=1e-6):
            raise ValueError("Projected state/update mismatch")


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
    projected_optimizer_selftest(torch)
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
                norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
                if not math.isfinite(float(norm)): raise ValueError("Nonfinite gradient norm")
                if opt is None:
                    state_bytes=projected_adamw_step(torch,params,state,seed,LR)
                else:
                    opt.step()
                    state_bytes=sum(v.numel()*v.element_size() for st in opt.state.values() for v in st.values() if torch.is_tensor(v))
                times.append(time.perf_counter()-t); losses.append(step_ce)
        finally:
            pass
        stage("HELDOUT_CE")
        after=score()
        method_evidence={"fixed_projection_rank":32,"projected_parameters":sum(st["basis"] is not None for st in state.values()),"dense_gradients_computed":True}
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
