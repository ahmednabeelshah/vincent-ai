"""Build notebooks/vincent_quant_32b_a10_v7_memory.ipynb: the V6 notebook (1024-token stress test, validation-only LR
grid, one frozen-test gate) on the V7 memory runtime, built from the owner-run V6 failure
(runs/gpu_smoke/quant_32b_a10_v6_stress_fail_20261209.json: "reserved VRAM exceeds stop fraction" in the stress test).

Same model and limits as V6 (Qwen3-32B NF4, LoRA rank 64 / alpha 128 on 448 targets, 1024 tokens, 0.90 VRAM stop).
V7 adds: expandable-segment allocator set before CUDA starts, cache release after prepare, the 0.90 limit enforced by
the allocator (per-process memory fraction), exact activation offload of checkpointed layer inputs (live
gradient-equivalence check on the GPU before any step), per-layer memory profile, exact memory capture at every
failure (exit JSON + files in the checkpoint destination), the owner's dataset repair (lossless scanner compaction +
whole over-length rows filtered, strict limits for full training) and the checkpoint-destination write probe. RUN defaults to "no".

    python scripts/build_quant_v7_notebook.py            # writes the .ipynb
    python scripts/build_quant_v7_notebook.py --check    # fails if the committed .ipynb is stale
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "vincent_quant_32b_a10_v7_memory.ipynb"
CELLS = []
# Code the notebook executes from the repository checkout. Their SHA-256 are embedded in the notebook and re-checked
# before anything runs, so the notebook only ever executes the exact code it was generated (and CPU-tested) against,
# whichever way the checkout was obtained (Databricks Git folder or git clone of the pinned commit).
PINNED_SOURCES = ("vincent/quant/training/v5_offload.py", "vincent/quant/training/v7_memory.py",
                  "vincent/quant/training/v7_data.py", "vincent/quant/training/scanner_repair.py",
                  "vincent/quant/training/persistence.py",
                  "vincent/quant/training/adapter_store.py", "vincent/quant/training/quality.py",
                  "vincent/quant/training/data.py", "vincent/quant/training/a10g_offload_spec.py",
                  "vincent/quant/training/manifest.py", "configs/quant_a10g_32b_rank64.yaml")
GPU_CONFIRM_PHRASE = "I-RUN-THIS-ON-ONE-A10G"


def pinned_hashes() -> dict:
    return {rel: hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() for rel in PINNED_SOURCES}


def md(text):
    CELLS.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)})


def code(text):
    CELLS.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                  "source": text.strip("\n").splitlines(keepends=True)})


md("""
# Vincent Quant V7 — memory-hardened 1024-token stress test + quality training (A10G, Qwen3-32B rank 64)

**Owner-run only. `RUN=no` by default: nothing downloads, nothing touches the GPU. Run All; no code to paste.**

**Why V7.** The owner-run V6 stress job (2026-12-09) stopped with `reserved VRAM exceeds stop fraction` and recorded no
stress measurement. Its exit JSON shows, before the first step: the embedding/head offload freed 2.898 GiB of
allocations but returned 0 bytes to the device (reserved stayed 18.695 GiB, device free unchanged), and after the
adapter 2.086 GiB was cached-but-unused with only 0.700 GiB of reservation left to the 19.854 GiB limit. One 1024-token
step needs an estimated ~1.7 GiB more (analytic; `v7_memory.activation_memory_estimate`). Allocations fit; the
fragmented reservation did not (`v7_memory.diagnose_v6_failure`, printed in cell 2).

**What V7 changes** (unchanged: Qwen3-32B NF4, LoRA r64/a128 on 448 targets, 1024 tokens, 0.90 limit, CPU AdamW,
disk FP32 endpoints, chunked loss, validation-only selection, one frozen-test gate):
1. `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, set in cell 2 before CUDA starts; whether segments really are
   expandable is read back from the allocator after the load;
2. cache release after the adapter is built and before the stress test; from then on the 0.90 limit is enforced by the
   allocator itself (`set_per_process_memory_fraction`), so cached blocks are freed before the limit is crossed;
3. `ACT_OFFLOAD=yes`: the checkpointed decoder-layer inputs (0.625 GiB at 1024 tokens) live in host memory, copied bit
   for bit, with a device RNG anchor so LoRA-dropout masks are replayed exactly; cell 6b proves gradient equivalence ON
   THIS GPU (offload vs. no offload vs. a no-offload control) before any training step and stops otherwise;
4. exact memory numbers at every phase and at EVERY failure (allocated / reserved / peaks / device free / fragmentation
   / segments / largest free block / allocator OOM message), a per-decoder-layer forward/backward/recompute profile,
   and (`MEMORY_HISTORY`) an allocator trace of the stress test, written to `<CKPT_DEST>/memory/`;
5. the dataset repair from the owner's V6 run: whole over-length rows are filtered (never truncated) from the FULL
   splits before the subsets are drawn; full training refuses a repair above `MAX_OVERLENGTH_FRACTION` overall or
   `MAX_FAMILY_OVERLENGTH_FRACTION` per family; `STAGES=stress` records and never refuses;
6. the checkpoint-destination write probe (mkdir, write+fsync, read back, rename file and directory, delete) runs before
   the model loads.

**Setup.** Import this `.ipynb` (Databricks UI, or the Termux controller `scripts/termux/vincent_v7.sh`, which uses the
Databricks CLI profile already saved on the phone and never asks for or stores a token). Make the repository available
at `REPO_ROOT` (Git folder on `dev/quant-intelligence`); the notebook re-hashes the modules it imports
(`PINNED_SOURCES`). Set `CKPT_DEST` to a Unity Catalog Volume, `LICENSE_ACK`, and, to touch the GPU, `RUN=yes` and
`CONFIRM_GPU` = the phrase in cell 1 typed by hand. Start with `STAGES=stress`.

**Resume.** As V6: `RESUME=auto` continues a matching run in `CKPT_DEST` from its newest valid checkpoint; a different
config is refused. V7 uses its own destination (default `.../vincent/quant_v7`): V6 checkpoints have a different config
hash and are never resumed.

Nothing in V7 has been executed on a GPU by this repository: the stress test, not this text, decides whether it fits.
No promotion follows from this notebook.
""")
code("""
# Same validated stack as V5 (skip if already installed on this cluster).
%pip install -q "bitsandbytes==0.50.2" "transformers==5.8.1" "peft==0.22.0" "accelerate==1.13.0" "safetensors==0.8.0"
""")
code("""
dbutils.library.restartPython()  # noqa: F821 - Databricks builtin; skip this cell outside Databricks
""")
md("## 1. Parameters and stopping conditions")
code("""
import gc, hashlib, json, math, os, shutil, sys, time, traceback
from pathlib import Path
T0 = time.time()
NOTEBOOK_BUILD = "V7_MEMORY_STRESS_LRGRID"

def widget(name, default):
    try:
        dbutils.widgets.text(name, default)          # noqa: F821
        return dbutils.widgets.get(name).strip()     # noqa: F821
    except NameError:
        return os.environ.get(name, default).strip()

def flag(name, default="no"):
    return widget(name, default).lower() in ("yes", "true", "1")

RUN = flag("RUN")                                                         # must be set explicitly
CONFIRM_GPU = widget("CONFIRM_GPU", "")         # GPU guard: type GPU_CONFIRM_PHRASE by hand, in addition to RUN=yes
GPU_CONFIRM_PHRASE = "@@GPU_CONFIRM_PHRASE@@"
LICENSE_ACK = widget("LICENSE_ACK", "")                                   # "<name> <YYYY-MM-DD>"
STAGES = widget("STAGES", "all").lower()                                  # all | stress
REPO_ROOT = widget("REPO_ROOT", "/Workspace/Repos/<user>/vincent-ai")     # checkout of branch dev/quant-intelligence
REPO_COMMIT = widget("REPO_COMMIT", "")          # optional: require this git commit at REPO_ROOT (full or short sha)
TRAIN_JSONL = widget("TRAIN_JSONL", "")          # blank: <REPO_ROOT>/data/quant/corpus_v1/train_chat.jsonl.gz
VALIDATION_JSONL = widget("VALIDATION_JSONL", "")  # blank: <REPO_ROOT>/data/quant/corpus_v1/validation_chat.jsonl.gz
EVAL_SET_DIR = widget("EVAL_SET_DIR", "")        # frozen TEST eval set; blank: <REPO_ROOT>/data/quant/eval/frozen_test_v1
TEST_JSONL = widget("TEST_JSONL", "")            # optional extra held-out rows the split guard must keep out of training
BASE_REPLIES = widget("BASE_REPLIES", "")        # optional recorded base replies on EVAL_SET_DIR
CKPT_DEST = widget("CKPT_DEST", "/Volumes/<catalog>/<schema>/<volume>/vincent/quant_v7")
LR_GRID = tuple(float(x) for x in widget("LR_GRID", "1e-5,2e-5,5e-5").split(",") if x.strip())
TRAIN_ROWS = int(widget("TRAIN_ROWS", "1200"))   # family-balanced training subset (0 = all rows)
VAL_ROWS = int(widget("VAL_ROWS", "96"))         # family-balanced validation subset used for every selection decision
PACKING = widget("PACKING", "block").lower()     # block (conversations share a sequence, masked) | none
MAX_STEPS = int(widget("MAX_STEPS", "0"))        # per LR candidate; 0 = one pass over the packed training sequences
WARMUP_FRACTION = float(widget("WARMUP_FRACTION", "0.1"))
MIN_LR_FRACTION = float(widget("MIN_LR_FRACTION", "0.1"))
EVAL_EVERY = int(widget("EVAL_EVERY", "25"))
PATIENCE = int(widget("PATIENCE", "2"))
MIN_DELTA = float(widget("MIN_DELTA", "0.002"))
WEIGHT_DECAY = float(widget("WEIGHT_DECAY", "0.01"))
LORA_DROPOUT = float(widget("LORA_DROPOUT", "0.05"))
STRESS_STEPS = int(widget("STRESS_STEPS", "2"))
GEN_MAX_NEW_TOKENS = int(widget("GEN_MAX_NEW_TOKENS", "256"))
KEEP_LAST = int(widget("KEEP_LAST", "1"))
RESUME_MODE = widget("RESUME", "auto").lower()  # auto: continue a matching run in CKPT_DEST | yes | no
RESUME = RESUME_MODE in ("auto", "yes", "true", "1")
LOSS_IMPL = widget("LOSS_IMPL", "chunked").lower()  # chunked: supervised-token head+CE in chunks | full: V5 full logits
ALLOW_SMALL_DATA_FEASIBILITY = flag("ALLOW_SMALL_DATA_FEASIBILITY")
SEED = int(widget("SEED", "8401"))
MAX_MINUTES = float(widget("MAX_MINUTES", "600"))
STEP_TIMEOUT_S = float(widget("STEP_TIMEOUT_S", "300"))
VRAM_STOP_FRACTION = float(widget("VRAM_STOP_FRACTION", "0.90"))
SEQ_LEN = 1024                                   # the validated sequence limit; the stress test runs exactly this length
# ---- V7 memory knobs (numerically exact; not part of the config hash) and the dataset repair limits (part of it)
ALLOC_CONF = widget("ALLOC_CONF", "expandable_segments:True")   # PYTORCH_CUDA_ALLOC_CONF entries to set before CUDA
ACT_OFFLOAD = flag("ACT_OFFLOAD", "yes")         # checkpointed layer inputs in host memory (exact; checked on the GPU)
PROFILE_LAYERS = flag("PROFILE_LAYERS", "yes")   # per-decoder-layer memory profile during the stress test
MEMORY_HISTORY = int(widget("MEMORY_HISTORY", "100000"))   # allocator trace entries during the stress test (0 = off)
MAX_OVERLENGTH_FRACTION = float(widget("MAX_OVERLENGTH_FRACTION", "0.10"))          # full training only
MAX_FAMILY_OVERLENGTH_FRACTION = float(widget("MAX_FAMILY_OVERLENGTH_FRACTION", "0.25"))
ALLOC_KEYS = ("expandable_segments", "garbage_collection_threshold", "max_split_size_mb", "roundup_power2_divisions")
RT = None
STATE = {"stop": None, "stages": {}, "params": dict(RUN=RUN, license_ack_present=bool(LICENSE_ACK), STAGES=STAGES,
         REPO_ROOT=REPO_ROOT, CKPT_DEST=CKPT_DEST, LR_GRID=LR_GRID, TRAIN_ROWS=TRAIN_ROWS, VAL_ROWS=VAL_ROWS,
         PACKING=PACKING, MAX_STEPS=MAX_STEPS, WARMUP_FRACTION=WARMUP_FRACTION, MIN_LR_FRACTION=MIN_LR_FRACTION,
         EVAL_EVERY=EVAL_EVERY, PATIENCE=PATIENCE, MIN_DELTA=MIN_DELTA, WEIGHT_DECAY=WEIGHT_DECAY,
         LORA_DROPOUT=LORA_DROPOUT, STRESS_STEPS=STRESS_STEPS, GEN_MAX_NEW_TOKENS=GEN_MAX_NEW_TOKENS,
         KEEP_LAST=KEEP_LAST, RESUME=RESUME_MODE, LOSS_IMPL=LOSS_IMPL, REPO_COMMIT=REPO_COMMIT,
         gpu_confirmed=CONFIRM_GPU == GPU_CONFIRM_PHRASE, ALLOW_SMALL_DATA_FEASIBILITY=ALLOW_SMALL_DATA_FEASIBILITY, SEED=SEED,
         MAX_MINUTES=MAX_MINUTES, STEP_TIMEOUT_S=STEP_TIMEOUT_S, VRAM_STOP_FRACTION=VRAM_STOP_FRACTION, SEQ_LEN=SEQ_LEN,
         ALLOC_CONF=ALLOC_CONF, ACT_OFFLOAD=ACT_OFFLOAD, PROFILE_LAYERS=PROFILE_LAYERS, MEMORY_HISTORY=MEMORY_HISTORY,
         MAX_OVERLENGTH_FRACTION=MAX_OVERLENGTH_FRACTION, MAX_FAMILY_OVERLENGTH_FRACTION=MAX_FAMILY_OVERLENGTH_FRACTION)}

def stop(reason, resumable=False):
    if STATE["stop"] is None:
        STATE["stop"] = reason
        # a time-budget stop (also one raised inside the runtime's guards): rerun with RESUME=yes to continue
        STATE["resumable"] = resumable or "time budget" in reason
    print("STOP:", reason)

def minutes_left():
    return MAX_MINUTES - (time.time() - T0) / 60

def capture(stage, e):              # exact memory state at a failure: call inside `except`, before it is released
    try:
        if RT is not None:
            return RT.capture_failure(stage, e)
        cap = V7.failure_capture(stage, e)
        STATE.setdefault("memory_failures_outside_runtime", []).append(cap)
        return cap
    except Exception as ce:
        return {"stage": stage, "capture_error": f"{type(ce).__name__}: {ce}"}

def go(stage, need_minutes=0.0):
    if STATE["stop"]:
        print(f"skip {stage}: stopped ({STATE['stop']})"); return False
    if minutes_left() < need_minutes:
        stop(f"time budget: {minutes_left():.1f} min left < {need_minutes} needed for {stage} (rerun with RESUME=yes)",
             resumable=True)
        return False
    return True

if not RUN:
    stop("RUN is not 'yes' (dry run: nothing executed on the GPU)")
elif CONFIRM_GPU != GPU_CONFIRM_PHRASE:
    stop(f"GPU guard: RUN=yes but CONFIRM_GPU is not the manual confirmation phrase '{GPU_CONFIRM_PHRASE}' "
         "(nothing executed on the GPU)")
elif len(LICENSE_ACK) < 8:
    stop("LICENSE_ACK empty: accept the pinned Qwen3-32B license and enter '<your name> <YYYY-MM-DD>'")
elif STAGES not in ("all", "stress") or PACKING not in ("block", "none") or LOSS_IMPL not in ("chunked", "full"):
    stop("STAGES must be all|stress, PACKING block|none and LOSS_IMPL chunked|full")
elif RESUME_MODE not in ("auto", "yes", "no", "true", "false", "1", "0"):
    stop("RESUME must be auto|yes|no")
elif not LR_GRID or any(not 0 < lr <= 1e-3 for lr in LR_GRID) or len(set(LR_GRID)) != len(LR_GRID):
    stop("LR_GRID must list distinct learning rates in (0, 1e-3]")
elif not (0 < MAX_MINUTES <= 720 and 0 < STEP_TIMEOUT_S <= 900 and 0.5 <= VRAM_STOP_FRACTION <= 0.90
          and MAX_STEPS >= 0 and EVAL_EVERY >= 1 and STRESS_STEPS >= 1 and KEEP_LAST >= 1 and VAL_ROWS >= 0
          and 1 <= GEN_MAX_NEW_TOKENS <= 512):
    stop("invalid budget / step / VRAM parameters")
elif not (0 <= MEMORY_HISTORY <= 1_000_000 and 0 < MAX_OVERLENGTH_FRACTION <= 0.25
          and 0 < MAX_FAMILY_OVERLENGTH_FRACTION <= 0.5):
    stop("MEMORY_HISTORY must be in [0, 1e6], MAX_OVERLENGTH_FRACTION in (0, 0.25], MAX_FAMILY_OVERLENGTH_FRACTION in (0, 0.5]")
elif any(p.split(":")[0].strip() not in ALLOC_KEYS for p in ALLOC_CONF.split(",") if p.strip()) \
        or "expandable_segments:True" not in ALLOC_CONF.replace(" ", ""):
    stop(f"ALLOC_CONF must contain expandable_segments:True and only {ALLOC_KEYS}")
print(json.dumps(STATE["params"], indent=1))
""")
md("""
## 2. Repository import, allocator configuration, locked-spec validation, V5 verbatim check, V6 failure diagnosis
CPU only; also runs in dry run. The allocator setting is applied here, before anything initialises CUDA, and recorded.
The run config is the locked V5 architecture plus the quality knobs above: a deviation is refused, never adjusted.
""")
code("""
SPEC_OK = False
PINNED_SOURCES = @@PINNED_SOURCES@@
try:
    import subprocess
    if not os.path.isdir(REPO_ROOT):
        raise RuntimeError(f"REPO_ROOT {REPO_ROOT} is not a directory: add the repository as a Databricks Git folder "
                           "(or git clone it) and set REPO_ROOT")
    if REPO_COMMIT:
        _head = subprocess.run(["git", "-C", REPO_ROOT, "rev-parse", "HEAD"], capture_output=True, text=True,
                               timeout=60).stdout.strip()
        if not _head or not _head.startswith(REPO_COMMIT.lower()):
            raise RuntimeError(f"REPO_ROOT is at commit {_head or '?'}, not the required REPO_COMMIT {REPO_COMMIT}")
    _drift = {}
    for _rel, _sha in PINNED_SOURCES.items():
        _p = os.path.join(REPO_ROOT, _rel)
        _got = hashlib.sha256(open(_p, "rb").read()).hexdigest() if os.path.isfile(_p) else "missing"
        if _got != _sha:
            _drift[_rel] = _got
    STATE["pinned_sources"] = {"ok": not _drift, "files": len(PINNED_SOURCES), "drift": _drift}
    if _drift:
        raise RuntimeError("code at REPO_ROOT differs from the code this notebook was generated against: "
                           f"{sorted(_drift)}; check out the matching commit or regenerate the notebook")
    if REPO_ROOT not in sys.path:
        sys.path.insert(0, REPO_ROOT)
    from vincent.quant.training import a10g_offload_spec as SPEC, quality as Q, data as D
    from vincent.quant.training import adapter_store as AS, manifest as MF, v5_offload as V5, persistence as P
    from vincent.quant.training import v7_memory as V7, v7_data as VD
    ALLOC_RECORD = V7.configure_allocator(ALLOC_CONF)          # before CUDA initialises (the hardware cell)
    STATE["allocator"] = ALLOC_RECORD
    if ALLOC_RECORD["cuda_initialised_before"]:
        raise RuntimeError("CUDA was initialised before the allocator could be configured: restart Python and Run All")
    if os.path.realpath(str(SPEC.ROOT)) != os.path.realpath(REPO_ROOT):
        raise RuntimeError(f"vincent was imported from {SPEC.ROOT}, not from REPO_ROOT {REPO_ROOT}")
    _root = str(SPEC.ROOT)
    TRAIN_JSONL = TRAIN_JSONL or os.path.join(_root, "data/quant/corpus_v1/train_chat.jsonl.gz")
    VALIDATION_JSONL = VALIDATION_JSONL or os.path.join(_root, "data/quant/corpus_v1/validation_chat.jsonl.gz")
    EVAL_SET_DIR = EVAL_SET_DIR or os.path.join(_root, "data/quant/eval/frozen_test_v1")
    RUN_CFG = SPEC.default_run_config(lr=min(LR_GRID), lr_grid=list(LR_GRID), max_steps=MAX_STEPS,
        warmup_fraction=WARMUP_FRACTION, min_lr_fraction=MIN_LR_FRACTION, eval_every=EVAL_EVERY, patience=PATIENCE,
        min_delta=MIN_DELTA, weight_decay=WEIGHT_DECAY, lora_dropout=LORA_DROPOUT, seq_len=SEQ_LEN,
        keep_last=KEEP_LAST, seed=SEED,
        small_data={"refuse_ratio": 1e-4, "warn_ratio": 1e-3, "allow_feasibility_only": ALLOW_SMALL_DATA_FEASIBILITY})
    STATE["spec_check"] = SPEC.validate_run_config(RUN_CFG)
    CFG_HASH = MF.config_hash({"run": RUN_CFG, "v6": {"train_rows": TRAIN_ROWS, "val_rows": VAL_ROWS,
                               "packing": PACKING, "notebook_build": NOTEBOOK_BUILD, "loss_impl": LOSS_IMPL},
                               "v7_length_repair": {"max_fraction": MAX_OVERLENGTH_FRACTION,
                                                    "max_family_fraction": MAX_FAMILY_OVERLENGTH_FRACTION,
                                                    "policy": "whole rows, full splits, before subsetting"}})
    STATE["config_hash"] = CFG_HASH
    STATE["v5_verbatim"] = V5.verbatim_check()
    if not STATE["v5_verbatim"]["ok"]:
        raise RuntimeError(f"v5_offload no longer matches the pinned V5 notebook: {STATE['v5_verbatim']}")
    STATE["v5_diagnosis"] = Q.diagnose_v5(os.path.join(_root, "runs/gpu_smoke/quant_32b_a10_v5_all_20261209.json"))["findings"]
    STATE["paths"] = {"train": TRAIN_JSONL, "validation": VALIDATION_JSONL, "eval_set_dir": EVAL_SET_DIR,
                      "test_jsonl": TEST_JSONL or None}
    STATE["loss_memory_estimate"] = V5.loss_memory_estimate(SEQ_LEN)    # analytic, Qwen3-32B vocab/hidden
    STATE["activation_memory_estimate"] = V7.activation_memory_estimate(SEQ_LEN, lora_dropout=LORA_DROPOUT,
                                                                        activation_offload=ACT_OFFLOAD)
    STATE["v6_failure_diagnosis"] = V7.diagnose_v6_failure(
        json.loads(open(os.path.join(_root, V7.V6_FAILURE_RECORD)).read())["exit"])
    SPEC_OK = True
    print(json.dumps({"spec_check": STATE["spec_check"], "v5_verbatim_ok": True, "paths": STATE["paths"],
                      "pinned_sources": STATE["pinned_sources"], "allocator": ALLOC_RECORD,
                      "v6_failure_diagnosis": STATE["v6_failure_diagnosis"]}, indent=1))
except Exception as e:
    STATE["spec_check"] = STATE.get("spec_check") or {"ok": False, "error": f"{type(e).__name__}: {str(e)[:600]}"}
    stop(f"repository import / locked-spec / V5 verbatim validation failed: {type(e).__name__}: {str(e)[:300]}")
""")
md("""
## 2b. Resume on restart (CPU only; also runs in dry run)
Reads `CKPT_DEST` and reports what Run All will reuse: the run's config hash, finished LR candidates, and for an
unfinished candidate its newest committed checkpoint (step, kind). `RESUME=auto` continues a matching run;
`RESUME=no` refuses a destination that already holds one; a different config hash is always refused.
""")
code("""
RESUME_PLAN = {"destination": CKPT_DEST, "mode": RESUME_MODE, "existing_run": False}
if SPEC_OK:
    try:
        _ck = AS.resolve_destination(CKPT_DEST)
        if RUN and CONFIRM_GPU == GPU_CONFIRM_PHRASE and not STATE["stop"]:     # never writes in a dry run
            try:
                RESUME_PLAN["write_probe"] = VD.write_probe(_ck)
                RESUME_PLAN["write_probe_passed"] = True
            except OSError as e:
                RESUME_PLAN["write_probe_passed"] = False
                RESUME_PLAN["write_probe"] = {"passed": False, "error": f"{type(e).__name__}: {str(e)[:300]}"}
                stop(f"checkpoint destination is not writable (grant WRITE VOLUME or pick another CKPT_DEST): {str(e)[:200]}")
        _gp = _ck / "grid_state.json"
        if _gp.is_file():
            _g = json.loads(_gp.read_text())
            RESUME_PLAN.update(existing_run=True, config_hash_matches=_g.get("config_hash") == CFG_HASH,
                               completed=sorted(_g.get("completed", {})), init=(_g.get("init") or {}).get("id"),
                               stress=(_g.get("stress") or {}).get("passed"))
            _inprog = {}
            for _d in sorted((_ck / "checkpoints").glob("lr_*")) if (_ck / "checkpoints").is_dir() else []:
                _key = _d.name[3:]
                if _key in _g.get("completed", {}):
                    continue
                _ents = AS.AdapterCheckpointStore(_d).entries()            # committed (manifest + marker) only
                if _ents:
                    _ts = json.loads((Path(_ents[-1]["_path"]) / "trainer_state.json").read_text())
                    _inprog[_key] = {"latest": _ents[-1]["id"], "step": _ents[-1]["step"],
                                     "kind": (_ts.get("candidate") or {}).get("kind"),
                                     "has_optimizer_state": bool(_ents[-1].get("optimizer"))}
            RESUME_PLAN["in_progress"] = _inprog
            if not RESUME:
                stop("CKPT_DEST holds a previous run and RESUME=no: use RESUME=auto to continue it, or a new CKPT_DEST")
            elif not RESUME_PLAN["config_hash_matches"]:
                stop("CKPT_DEST holds a run with a different config_hash: use a fresh CKPT_DEST")
    except Exception as e:
        RESUME_PLAN["error"] = f"{type(e).__name__}: {str(e)[:300]}"
STATE["resume_plan"] = RESUME_PLAN
print(json.dumps(RESUME_PLAN, indent=1, default=str))
""")
md("## 3. Hardware (same checks as V5: one A10, >= 20 GiB free VRAM, >= 85 GiB model-cache disk)")
code("""
# V7-CELL: hardware
if go("hardware"):
    try:
        import platform, subprocess, torch
        hw = {"python": platform.python_version(), "torch": torch.__version__, "torch_cuda": torch.version.cuda,
              "cuda_available": torch.cuda.is_available()}
        try:
            hw["nvidia_smi"] = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,power.limit",
                                               "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout.strip()
        except Exception as e:
            hw["nvidia_smi"] = f"unavailable: {type(e).__name__}"
        if not hw["cuda_available"]:
            stop("no CUDA device visible to torch")
        else:
            p = torch.cuda.get_device_properties(0)
            hw.update(device=p.name, gpu_count=torch.cuda.device_count(), capability=list(torch.cuda.get_device_capability(0)),
                      vram_gib=round(p.total_memory / 2**30, 2))
            hw["is_a10"] = ("A10" in p.name and hw["capability"] == [8, 6])
            if not (hw["is_a10"] and hw["gpu_count"] == 1):
                stop(f"unexpected GPU {p.name} x{hw['gpu_count']}: this notebook is validated on one A10G only")
            else:
                from huggingface_hub.constants import HF_HUB_CACHE
                cache = os.path.abspath(HF_HUB_CACHE)
                while not os.path.exists(cache):
                    cache = os.path.dirname(cache)
                free, total = torch.cuda.mem_get_info(0)
                hw["free_vram_gib"] = round(free / 2**30, 2)
                hw["cache_disk_free_gib"] = round(shutil.disk_usage(cache).free / 2**30, 2)
                if free < 20 * 2**30:
                    stop("insufficient free GPU memory; stop before model download")
                elif hw["cache_disk_free_gib"] < 85:
                    stop("insufficient model-cache disk space; stop before model download")
        STATE["stages"]["hardware"] = hw
        print(json.dumps(hw, indent=1))
    except Exception as e:
        stop(f"hardware detection failed: {type(e).__name__}: {e}")
""")
md("""
## 4. V7 memory runtime (the V5 offload path + V7 memory changes; the `v5_*` interface; no pasting)
`V7MemoryRuntime` subclasses `V5OffloadRuntime` (model, disk-backed FP32 endpoints, CPU FP32 masters, CPU AdamW) and
adds the allocator cap, activation offload, phase probes, the layer profile and failure capture.
""")
code("""
# V7-CELL: runtime
V5_REQUIRED = ("v5_load_tokenizer", "v5_load_model", "v5_make_optimizer", "v5_optimizer_param_keys",
               "v5_train_step", "v5_eval_loss", "v5_generate")
RT = None
if go("runtime"):
    try:
        RT = V7.V7MemoryRuntime(SPEC.LOCKED, vram_stop_fraction=VRAM_STOP_FRACTION, minutes_left=minutes_left,
                                step_timeout_s=STEP_TIMEOUT_S, seed=SEED, record=STATE["stages"], max_seq=SEQ_LEN,
                                max_gen_seq=2 * SEQ_LEN,   # no-grad eval/generation only; training stays <= 1024
                                loss_impl=LOSS_IMPL,       # chunked supervised-token loss (default) | V5 full logits
                                activation_offload=ACT_OFFLOAD, profile_layers=PROFILE_LAYERS,
                                memory_history_entries=MEMORY_HISTORY, allocator=STATE.get("allocator"),
                                dump_dir=str(AS.resolve_destination(CKPT_DEST) / "memory"))
        v5_load_tokenizer = RT.v5_load_tokenizer
        v5_load_model = RT.v5_load_model
        v5_make_optimizer = RT.v5_make_optimizer
        v5_optimizer_param_keys = RT.v5_optimizer_param_keys
        v5_train_step = RT.v5_train_step
        v5_eval_loss = RT.v5_eval_loss
        v5_generate = RT.v5_generate
    except Exception as e:
        capture("runtime", e)
        stop(f"V7 memory runtime failed: {type(e).__name__}: {str(e)[:300]}")
if not STATE["stop"]:
    _missing = [n for n in V5_REQUIRED if not callable(globals().get(n))]
    if _missing:
        stop(f"V5 offload interface missing {_missing}")
""")
md("""
## 5. Data: disjoint splits, length repair, split guard, subsets, curriculum, encoding, block packing, small-data guard
Disjointness is checked on the full, unfiltered splits. Whole over-length rows are then filtered from the full train
and validation splits (never truncated) before the family-balanced subsets are drawn; full training refuses a repair
above the limits. Validation (`VAL_ROWS`) is the only split any selection decision reads; the frozen test set is not
filtered and is loaded here only to prove disjointness (the guard records any read of it before selection).
""")
code("""
if go("data", need_minutes=5):
    try:
        TOK = v5_load_tokenizer(SPEC.LOCKED)
        _train_all = D.load_chat_jsonl(TRAIN_JSONL)
        _val_all = D.load_chat_jsonl(VALIDATION_JSONL)
        _test = D.rows_from_eval_set(EVAL_SET_DIR) + (D.load_chat_jsonl(TEST_JSONL) if TEST_JSONL else [])
        D.assert_disjoint({"train": _train_all, "validation": _val_all, "test": _test})     # full splits, not subsets
        TKW = {"enable_thinking": False}

        def _enc_row(r):                                   # raises D.SequenceTooLong (whole row dropped, never cut)
            return D.encode_chat(TOK, r["messages"], SEQ_LEN, TKW)

        _train_fit, _rep_t = VD.length_repair(_train_all, _enc_row, split="train")
        _val_fit, _rep_v = VD.length_repair(_val_all, _enc_row, split="validation")
        LENGTH_REPAIR = {r["split"]: VD.check_length_repair(r, full_training=STAGES == "all",
                                                            max_fraction=MAX_OVERLENGTH_FRACTION,
                                                            max_family_fraction=MAX_FAMILY_OVERLENGTH_FRACTION)
                         for r in (_rep_t, _rep_v)}
        GUARD = D.SplitGuard(D.stratified_subset(_train_fit, TRAIN_ROWS, SEED, salt="train"),
                             D.stratified_subset(_val_fit, VAL_ROWS, SEED, salt="validation"), _test)
        _full_sizes = {"train": len(_train_all), "validation": len(_val_all), "test": len(_test)}
        del _test, _train_all, _val_all, _train_fit, _val_fit

        def _encode(rows):
            kept, enc, dropped = [], [], 0
            for r in rows:
                try:
                    enc.append(_enc_row(r)); kept.append(r)
                except D.SequenceTooLong:
                    dropped += 1
            return kept, enc, dropped

        ORDER = D.curriculum_order(GUARD.train, n_buckets=3, replay_fraction=0.25, seed=SEED)
        _kept, ENC_TRAIN, _drop_t = _encode(ORDER)
        _vkept, ENC_VAL, _drop_v = _encode(GUARD.validation)
        if _drop_t or _drop_v or not ENC_VAL:             # the repair ran before subsetting: nothing may be left over
            raise RuntimeError(f"rows over {SEQ_LEN} tokens after the length repair (train {_drop_t}, validation {_drop_v})")
        _pack = V5.pack_sequential if PACKING == "block" else (lambda enc, n: V5.unpacked(enc))
        TRAIN_PACKS, VAL_PACKS = _pack(ENC_TRAIN, SEQ_LEN), _pack(ENC_VAL, SEQ_LEN)
        STEPS = MAX_STEPS or len(TRAIN_PACKS)
        _seen, _uniq_enc = set(), []
        for r, e in zip(_kept, ENC_TRAIN):          # replayed rows are repeats: count unique rows once
            if D.row_id(r) not in _seen:
                _seen.add(D.row_id(r)); _uniq_enc.append(e)
        _uniq = D.token_stats(_uniq_enc)
        _pack_tokens = sum(len(p[0]) for p in TRAIN_PACKS)
        _passes = STEPS / len(TRAIN_PACKS) * _pack_tokens / max(1, _uniq["input_tokens"])
        SMALL = Q.small_data_guard(_uniq["assistant_tokens"], SPEC.LOCKED["lora"]["trainable_parameters"],
                                   planned_token_passes=_passes, allow_feasibility_only=ALLOW_SMALL_DATA_FEASIBILITY)
        STRESS_SEQ = V5.stress_sequence(ENC_TRAIN, SEQ_LEN)
        RUN_MANIFEST = MF.run_manifest(RUN_CFG, splits={"train": GUARD.train, "validation": GUARD.validation},
                                       train_order=ORDER)
        RUN_MANIFEST["test_sha256_commitment"] = GUARD.test_sha256
        STATE["stress_only_repair"] = STAGES == "stress" and any(r["dropped"] for r in LENGTH_REPAIR.values())
        STATE["stages"]["data"] = {"full_sizes": _full_sizes, "sizes": GUARD.sizes(), "length_repair": LENGTH_REPAIR,
            "dropped_over_length": {"train": _rep_t["dropped"], "validation": _rep_v["dropped"]},
            "dropped_over_length_after_subset": {"train": _drop_t, "validation": _drop_v},
            "train_tokens": _uniq, "small_data": SMALL,
            "packing": PACKING, "train_packs": len(TRAIN_PACKS), "validation_packs": len(VAL_PACKS),
            "mean_pack_tokens": round(_pack_tokens / len(TRAIN_PACKS), 1), "steps_per_candidate": STEPS,
            "planned_token_passes": round(_passes, 3), "validation_tokens": D.token_stats(ENC_VAL),
            "stress_sequence": {"tokens": len(STRESS_SEQ[0]), "supervised": V5.supervised_tokens(STRESS_SEQ[1]),
                                "documents": len(set(STRESS_SEQ[2]))}, "run_manifest": RUN_MANIFEST}
        print(json.dumps({k: v for k, v in STATE["stages"]["data"].items() if k != "run_manifest"}, indent=1, default=str))
    except Q.SmallDataRefused as e:
        stop(f"small-data guard refused training: {e}")
    except VD.LengthRepairRefused as e:
        stop(f"length repair refused for full training (would change the data distribution): {e}")
    except Exception as e:
        capture("data", e)
        stop(f"data preparation failed: {type(e).__name__}: {str(e)[:300]}")
""")
md("""
## 6. Model load, initial adapter checkpoint, step-0 validation loss
Pinned NF4/BF16 load, FP32 disk endpoints, LoRA r64/a128 all-linear (448 targets checked), CPU routes. The initial adapter
(B = 0, i.e. the base model) is checkpointed once: every LR candidate starts from it, and it is itself a selection
candidate (if no step beats it on validation, training did not help).
""")
code("""
SELECTED = None
if go("load", need_minutes=20):
    try:
        import torch
        MODEL, _tok_model = v5_load_model(SPEC.LOCKED, LORA_DROPOUT)
        STATE["stages"]["lora_targets"] = SPEC.validate_peft_model(MODEL)       # 448 targets, 536,870,912 params
        PEFT_CFG = MODEL.peft_config["default"].to_dict() if hasattr(MODEL, "peft_config") else None
        if PEFT_CFG is not None:
            PEFT_CFG = json.loads(json.dumps(PEFT_CFG, default=lambda o: sorted(o) if isinstance(o, set) else str(o)))
        LINEAGE = {"base_model": SPEC.LOCKED["base_model"], "revision": SPEC.LOCKED["revision"],
                   "git_commit": RUN_MANIFEST["git"]["commit"], "parent_manifest_sha256": ""}
        CK_ROOT = AS.resolve_destination(CKPT_DEST)
        CK_ROOT.mkdir(parents=True, exist_ok=True)
        GRID_PATH = CK_ROOT / "grid_state.json"

        def ckpt_store(name):
            return AS.AdapterCheckpointStore(CK_ROOT / "checkpoints" / name, keep_last=KEEP_LAST)

        def write_json(path, obj):                       # tmp + fsync + rename + directory fsync
            P.atomic_write_json(path, obj)

        def val_loss():                                   # token-weighted over the packed validation sequences
            num = den = 0.0
            for ids, labels, seg in VAL_PACKS:
                n = V5.supervised_tokens(labels)
                num += v5_eval_loss(MODEL, ids, labels, seg) * n
                den += n
            return num / den

        INIT_STORE = ckpt_store("init")
        if GRID_PATH.exists():
            if not RESUME:
                raise RuntimeError("CKPT_DEST holds a previous run: set RESUME=auto to continue it, or use a new CKPT_DEST")
            GRID = json.loads(GRID_PATH.read_text())
            if (GRID.get("config_hash"), GRID.get("train_sha256"), GRID.get("validation_sha256")) != (
                    CFG_HASH, GUARD.train_sha256, GUARD.validation_sha256):
                raise RuntimeError("config_hash or data differ from the run in CKPT_DEST; use a fresh CKPT_DEST")
            INIT = INIT_STORE.get(GRID["init"]["id"])                       # SHA-256 verified
            INIT_STORE.load_adapter(INIT, MODEL, verify=False)
            VL0 = GRID["init"]["validation_loss"]
            STATE["stages"]["resumed"] = {"completed_candidates": sorted(GRID["completed"]), "init": GRID["init"]["id"]}
        else:
            VL0 = val_loss()
            INIT = INIT_STORE.save(MODEL, step=0, metrics={"validation_loss": VL0}, config_hash=CFG_HASH,
                                   dataset_sha256=GUARD.train_sha256, spec_sha256=SPEC.LOCKED_SHA256, lineage=LINEAGE,
                                   adapter_config=PEFT_CFG, tag="init",
                                   trainer_state={"kind": "initial adapter, B = 0 (base model)"})
            INIT = INIT_STORE.get(INIT["id"])
            GRID = {"schema": "vincent.quant.v7.grid/1", "config_hash": CFG_HASH, "train_sha256": GUARD.train_sha256,
                    "validation_sha256": GUARD.validation_sha256, "lr_grid": list(LR_GRID),
                    "init": {"id": INIT["id"], "manifest_sha256": INIT["_manifest_sha256"], "validation_loss": VL0,
                             "first_pack_loss": v5_eval_loss(MODEL, *VAL_PACKS[0])},
                    "stress": None, "completed": {}}
            write_json(GRID_PATH, GRID)
        STATE["stages"]["init"] = {"id": INIT["id"], "validation_loss_step0": VL0, "destination": str(CK_ROOT)}
        print(json.dumps(STATE["stages"]["init"], indent=1))
    except Exception as e:
        capture("load", e)
        stop(f"model load / initial checkpoint failed: {type(e).__name__}: {str(e)[:300]}")
        traceback.print_exc()
""")
md("""
## 6b. Live gradient equivalence of the activation offload (on this GPU, before any training step)
Three forward/backward passes on one short validation conversation with LoRA dropout active and the same seed: no
offload (reference), no offload again (control: the GPU's own run-to-run nondeterminism), offload. The offload must give
bitwise-equal gradients or stay within 4x the control's difference; a lost RNG restore changes dropout masks and is
orders of magnitude larger. No optimizer step: the adapter is not changed. Skipped with `ACT_OFFLOAD=no`.
""")
code("""
if ACT_OFFLOAD and go("offload_equivalence", need_minutes=5) and not all(f"{lr:g}" in GRID["completed"] for lr in LR_GRID):
    try:
        _ids, _labels = ENC_VAL[0]
        EQ = RT.activation_offload_equivalence(MODEL, _ids, _labels, None, seed=SEED)
        print(json.dumps(EQ, indent=1))
        if not EQ["passed"]:
            stop("activation offload is NOT gradient-equivalent on this GPU: rerun with ACT_OFFLOAD=no")
    except Exception as e:
        capture("offload_equivalence", e)
        stop(f"activation offload equivalence check failed: {type(e).__name__}: {str(e)[:300]}")
        traceback.print_exc()
""")
md("""
## 7. 1024-token stress test (memory + timing gate before any training)
`STRESS_STEPS` full optimizer steps on an exactly 1024-token packed training sequence, then one evaluation forward; the
peak reserved VRAM must stay within `VRAM_STOP_FRACTION` (V7: also enforced by the allocator cap). Phase probes, the
per-layer profile and the allocator trace are recorded; any failure is captured with exact numbers before it unwinds.
The adapter is then reloaded from the initial checkpoint and
the reset is verified on a validation sequence. Skipped on a resume (STAGES=all) once it passed in this destination, or when the LR grid is complete.
""")
code("""
GRID_DONE = False
if go("stress_1024", need_minutes=10):
    GRID_DONE = all(f"{lr:g}" in GRID["completed"] for lr in LR_GRID)
    if GRID_DONE:
        STATE["stages"]["stress_1024"] = {"skipped": "LR grid already complete (resume)", "previous": GRID.get("stress")}
    elif STAGES == "all" and (GRID.get("stress") or {}).get("passed") is True:
        STATE["stages"]["stress_1024"] = {"skipped": "passed earlier in this destination (resume)",
                                          "previous": GRID["stress"], "passed": True}
    else:
        try:
            ST = RT.stress(MODEL, STRESS_SEQ, steps=STRESS_STEPS, lr=min(LR_GRID), weight_decay=WEIGHT_DECAY)
            INIT_STORE.load_adapter(INIT, MODEL, verify=False)              # undo the stress updates
            _chk = v5_eval_loss(MODEL, *VAL_PACKS[0])
            _ref = GRID["init"]["first_pack_loss"]
            ST["adapter_reset_verified"] = abs(_chk - _ref) <= 1e-4 * max(1.0, abs(_ref))
            ST["projected_grid_hours"] = round(len(LR_GRID) * STEPS * ST["step_seconds_max"] / 3600, 2)
            STATE["stages"]["stress_1024"] = ST
            GRID["stress"] = {k: ST.get(k) for k in ("passed", "sequence_tokens", "peak_reserved_gib", "limit_gib",
                              "headroom_to_limit_gib", "step_seconds_max", "projected_grid_hours", "peak_reserved_bytes",
                              "peak_allocated_gib", "activation_offload")}
            write_json(GRID_PATH, GRID)
            print(json.dumps(GRID["stress"], indent=1))
            if not ST["adapter_reset_verified"]:
                stop(f"adapter reset after the stress test not verified ({_chk} != {_ref})")
            elif not ST["passed"]:
                stop("1024-token stress test exceeded the VRAM stop fraction")
            elif ST["projected_grid_hours"] * 60 > minutes_left():
                print(f"NOTE: projected grid time {ST['projected_grid_hours']} h exceeds this job's budget; "
                      "finished candidates persist, rerun with RESUME=yes")
        except Exception as e:
            _cap = capture("stress_1024", e)
            STATE["stages"]["stress_1024"] = {**(STATE["stages"].get("stress_1024_partial") or {}), "passed": False,
                                              "failure_file": (_cap or {}).get("file")}
            try:
                GRID["stress"] = {"passed": False, "failure": (_cap or {}).get("error"),
                                  "failure_file": (_cap or {}).get("file")}
                write_json(GRID_PATH, GRID)
            except Exception:
                pass
            stop(f"1024-token stress test failed: {type(e).__name__}: {str(e)[:300]}")
            traceback.print_exc()
if STAGES == "stress" and not STATE["stop"]:
    STATE["stress_only_done"] = True
    stop("STAGES=stress: stress test finished, quality training not requested")
""")
md("""
## 8. Quality training: LR grid, warmup + cosine, validation early stopping, persistent resumable checkpoints
Each LR candidate starts from the initial adapter with a fresh CPU AdamW and its own seed. Every validation step writes a
checkpoint holding the adapter, the CPU AdamW state, RNG, the data cursor and the stopper / selection decisions; a
time-budget stop writes one at the stopping step. An interrupted candidate continues from its newest valid checkpoint
(`vincent.quant.training.persistence.train_candidate`). Finished candidates are recorded in `grid_state.json`.
""")
code("""
if go("lr_grid", need_minutes=15):
    try:
        for lr in LR_GRID:
            key = f"{lr:g}"
            if key in GRID["completed"]:
                print(f"lr {key}: already complete (resume)"); continue
            if not go(f"train lr={key}", need_minutes=10):
                break
            STORE = ckpt_store(f"lr_{key}")
            REC = P.train_candidate(
                RT, MODEL, store=STORE, init_store=INIT_STORE, init_entry=INIT, init_validation_loss=VL0, lr=lr,
                weight_decay=WEIGHT_DECAY, packs=TRAIN_PACKS, steps=STEPS,
                schedule=Q.LRSchedule.from_fraction(lr, STEPS, WARMUP_FRACTION, MIN_LR_FRACTION), val_loss=val_loss,
                eval_every=EVAL_EVERY, patience=PATIENCE, min_delta=MIN_DELTA, tag=f"lr_{key}", seed=SEED,
                save_meta={"config_hash": CFG_HASH, "dataset_sha256": GUARD.train_sha256,
                           "spec_sha256": SPEC.LOCKED_SHA256, "lineage": LINEAGE, "adapter_config": PEFT_CFG},
                resume=RESUME, minutes_left=minutes_left, reserve_minutes=3.0)
            gc.collect()
            STATE["stages"].setdefault("candidates", {})[key] = {f: REC[f] for f in (
                "finished", "reason", "resumed_from", "steps_run", "next_step", "save_seconds", "restore_seconds")}
            if not REC["finished"]:
                stop(f"time budget reached during lr {key} at step {REC['next_step']} (rerun: RESUME=auto continues "
                     "from the saved step)", resumable=True)
                break
            GRID["completed"][key] = {"lr": lr, "best_step": REC["best_step"],
                "best_validation_loss": REC["best_validation_loss"], "best_ref": REC["best_ref"],
                "best_store": "init" if REC["best_step"] == 0 else f"lr_{key}", "stopped_early": REC["stopped_early"],
                "steps_run": REC["steps_run"], "losses": REC["losses"], "lrs": REC["lrs"],
                "considered": REC["considered"], "stopper": REC["stopper"], "last_step": REC["last_step"],
                "resumed_from": REC["resumed_from"]}
            write_json(GRID_PATH, GRID)
        STATE["stages"]["lr_grid"] = {k: {f: v[f] for f in ("best_step", "best_validation_loss", "stopped_early",
                                                             "steps_run")} for k, v in GRID["completed"].items()}
        print(json.dumps(STATE["stages"]["lr_grid"], indent=1))
    except Exception as e:
        capture("lr_grid", e)
        stop(f"training failed: {type(e).__name__}: {str(e)[:300]} (checkpoints persist: rerun to resume)")
        traceback.print_exc()
""")
md("""
## 9. Selection on validation only: LR and checkpoint, restore, `selection_log.json`
The candidate with the lowest best validation loss wins (ties: the smaller LR). Writing the selection log finalizes the
split guard; only then may the test split be read.
""")
code("""
if go("selection"):
    try:
        _missing = [f"{lr:g}" for lr in LR_GRID if f"{lr:g}" not in GRID["completed"]]
        if _missing:
            raise RuntimeError(f"LR grid incomplete {_missing}: rerun with RESUME=yes")
        CANDS = [GRID["completed"][f"{lr:g}"] for lr in LR_GRID]
        WIN = min(CANDS, key=lambda c: (c["best_validation_loss"], c["lr"]))
        WIN_STOPPER = Q.EarlyStopper.from_state(WIN["stopper"])
        SEL = Q.SelectionLog(GUARD, run={"config_hash": CFG_HASH, "spec_sha256": SPEC.LOCKED_SHA256,
            "lr_grid": list(LR_GRID), "chosen_lr": WIN["lr"], "packing": PACKING, "notebook_build": NOTEBOOK_BUILD,
            "selection_decisions": [{"kind": "lr_selection", "metric": "best_validation_loss",
                "value": WIN["best_validation_loss"], "chosen_lr": WIN["lr"],
                "candidates": [{"lr": c["lr"], "best_validation_loss": c["best_validation_loss"],
                                "best_step": c["best_step"], "stopped_early": c["stopped_early"]} for c in CANDS]}]})
        SEL.considered = ([{"step": 0, "validation_loss": VL0, "lr": None,
                            "checkpoint": {"id": INIT["id"], "manifest_sha256": INIT["_manifest_sha256"]}}]
                          + [c for cand in CANDS for c in cand["considered"]])
        _sel_store = INIT_STORE if WIN["best_store"] == "init" else ckpt_store(WIN["best_store"])
        RESTORED = _sel_store.restore_selected(WIN["best_ref"], MODEL)
        if RESTORED["fallback"]:
            raise RuntimeError("the selected checkpoint is corrupt; refusing to substitute a different one")
        SEL_PATH = str(CK_ROOT / "selection_log.json")
        STATE["selection"] = SEL.write(SEL_PATH, WIN_STOPPER)            # finalizes the split guard
        SELECTED = {"lr": WIN["lr"], "step": WIN["best_step"], "checkpoint": RESTORED["id"],
                    "manifest_sha256": RESTORED["_manifest_sha256"], "validation_loss": WIN["best_validation_loss"],
                    "validation_loss_step0": VL0, "training_helped_on_validation": WIN["best_step"] != 0,
                    "selection_log_sha256": STATE["selection"]["log_sha256"]}
        STATE["stages"]["selection"] = SELECTED
        print(json.dumps(SELECTED, indent=1))
    except Exception as e:
        capture("selection", e)
        stop(f"selection failed: {type(e).__name__}: {str(e)[:300]}")
""")
md("""
## 10. Frozen-test quality gate — evaluated ONCE, after selection
Replies of the selected adapter and of the base model (adapter disabled, or a `BASE_REPLIES` recording) on
`EVAL_SET_DIR` are recorded (resumable), replay-scored by executed checkers and gated; the assistant-only loss of each
item's reference solution is recorded for both arms (the gate's eval-loss check). `test_evaluation_lock.json`
binds this destination's test evaluation to the selected checkpoint.
""")
code("""
if SELECTED and go("quality_gate", need_minutes=5):
    try:
        from vincent.quant.evaluation import notebook_api as NBA
        from vincent.quant.evaluation import datasets as QD
        _out = CK_ROOT / "quality_gate"
        _out.mkdir(parents=True, exist_ok=True)
        _lock_path = _out / "test_evaluation_lock.json"
        _bind = {"checkpoint": SELECTED["checkpoint"], "manifest_sha256": SELECTED["manifest_sha256"],
                 "lr": SELECTED["lr"], "eval_set_dir": os.path.abspath(EVAL_SET_DIR), "config_hash": CFG_HASH}
        if _lock_path.exists():
            _prev = json.loads(_lock_path.read_text())
            if {k: _prev.get(k) for k in _bind} != _bind:
                raise RuntimeError("the frozen test set was already evaluated in this destination for a different "
                                   "selection; refusing a second test evaluation")
        else:
            write_json(_lock_path, {**_bind, "selection_log_sha256": SELECTED["selection_log_sha256"],
                                    "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        _ = GUARD.test                                                       # logged as a post-selection read
        _es = QD.load_eval_set(EVAL_SET_DIR)                                 # integrity-checked
        _gen = lambda messages: v5_generate(MODEL, TOK, messages, GEN_MAX_NEW_TOKENS)
        _cand = _out / "candidate_replies.jsonl"
        STATE["quality_gate"] = {"status": "recording", "candidate": NBA.record_replies(_gen, _es, _cand)}
        _base = Path(BASE_REPLIES) if BASE_REPLIES else _out / "base_replies.jsonl"
        if not BASE_REPLIES:
            with MODEL.disable_adapter():
                STATE["quality_gate"]["base"] = NBA.record_replies(_gen, _es, _base)
        def _ref_loss(messages):                 # assistant-only loss of the item's reference solution
            ids, labels = D.encode_chat(TOK, messages, None, TKW)
            return v5_eval_loss(MODEL, ids, labels)
        _lc = NBA.record_losses(_ref_loss, _es, _out / "candidate_losses.jsonl")
        with MODEL.disable_adapter():
            _lb = NBA.record_losses(_ref_loss, _es, _out / "base_losses.jsonl")
        _rep = NBA.evaluate_candidate(eval_set_dir=EVAL_SET_DIR, train_paths=[TRAIN_JSONL],
                                      selection_log_path=SEL_PATH, base_replies=_base, candidate_replies=_cand,
                                      out_dir=_out, model=SPEC.LOCKED["base_model"], revision=CFG_HASH,
                                      losses_base=_lb, losses_candidate=_lc)
        STATE["quality_gate"] = {"status": "ran", "entry_point": "notebook_api.evaluate_candidate", "result": _rep,
                                 "generation_truncated": RT.generation_truncated, "lock": str(_lock_path)}
    except Exception as e:
        _incomplete = "time budget" in str(e)
        capture("quality_gate", e)
        STATE["quality_gate"] = {**(STATE.get("quality_gate") or {}),
                                 "status": "incomplete_resumable" if _incomplete else "error",
                                 "reason": f"{type(e).__name__}: {str(e)[:300]}"}
        if _incomplete:
            stop("time budget reached during the frozen-test evaluation (rerun with RESUME=yes)", resumable=True)
    _r = (STATE.get("quality_gate") or {}).get("result") or {}
    print(json.dumps({k: v for k, v in (STATE.get("quality_gate") or {}).items() if k != "result"}, indent=1, default=str))
    print("promotable:", _r.get("promotable"), "failed checks:", _r.get("failed"))
""")
md("## 11. Consolidated report (always runs)")
code("""
_sel = STATE.get("selection") or {}
_qg = STATE.get("quality_gate") or {"status": "not_run"}
_st = STATE["stages"].get("stress_1024") or {}
if not RUN:
    _verdict = "DRY_RUN"
elif STATE.get("stress_only_done"):
    _verdict = "STRESS_PASSED"
elif _qg.get("status") == "ran":
    _verdict = "GATE_EVALUATED"
elif STATE.get("resumable"):
    _verdict = "INCOMPLETE_RESUMABLE"
else:
    _verdict = "FAIL"
REPORT = {"verdict": _verdict, "notebook_build": NOTEBOOK_BUILD, "stopped_reason": STATE["stop"],
          "spec_check": STATE.get("spec_check"), "v5_verbatim": STATE.get("v5_verbatim"),
          "config_hash": STATE.get("config_hash"), "params": STATE["params"], "stages": STATE["stages"],
          "pinned_sources": STATE.get("pinned_sources"), "resume_plan": STATE.get("resume_plan"),
          "loss_memory_estimate": STATE.get("loss_memory_estimate"),
          "allocator": STATE.get("allocator"), "v6_failure_diagnosis": STATE.get("v6_failure_diagnosis"),
          "activation_memory_estimate": STATE.get("activation_memory_estimate"),
          "memory_failures": [{k: f.get(k) for k in ("stage", "error", "is_out_of_memory", "oom", "file",
                                                     "true_peak_reserved_bytes", "limit_bytes", "last_phase")}
                              | {"memory": {k: (f.get("memory") or {}).get(k) for k in (
                                  "allocated_bytes", "reserved_bytes", "max_reserved_bytes", "device_free_bytes",
                                  "cached_unused_bytes", "fragmentation", "segments")}}
                              for f in (STATE["stages"].get("memory_v7") or {}).get("failures", [])
                              + STATE.get("memory_failures_outside_runtime", [])],
          "stress_only_repair": STATE.get("stress_only_repair"),
          "stress_1024_passed": _st.get("passed"),
          "selection": {k: _sel.get(k) for k in ("split_used_for_selection", "test_accessed", "chosen", "stopped_early",
                                                 "log_sha256")},
          "quality_gate": _qg,
          "quality_claim_allowed": bool(_qg.get("status") == "ran" and isinstance(_qg.get("result"), dict)
                                        and _qg["result"].get("promotable") is True and _sel.get("test_accessed") is False
                                        and (STATE["stages"].get("data", {}).get("small_data", {}).get("quality_claim_allowed"))),
          "v5_offload_source": "vincent.quant.training.v5_offload (V5 functions verbatim)",
          "rtx_equivalence_verified": False, "promotion_allowed": False,
          "elapsed_minutes": round((time.time() - T0) / 60, 2)}
print(json.dumps(REPORT, indent=1, default=str))
if RT is not None:
    RT.close()                       # releases the model, the CPU masters, the FP32 endpoint files and the VRAM cap
_REPORT_TEXT = json.dumps(REPORT, default=str)
if RUN and CONFIRM_GPU == GPU_CONFIRM_PHRASE:
    try:                             # full report next to the checkpoints (the exit value may be truncated)
        _rp = AS.resolve_destination(CKPT_DEST) / "reports" / f"report_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.json"
        _rp.parent.mkdir(parents=True, exist_ok=True)
        _rp.write_text(_REPORT_TEXT)
        REPORT["report_file"] = str(_rp)
    except Exception as e:
        REPORT["report_file"] = f"not written: {type(e).__name__}: {e}"
if len(_REPORT_TEXT) > 900_000:     # keep the exit value small enough for the Jobs API: drop the bulky details
    _compact = {k: v for k, v in REPORT.items() if k not in ("stages",)}
    _compact["stages_keys"] = sorted(STATE["stages"])
    _compact["stress_1024"] = {k: v for k, v in (STATE["stages"].get("stress_1024") or {}).items()
                               if k not in ("steps", "layer_profile")}
    _REPORT_TEXT = json.dumps(_compact, default=str)
else:
    _REPORT_TEXT = json.dumps(REPORT, default=str)
try:
    dbutils.notebook.exit(_REPORT_TEXT)   # noqa: F821 - the Termux controller reads this through the Jobs API
except NameError:
    pass
""")

NOTEBOOK = {
    "cells": CELLS,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "application/vnd.databricks.v1+notebook": {"notebookName": "vincent_quant_32b_a10_v7_memory", "language": "python",
                                                    "widgets": {}, "dashboards": [], "notebookMetadata": {}},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}


def render() -> str:
    for i, c in enumerate(NOTEBOOK["cells"]):
        c["id"] = f"cell-{i:02d}"
    text = json.dumps(NOTEBOOK, indent=1, ensure_ascii=False) + "\n"
    pins = "{" + ", ".join(f'"{k}": "{v}"' for k, v in pinned_hashes().items()) + "}"
    return (text.replace("@@PINNED_SOURCES@@", json.dumps(pins)[1:-1])
            .replace("@@GPU_CONFIRM_PHRASE@@", GPU_CONFIRM_PHRASE))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    text = render()
    if a.check:
        if OUT.exists() and OUT.read_text(encoding="utf-8") == text:
            sys.exit(0)
        print("PINNED_HASHES=" + json.dumps(pinned_hashes(), sort_keys=True), file=sys.stderr)
        sys.exit(1)
    OUT.write_text(text, encoding="utf-8")
    print(OUT)
