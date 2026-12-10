# Databricks notebook source
# MAGIC %md
# MAGIC # Vincent 12 - Staged GPU readiness (A10G or RTX PRO 6000 Blackwell), Qwen3-32B rank-64 QLoRA
# MAGIC Runs `vincent.gpu_readiness.gates`: 15 gates, stop at the first failure (see the module docstring for each gate).
# MAGIC The card is DETECTED, never assumed; the profile follows from it (`configs/rtx6000/`). The model, NF4/BF16 base,
# MAGIC rank 64 / 448 targets / 536,870,912 trainable parameters and 1024-token training length are never changed.
# MAGIC
# MAGIC **Safety.** `RUN=no` (default): only the driver queries of gates 1-2 run, then the workflow stops at gate 3 as
# MAGIC BLOCKED_NOT_AUTHORIZED. GPU gates need `RUN=yes` AND `CONFIRM_GPU` typed by the owner (the Termux controller's
# MAGIC `launch`), AND `REPO_COMMIT` equal to this checkout's HEAD. Gate 9 downloads the pinned Qwen3-32B (~65 GB) if not
# MAGIC cached. Receipts and state go to `CKPT_DEST`; nothing is promoted, nothing trains beyond the stress steps.

# COMMAND ----------

# Same validated stack as the A10G V7 notebook (skip if already installed on this cluster).
# MAGIC %pip install -q "bitsandbytes==0.50.2" "transformers==5.8.1" "peft==0.22.0" "accelerate==1.13.0" "safetensors==0.8.0"

# COMMAND ----------

dbutils.library.restartPython()  # noqa: F821

# COMMAND ----------

import json, os, subprocess, sys, time
from pathlib import Path


def widget(name, default):
    try:
        dbutils.widgets.text(name, default)          # noqa: F821
        return dbutils.widgets.get(name).strip()     # noqa: F821
    except NameError:
        return os.environ.get(name, default).strip()


RUN = widget("RUN", "no").lower() in ("yes", "true", "1")
CONFIRM_GPU = widget("CONFIRM_GPU", "")
REPO_ROOT = Path(widget("REPO_ROOT", str(Path.cwd().parent)))
REPO_COMMIT = widget("REPO_COMMIT", "")
CKPT_DEST = widget("CKPT_DEST", "")
REQUEST = widget("REQUEST", "auto")                 # auto | a10g | rtx6000
MODE = widget("MODE", "conservative")               # conservative | optimized
ALLOW_A10G_FALLBACK = widget("ALLOW_A10G_FALLBACK", "no").lower() in ("yes", "true", "1")
STOP_AFTER = int(widget("STOP_AFTER", "15"))
STRESS_STEPS = int(widget("STRESS_STEPS", "2"))
AUTH_EXPIRES_UNIX = widget("AUTH_EXPIRES_UNIX", "")        # set by the controller: scheduled time + window
EXPECT_NOTEBOOK_SHA256 = widget("EXPECT_NOTEBOOK_SHA256", "")
FAIL_ON_NOT_READY = widget("FAIL_ON_NOT_READY", "no").lower() in ("yes", "true", "1")   # gates a dependent task
DRY_RUN = widget("DRY_RUN", "false").lower() in ("yes", "true", "1")   # print the plan only (repo notebook harness)
sys.path.insert(0, str(REPO_ROOT))
if DRY_RUN:
    from vincent.gpu_readiness import gates as _G
    print(json.dumps({"DRY_RUN": True, "REQUEST": REQUEST, "MODE": MODE, "RUN": RUN,
                      "gates": [{"n": g.n, "name": g.name, "gpu": g.gpu} for g in _G.GATES],
                      "note": "nothing executed: no CUDA, no checkpoint destination, no authorization"}, indent=1))
    try:
        dbutils.notebook.exit(json.dumps({"verdict": "DRY_RUN"}))      # noqa: F821
    except NameError:
        raise SystemExit(0)
assert CKPT_DEST, "CKPT_DEST is required (a Unity Catalog volume path owned by you)"

# allocator before anything initialises CUDA (as V7)
from vincent.quant.training import v7_memory as V7
ALLOC = V7.configure_allocator()

head = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
if REPO_COMMIT and head != REPO_COMMIT:
    raise SystemExit(f"checkout is at {head}, REPO_COMMIT is {REPO_COMMIT}: refusing (sync the Git folder first)")
REPO_COMMIT = REPO_COMMIT or head
if EXPECT_NOTEBOOK_SHA256:
    import hashlib
    _nb = REPO_ROOT / "notebooks" / "12_gpu_readiness.py"
    _sha = hashlib.sha256(_nb.read_bytes()).hexdigest()
    if _sha != EXPECT_NOTEBOOK_SHA256:
        raise SystemExit(f"notebook sha256 {_sha} != pinned {EXPECT_NOTEBOOK_SHA256}: refusing")
print(json.dumps({"RUN": RUN, "REQUEST": REQUEST, "MODE": MODE, "ALLOW_A10G_FALLBACK": ALLOW_A10G_FALLBACK,
                  "CKPT_DEST": CKPT_DEST, "REPO_COMMIT": REPO_COMMIT, "allocator": ALLOC}, indent=1))

# COMMAND ----------

from vincent.gpu_readiness import gates as G
from vincent.quant.training.adapter_store import resolve_destination

dest = str(resolve_destination(CKPT_DEST))
auth = G.make_authorization("any", REPO_COMMIT, phrase=CONFIRM_GPU) if (RUN and CONFIRM_GPU) else None
if auth and AUTH_EXPIRES_UNIX:
    auth["expires_unix"] = float(AUTH_EXPIRES_UNIX)     # a scheduled authorization lapses after its window
ctx = G.Context(ckpt_dest=dest, repo_commit=REPO_COMMIT, request=REQUEST, mode=MODE,
                allow_a10g_fallback=ALLOW_A10G_FALLBACK, authorization=auth, stress_steps=STRESS_STEPS)
t0 = time.time()
state = G.run(ctx, stop_after=STOP_AFTER)
state["wall_seconds"] = time.time() - t0
report_path = Path(dest) / "reports" / f"gpu_readiness_{int(t0)}.json"
report_path.parent.mkdir(parents=True, exist_ok=True)
report_path.write_text(json.dumps(state, indent=1, default=str))

# COMMAND ----------

compact = {"verdict": state["verdict"], "first_unpassed_gate": state.get("first_unpassed_gate"),
           "ready_profiles": state.get("ready_profiles"), "report_file": str(report_path),
           "repo_commit": REPO_COMMIT, "fingerprint": state.get("fingerprint"),
           "gates": {k: {"name": v["name"], "status": v["status"], "error": v.get("error", "")[:300]}
                     for k, v in sorted(state["gates"].items(), key=lambda kv: int(kv[0]))},
           "measured": state.get("measured")}
text = json.dumps(compact, default=str)
if len(text) > 900_000:
    compact.pop("measured")
    text = json.dumps(compact, default=str)
print(json.dumps(compact, indent=1, default=str))
if FAIL_ON_NOT_READY and state["verdict"] != "READY":
    # a failed task stops dependent tasks (run_if ALL_SUCCESS): training never starts after a non-READY verdict
    raise RuntimeError(f"GPU readiness verdict {state['verdict']} (first unpassed gate "
                       f"{state.get('first_unpassed_gate')}); report: {report_path}")
try:
    dbutils.notebook.exit(text)  # noqa: F821
except NameError:
    pass
