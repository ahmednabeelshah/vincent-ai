# Databricks notebook source
# MAGIC %md
# MAGIC # Vincent 00 - environment check & calibration
# MAGIC Verifies the GPU, library versions, license gate, runs the unit tests and **measures** matmul TFLOPS to calibrate the estimator's MFU assumption.
# MAGIC
# MAGIC **Safety defaults:** `DRY_RUN=true` (plans + estimates only: no downloads, no GPU training, no paid API calls).
# MAGIC Set `DRY_RUN=false` only after you have authorised the spend.

# COMMAND ----------

# MAGIC %pip install -q -r ../requirements-gpu.txt

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import sys, json
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))          # repo root when the notebook lives in <repo>/notebooks
from vincent import nb
ROOT = nb.setup()
DRY_RUN = nb.flag("DRY_RUN", "true")
print("repo:", ROOT, "| DRY_RUN:", DRY_RUN)

# COMMAND ----------

import torch, subprocess
try: print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)
except FileNotFoundError: print("nvidia-smi not found (CPU-only machine)")
print("torch", torch.__version__, "| cuda", torch.cuda.is_available(), "| bf16", torch.cuda.is_available() and torch.cuda.is_bf16_supported())
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0); print(p.name, round(p.total_memory / 2**30, 1), "GB")

# COMMAND ----------

# measured bf16 matmul throughput (seconds of GPU time; skipped in DRY_RUN)
if torch.cuda.is_available() and not DRY_RUN:
    import time
    a = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16); b = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
    for _ in range(3): a @ b
    torch.cuda.synchronize(); t = time.time(); n = 20
    for _ in range(n): a @ b
    torch.cuda.synchronize(); dt = time.time() - t
    print("measured bf16 TFLOPS:", round(2 * 8192**3 * n / dt / 1e12, 1), "-> set peak_tflops in estimator calls accordingly")

# COMMAND ----------

# unit tests (CPU part) + license gate
import subprocess
if nb.flag("RUN_TESTS", "false"):
    r = subprocess.run(["python", "-m", "pytest", "-q", "-x", str(ROOT / "tests")], capture_output=True, text=True, cwd=ROOT); print(r.stdout[-1500:])
from vincent import licensing
for m in ["Qwen/Qwen3-32B", "Qwen/Qwen3-30B-A3B"]:
    print(m, licensing.check_student(m, strict=True))   # False until a human sets verified_on in licenses.yaml

# COMMAND ----------

from vincent.training.estimator import SPECS, TrainPlan, estimate_memory, estimate_time, max_micro_batch
for name in ["Qwen3-8B", "Qwen3-14B", "Qwen3-32B", "Qwen3-30B-A3B"]:
    for method in ["lora", "qlora"]:
        plan = TrainPlan(method=method, seq_len=4096)
        m = estimate_memory(SPECS[name], plan); print(name, method, m["gb"]["total"], "GB fits" if m["fits"] else "GB NO FIT", "| max micro-batch", max_micro_batch(SPECS[name], plan))
