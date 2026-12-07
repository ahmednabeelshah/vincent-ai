# Databricks notebook source
# MAGIC %md
# MAGIC # Vincent 06 - model merging (SLERP / TIES / DARE)
# MAGIC Merges only compatible checkpoints (same keys + shapes). Evaluate every merge with notebook 08 before adopting it - cross-task merges can fail (see docs/results).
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

from vincent.training import jobs
cfg = {"method": nb.widget("METHOD", "ties"), "base": nb.widget("BASE", "Qwen/Qwen3-32B"),
       "models": nb.widget("MODELS", "/Volumes/main/vincent/models/a,/Volumes/main/vincent/models/b").split(","),
       "out": nb.widget("OUT", "/Volumes/main/vincent/models/merged"), "density": 0.5, "lam": 1.0}
print(jobs.run_merge(cfg, dry_run=DRY_RUN))
