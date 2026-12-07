# Databricks notebook source
# MAGIC %md
# MAGIC # Vincent 02 - SFT with QLoRA (Qwen3-32B)
# MAGIC Preflight memory check, license gate, then resumable QLoRA SFT. Use `configs/smoke_qwen3_0p6b.yaml` first to validate the path cheaply.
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

import yaml
from vincent.training import jobs
CFG = nb.widget("CONFIG", "configs/sft_qwen3_32b_qlora.yaml")
cfg = yaml.safe_load((ROOT / CFG).read_text()); print(json.dumps(cfg, indent=1)[:1200])

# COMMAND ----------

res = jobs.run_sft(cfg, dry_run=DRY_RUN)       # DRY_RUN: license + memory/time plan only
print(json.dumps(res, indent=1, default=str))
