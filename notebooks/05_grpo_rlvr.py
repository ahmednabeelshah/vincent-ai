# Databricks notebook source
# MAGIC %md
# MAGIC # Vincent 05 - GRPO / RLVR
# MAGIC Group-relative policy optimisation with programmatic verifiers (math/code/instruction) as the reward. Rollouts use HF generate; for throughput run vLLM rollouts.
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
cfg = yaml.safe_load((ROOT / nb.widget("CONFIG", "configs/grpo_qwen3_32b_qlora.yaml")).read_text())
print(json.dumps(jobs.run_grpo(cfg, dry_run=DRY_RUN), indent=1, default=str))
