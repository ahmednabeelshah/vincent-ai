# Databricks notebook source
# MAGIC %md
# MAGIC # Vincent 07 - hyper-parameter search (successive halving)
# MAGIC Searches lr / LoRA rank on a small proxy (Qwen3-0.6B/1.7B) with a short budget, then transfers the config to the 32B run. Resumable study log.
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

from vincent.training import hpo
space = {"lr": ("log", 5e-5, 1e-3), "r": ("choice", [16, 32, 64]), "alpha_mult": ("choice", [1, 2])}
def objective(c, budget):
    if DRY_RUN:  # deterministic stand-in so the search logic can be inspected for free
        import math; return -abs(math.log10(c["lr"]) + 3.5) - 0.001 * abs(c["r"] - 32)
    raise NotImplementedError("wire jobs.run_sft on the proxy model with steps=budget and return eval accuracy")
print(hpo.successive_halving(objective, space, n_configs=12, min_budget=50, max_budget=450, log_path=ROOT / "runs/hpo_study.jsonl"))
