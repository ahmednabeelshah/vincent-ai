# Databricks notebook source
# MAGIC %md
# MAGIC # Vincent 07 - hyper-parameter search (successive halving)
# MAGIC Searches lr (and LoRA rank/alpha for a GPU proxy) with a short budget. The default PROXY=tinylm objective is CPU-only and trains the repo TinyLM on a verifiable task; only lr transfers from it. Resumable study log.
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
PROXY = nb.widget("PROXY", "tinylm")
def objective(c, budget):
    if DRY_RUN:  # deterministic stand-in so the search logic can be inspected for free
        import math; return -abs(math.log10(c["lr"]) + 3.5) - 0.001 * abs(c["r"] - 32)
    if PROXY != "tinylm":
        raise ValueError("only PROXY=tinylm (CPU) is wired; run notebook 02 for a GPU proxy and pass its eval accuracy")
    from vincent.training import recipes as R, tasks   # CPU proxy: train TinyLM for `budget` steps, return held-out accuracy
    model = R.fresh(seed=0)
    R.sft(model, tasks.make("+", 256, 0, hi=9), steps=int(budget), lr=float(c["lr"]), bs=32)
    return R.acc(model, "+", n=100)   # note: r and alpha_mult are LoRA-only and do not apply to this proxy
print(hpo.successive_halving(objective, space, n_configs=12, min_budget=50, max_budget=450, log_path=ROOT / "runs/hpo_study.jsonl"))
