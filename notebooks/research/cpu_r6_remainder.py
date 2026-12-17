# Databricks notebook source
# MAGIC %uv pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0+cpu

# COMMAND ----------

# MAGIC %uv pip install numpy==2.2.6 numba==0.61.2 llvmlite==0.44.0 safetensors==0.7.0

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import os
import sys
from pathlib import Path
if "GITHUB_ACTIONS" in os.environ or os.getenv("VINCENT_CPU_PROFILE") == "github-public":
    raise PermissionError("private reviewed CPU job required")
root = next(p for p in (Path.cwd(), *Path.cwd().parents)
            if (p / "experiments/v9b_round6/private.py").is_file())
sys.path.insert(0, str(root))
from experiments.v9b_round6.private import run

def remainder(volume, root, model, tok, guard):
    from experiments.v9b_round6.interference import inspect_pair
    from experiments.v9b_round6.parity import remaining
    from experiments.v9b_round6.data import prepare_private
    from experiments.v9b_engine.resources import require, available_memory, MIB
    # Only after reconciliation confirms that the remaining prompts are untested.
    report = remaining(model, tok, guard)
    cur,_ = prepare_private(volume,tok,guard)
    require(available_memory() >= 3200*MIB,"gradient headroom")
    report["gradients"] = [inspect_pair(model,*cur.sample(13,i,adaptive=False),guard)
                           for i in (0,5)]
    report["optimizer_steps"] = 0
    return report

dbutils.notebook.exit(run(root, remainder))
