# Databricks notebook source
# MAGIC %uv pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0+cpu

# COMMAND ----------

# MAGIC %uv pip install numpy==2.2.6 numba==0.61.2 llvmlite==0.44.0 safetensors==0.7.0 packaging==25.0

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

def diagnostic(volume, root, model, tok, guard):
    from experiments.v9b_round6.coordinator import diagnostic as execute
    return execute(volume, root, model, tok, guard)

dbutils.notebook.exit(run(root, diagnostic))
