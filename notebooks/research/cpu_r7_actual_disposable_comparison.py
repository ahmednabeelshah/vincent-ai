# Databricks notebook source
# MAGIC %uv pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0+cpu

# COMMAND ----------

# MAGIC %uv pip install numpy==2.2.6 numba==0.61.2 llvmlite==0.44.0 safetensors==0.7.0 packaging==25.0

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

"""Actual V9B original-parent disposable, matched curriculum exploration.
No new external data, sealed panel access, persistent candidate, or publication."""
import json,os,sys,time,resource
from pathlib import Path
start=time.monotonic()
metrics=dict(optimizer_steps=0,promotion_allowed=False,scientific_admission=False)
def guard():
    if time.monotonic()-start>2300:raise TimeoutError("application bound")
try:
    if os.getenv("GITHUB_ACTIONS")=="true" or os.getenv("VINCENT_CPU_PROFILE")=="github-public":raise PermissionError("private")
    root=next(p for p in (Path.cwd(),*Path.cwd().parents) if (p/"experiments/v9b_round7_disposable/runtime.py").is_file())
    sys.path.insert(0,str(root))
    from experiments.v9b_round7_pilot.admit import private
    private()
    from experiments.v9b_round7_pilot.runtime import preflight
    metrics["cpu_threads"]=preflight()
    from experiments.v9b_round7_disposable.runtime import run
    status=run(root,guard,metrics)
except Exception as exc:
    status="R7_DISPOSABLE_HOLD_"+str(metrics.get("stage","ADMISSION"))+"_"+type(exc).__name__
metrics.update(elapsed_s=time.monotonic()-start,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
dbutils.notebook.exit(json.dumps(dict(status=status,execution_device="cpu",quality_claim_allowed=False,promotion_allowed=False,quality_gate=dict(status=status,result=metrics)),sort_keys=True,allow_nan=False))
