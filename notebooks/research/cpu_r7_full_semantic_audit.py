# Databricks notebook source
# MAGIC %uv pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0+cpu

# COMMAND ----------

# MAGIC %uv pip install numpy==2.2.6 numba==0.61.2 llvmlite==0.44.0 safetensors==0.7.0 packaging==25.0

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import json,os,sys,time
from pathlib import Path
started=time.monotonic()
status="HOLD"
metrics=dict(optimizer_steps=0,quality_claim_allowed=False,promotion_allowed=False)
try:
    if os.getenv("GITHUB_ACTIONS")=="true" or os.getenv("VINCENT_CPU_PROFILE")=="github-public":
        raise PermissionError("private notebook")
    root=next(p for p in (Path.cwd(),*Path.cwd().parents) if (p/"experiments/v9b_round7_pilot/admit.py").is_file())
    sys.path.insert(0,str(root))
    from experiments.v9b_round7_pilot.admit import open_grant,VOLUME
    g,lease=open_grant(dbutils,root/"notebooks/research/cpu_r7_full_semantic_audit.py","audit")
    from experiments.v9b_round7_pilot.runtime import preflight
    preflight()
    from bridge.private_v9b_bundle import PARENT,inventory
    from vincent.neural_fusion.vincent_native.tokenizer import VincentNeutralTokenizer
    from experiments.v9b_round7_pilot.data import load
    before=inventory(VOLUME)
    tok=VincentNeutralTokenizer.load(VOLUME/PARENT/"tokenizer.json")
    report,_,_=load(tok,g,lease)
    if inventory(VOLUME)!=before:raise ValueError("parent changed")
    metrics.update(report)
    status="R7_FULL_SEMANTIC_AUDIT_COMPLETE"
except Exception as exc:
    status="HOLD_"+type(exc).__name__
metrics.update(elapsed_s=time.monotonic()-started)
dbutils.notebook.exit(json.dumps(dict(status=status,execution_device="cpu",quality_claim_allowed=False,promotion_allowed=False,quality_gate=dict(status=status,result=metrics)),sort_keys=True,allow_nan=False))
