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
    from experiments.v9b_round7_pilot.source_stage import bound_source
    metrics["source_custody"]=bound_source(g,lease)
    from bridge.private_v9b_bundle import PARENT,inventory
    from vincent.neural_fusion.vincent_native.tokenizer import VincentNeutralTokenizer
    from experiments.v9b_round7_complete.audit import audit
    from vincent.neural_fusion.vincent_native.training_and_datasets import load_verified_trading_corpus,load_pinned_validation
    from vincent.neural_fusion.paired_checkpoint_eval import build_panels,fresh_tasks
    before=inventory(VOLUME)
    tok=VincentNeutralTokenizer.load(VOLUME/PARENT/"tokenizer.json")
    train,_=load_verified_trading_corpus(VOLUME/"native_unification_inputs_v2/corpus")
    val,_=load_pinned_validation(VOLUME/"native_unification_inputs_v2/validation")
    hist,identity=build_panels(train,val)
    if identity["task_sha256"]!="99a721b9441baa50dd880fc54cacaaeb18b968a3fa87053931467e31e60b91ec":raise ValueError("historical identity")
    # Optional separately authenticated development and deny-only panel permits
    # a single audit to derive private cohort commitments, not train.
    if g.get("cohort_review_requested") is True:
        if "plan" in g:raise ValueError("audit must not carry pilot plan")
        from experiments.v9b_round7_pilot.data import load
        report,_,_=load(tok,g,lease)
    else:
        report,_=audit(tok,train,val,hist+fresh_tasks(seed=261219,per_family=4),VOLUME/"native_unification_inputs_v2/original_source",lease)
    if report["scanned"]!=30509 or sum(report["statuses"].values())!=30509:raise ValueError("audit accounting")
    report["sealed_clearance"]=False
    report["scientific_admission"]=False
    if inventory(VOLUME)!=before:raise ValueError("parent changed")
    metrics.update(report)
    status="R7_FULL_SEMANTIC_AUDIT_COMPLETE"
except Exception as exc:
    status="HOLD_"+type(exc).__name__
metrics.update(elapsed_s=time.monotonic()-started)
dbutils.notebook.exit(json.dumps(dict(status=status,execution_device="cpu",quality_claim_allowed=False,promotion_allowed=False,quality_gate=dict(status=status,metrics=metrics)),sort_keys=True,allow_nan=False))
