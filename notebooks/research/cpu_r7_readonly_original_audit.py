# Databricks notebook source
# MAGIC %uv pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0+cpu

# COMMAND ----------

# MAGIC %uv pip install numpy==2.2.6 numba==0.61.2 llvmlite==0.44.0 safetensors==0.7.0 packaging==25.0

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

"""Read-only actual curriculum audit via the existing reviewed CPU route.
No training, checkpoint publication, persistent staging or secret access."""
import json,os,sys,time,resource,tempfile
from pathlib import Path
start=time.monotonic()
stage="ADMISSION"
metrics=dict(optimizer_steps=0,training_performed=False,promotion_allowed=False)
def guard():
    if time.monotonic()-start>2100:raise TimeoutError("audit bound")
try:
    if os.getenv("GITHUB_ACTIONS")=="true" or os.getenv("VINCENT_CPU_PROFILE")=="github-public":
        raise PermissionError("private executor")
    root=next(p for p in (Path.cwd(),*Path.cwd().parents) if (p/"experiments/v9b_round7_readonly/source.py").is_file())
    sys.path.insert(0,str(root))
    from experiments.v9b_round7_pilot.admit import VOLUME,require,private
    private()
    from experiments.v9b_round7_pilot.runtime import preflight
    metrics["cpu_threads"]=preflight()
    from bridge.private_v9b_bundle import inventory,PARENT
    from experiments.v9b_round7_readonly.source import acquire
    from experiments.v9b_round7_complete.audit import audit
    from vincent.neural_fusion.vincent_native.tokenizer import VincentNeutralTokenizer
    from vincent.neural_fusion.vincent_native.training_and_datasets import load_verified_trading_corpus,load_pinned_validation
    from vincent.neural_fusion.paired_checkpoint_eval import build_panels,fresh_tasks
    stage="PINNED_VOLUME"
    before=inventory(VOLUME);require(len(before)==16,"parent inventory")
    tok=VincentNeutralTokenizer.load(VOLUME/PARENT/"tokenizer.json")
    train,_=load_verified_trading_corpus(VOLUME/"native_unification_inputs_v2/corpus")
    val,_=load_pinned_validation(VOLUME/"native_unification_inputs_v2/validation")
    hist,ident=build_panels(train,val)
    require(ident["task_sha256"]=="99a721b9441baa50dd880fc54cacaaeb18b968a3fa87053931467e31e60b91ec","historical identity")
    metrics.update(parent_files_verified=len(before),train_rows_verified=len(train),validation_rows_verified=len(val))
    stage="ORIGINAL_SOURCE"
    with tempfile.TemporaryDirectory(prefix="vincent-r7-readonly-") as tmp:
        raw,source=acquire(Path(tmp),guard)
        metrics["source_custody"]=source
        stage="SEMANTIC_AUDIT"
        report,eligible=audit(tok,train,val,hist+fresh_tasks(seed=261219,per_family=4),raw,guard)
        require(report["scanned"]==30509 and sum(report["statuses"].values())==30509,"audit accounting")
        metrics["audit"]=report
        del eligible,train,val
    stage="IMMUTABILITY"
    require(inventory(VOLUME)==before,"parent mutation")
    metrics.update(parent_unchanged=True,sealed_clearance=False,scientific_admission=False,actual_private_corpus=True)
    status="R7_READONLY_ORIGINAL_AUDIT_COMPLETE"
except Exception as exc:
    status="R7_READONLY_HOLD_"+stage+"_"+type(exc).__name__
metrics.update(elapsed_s=time.monotonic()-start,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
dbutils.notebook.exit(json.dumps(dict(status=status,execution_device="cpu",quality_claim_allowed=False,promotion_allowed=False,quality_gate=dict(status=status,result=metrics)),sort_keys=True,allow_nan=False))
