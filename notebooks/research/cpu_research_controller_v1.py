# Databricks notebook source
# Research controller, one batch (free CPU): registered units in order, ledger in the candidate volume. Parent read only; nothing promoted.
# MAGIC %uv pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0+cpu

# COMMAND ----------

# MAGIC %uv pip install numpy==2.2.6 numba==0.61.2 llvmlite==0.44.0 safetensors==0.7.0 packaging==25.0

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import hashlib,json,os,resource,subprocess,sys,tempfile,time
from pathlib import Path
BATCH=2
BUDGET_SECONDS=36000
MAX_UNITS=5
ADOPT=[{"kind":"chain","arm":"control","seed":1,"expect":0,"milestone":250}]
SOURCE_FILES=317
SOURCE_DIGEST="e331485ad7181e9572cf0de350fb762cf4063c32f1db64eaa9b91a80505c1a50"
LEDGER_SHA256="b24cd27fc80b6ce4347053959b0c2757834360a7d86d42e2c3e2fb58d456c48e"
DIRS=["bridge","experiments/native_diagnostic_v2","experiments/v9b_engine","experiments/v9b_r3","experiments/v9b_round7_complete","experiments/v9b_round7_learning","experiments/v9b_round7_origin","experiments/v9b_round7_origin/legacy","experiments/v9b_round7_pilot","experiments/v9b_round7_revision","experiments/vincent_unified","vincent","vincent/learning_control","vincent/learning_core","vincent/neural_fusion","vincent/neural_fusion/vincent_native"]
start=time.monotonic()
name="RESEARCH_CONTROLLER_CPU_V1"
status=name+"_HOLD"
metrics={"batch":BATCH}
try:
    if os.getenv("GITHUB_ACTIONS")=="true" or os.getenv("VINCENT_CPU_PROFILE")=="github-public":
        raise ValueError("private job")
    root=next(p.resolve() for p in (Path.cwd(),*Path.cwd().parents)
              if (p/"experiments/vincent_unified/unified_native_child.py").is_file())
    rows=[]
    for d in DIRS:
        for f in (root/d).glob("*.py"):
            if f.is_symlink() or not f.resolve().is_relative_to(root):
                raise ValueError("source path")
            b=f.read_bytes()
            h=hashlib.sha1(b"blob "+str(len(b)).encode()+bytes((0,))+b,usedforsecurity=False).hexdigest()
            rows.append((f.relative_to(root).as_posix(),h))
    rows.sort()
    digest=hashlib.sha256("\n".join(p+" "+h for p,h in rows).encode()).hexdigest()
    ledger=root/"research/cumulative/segments.jsonl"
    if len(rows)!=SOURCE_FILES or digest!=SOURCE_DIGEST or hashlib.sha256(ledger.read_bytes()).hexdigest()!=LEDGER_SHA256:
        raise ValueError("source binding")
    sys.path.insert(0,str(root))
    from vincent.learning_control import chain_plan, controller, cumulative
    env=dict(os.environ,OMP_NUM_THREADS="4",MKL_NUM_THREADS="4",NUMBA_NUM_THREADS="4",NUMBA_THREADING_LAYER="workqueue",
             OPENBLAS_NUM_THREADS="1",CUDA_VISIBLE_DEVICES="")
    metrics.update(controller.run_batch(cumulative.DEDICATED_VOLUME/cumulative.CAMPAIGN_ID/"controller_v1",chain_plan.load(ledger),
        budget_s=BUDGET_SECONDS-(time.monotonic()-start),max_units=MAX_UNITS,source_verified=1,batch=BATCH,adopt=ADOPT,
        runner=lambda unit,deadline,expect:controller.run_child(unit,deadline,root,env,expect)))
    status=name+("_HOLD_HALTED" if metrics["halted"] else "_COMPLETE")
except Exception as exc:
    status=name+"_HOLD_"+type(exc).__name__
metrics["elapsed_s"]=round(time.monotonic()-start,3)
metrics={k:(int(v) if isinstance(v,bool) else v) for k,v in metrics.items() if isinstance(v,(int,float))}
dbutils.notebook.exit(json.dumps({"status":status,"execution_device":"cpu","quality_claim_allowed":False,
    "promotion_allowed":False,"quality_gate":{"status":status,"result":metrics}},sort_keys=True,allow_nan=False))
