# Databricks notebook source
# Folded candidate (isolated chain directory), one segment of the cumulative recipe (free CPU): load the chain state, train, save, evaluate on held out sets, append one curve point. Parent read from the read only copy.
# MAGIC %uv pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0+cpu

# COMMAND ----------

# MAGIC %uv pip install numpy==2.2.6 numba==0.61.2 llvmlite==0.44.0 safetensors==0.7.0 packaging==25.0

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import hashlib,json,os,resource,subprocess,sys,tempfile,time
from pathlib import Path
SEGMENT=2
BUDGET_SECONDS=10800
RESERVE_SECONDS=1200
ARM="control"
SEED=0
EXPECT_STEP=250
SOURCE_FILES=316
SOURCE_DIGEST="b6e86c3cc2a23e298960a05589dd23e90a261f7a6531837b8caaf7663fffcab9"
DIRS=["bridge","experiments/native_diagnostic_v2","experiments/v9b_engine","experiments/v9b_r3","experiments/v9b_round7_complete","experiments/v9b_round7_learning","experiments/v9b_round7_origin","experiments/v9b_round7_origin/legacy","experiments/v9b_round7_pilot","experiments/v9b_round7_revision","experiments/vincent_unified","vincent","vincent/learning_control","vincent/learning_core","vincent/neural_fusion","vincent/neural_fusion/vincent_native"]
start=time.monotonic()
name="NATIVE_FOLDED_CUMULATIVE_CPU_V1"
status=name+"_HOLD"
metrics={"actual_model":0,"promotion_allowed":0,"stage_code":0,"segment":SEGMENT,"seed":SEED,"control_arm":int(ARM=="control"),"expected_step":EXPECT_STEP}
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
    metrics["source_files"]=len(rows)
    metrics["source_verified"]=int(len(rows)==SOURCE_FILES and digest==SOURCE_DIGEST)
    if metrics["source_verified"]!=1:
        raise ValueError("source binding")
    env=dict(os.environ,OMP_NUM_THREADS="4",MKL_NUM_THREADS="4",NUMBA_NUM_THREADS="4",NUMBA_THREADING_LAYER="workqueue",
             OPENBLAS_NUM_THREADS="1",CUDA_VISIBLE_DEVICES="")
    with tempfile.TemporaryDirectory(prefix="vincent-folded-cumulative-",dir="/tmp") as tmp:
        deadline=start+BUDGET_SECONDS
        outcome=None
        try:
            subprocess.run([sys.executable,"-c","import sys;from vincent.learning_control.folded_cumulative import child_main;child_main(sys.argv[1:])",
                            tmp,str(deadline),str(RESERVE_SECONDS),ARM,str(SEED),str(EXPECT_STEP)],cwd=root,env=env,check=True,timeout=max(1,deadline-time.monotonic()),
                           stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        except (subprocess.TimeoutExpired,subprocess.CalledProcessError) as exc:
            outcome=type(exc).__name__
        p=Path(tmp)/"receipt.json"
        child={}
        if p.is_file() and not p.is_symlink() and p.stat().st_size<262144:
            child=json.loads(p.read_text())
        metrics.update(child)
        if (outcome is None and child.get("status")=="COMPLETE" and child.get("parent_unchanged")==1 and child.get("actual_model")==1
                and child.get("parent_from_vault")==1 and child.get("frozen_unchanged")==1 and child.get("marker_unchanged")==1):
            status=name+"_COMPLETE"
        else:
            status=name+"_HOLD_"+str(child.get("stage","CHILD"))+"_"+str(child.get("error_type",outcome or "INCOMPLETE"))
except Exception as exc:
    metrics["error_type"]=type(exc).__name__
    status=name+"_HOLD_SOURCE_"+type(exc).__name__
metrics["elapsed_s"]=round(time.monotonic()-start,3)
metrics["peak_rss_bytes"]=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss*1024
metrics={k:(int(v) if isinstance(v,bool) else v) for k,v in metrics.items() if isinstance(v,(int,float))}
dbutils.notebook.exit(json.dumps({"status":status,"execution_device":"cpu","quality_claim_allowed":False,
    "promotion_allowed":False,"quality_gate":{"status":status,"result":metrics}},sort_keys=True,allow_nan=False))
# Segment 2 of the folded candidate: control seed 0, step 250 to 500.