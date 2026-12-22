# Databricks notebook source
# Parent vault verification (free CPU): effective grants, refused test write, pinned inventory, restore from the vault copy and exact continuity. Originals only read.
# MAGIC %uv pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0+cpu

# COMMAND ----------

# MAGIC %uv pip install numpy==2.2.6 numba==0.61.2 llvmlite==0.44.0 safetensors==0.7.0 packaging==25.0

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import hashlib,json,os,resource,subprocess,sys,tempfile,time,uuid
from pathlib import Path
MODE="resume"
BUDGET_SECONDS=3600
SOURCE_FILES=309
SOURCE_DIGEST="a181301047b8fcd5bd68fa38c4010f0a3059d3000d80645c4cb59943b8c72d21"
DIRS=["bridge","experiments/native_diagnostic_v2","experiments/v9b_engine","experiments/v9b_r3","experiments/v9b_round7_complete","experiments/v9b_round7_learning","experiments/v9b_round7_origin","experiments/v9b_round7_origin/legacy","experiments/v9b_round7_pilot","experiments/v9b_round7_revision","experiments/vincent_unified","vincent","vincent/learning_control","vincent/learning_core","vincent/neural_fusion","vincent/neural_fusion/vincent_native"]
start=time.monotonic()
name="NATIVE_PARENT_VAULT_VERIFY_V1"
status=name+"_HOLD"
metrics={"actual_model":0,"promotion_allowed":0,"stage_code":0}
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
    trainer="25bdd244-46f5-4d44-a661-d040d7624235"
    original="/Volumes/workspace/default/vincent_checkpoints"
    vault="/Volumes/workspace/default/vincent_parent_readonly"
    who=str(spark.sql("SELECT current_user() AS u").collect()[0]["u"])
    metrics["identity_is_trainer"]=int(who==trainer)
    if who!=trainer:
        raise ValueError("identity")
    held=[(str(r["ActionType"]).upper().replace("_"," "),str(r["ObjectType"]).lower())
          for r in spark.sql(f"SHOW GRANTS `{trainer}` ON VOLUME workspace.default.vincent_parent_readonly").collect()]
    acts={a for a,_ in held}
    metrics.update(grant_rows=len(held),grant_read=int("READ VOLUME" in acts),grant_write=int("WRITE VOLUME" in acts),
                   grant_all=int("ALL PRIVILEGES" in acts),grant_manage=int("MANAGE" in acts),
                   grant_inherited_rows=sum(level!="volume" for _,level in held))
    owner=spark.sql("SELECT volume_owner AS o FROM workspace.information_schema.volumes WHERE volume_schema='default' AND volume_name='vincent_parent_readonly'").collect()
    metrics["vault_owner_visible"]=int(bool(owner))
    metrics["vault_owned_by_trainer"]=int(bool(owner) and str(owner[0]["o"])==trainer)
    target=Path(vault)/(".write_probe_"+uuid.uuid4().hex)
    try:
        with target.open("xb") as handle:
            handle.write(b"probe")
        metrics["write_refused"]=0
        target.unlink()
    except OSError as exc:
        metrics["write_refused"]=1
        metrics["write_errno"]=int(exc.errno or 0)
    sys.path.insert(0,str(root))
    from bridge.private_v9b_bundle import inventory
    copy_inventory=inventory(vault)
    metrics["vault_pinned_files"]=len(copy_inventory)
    metrics["vault_matches_original"]=int(copy_inventory==inventory(original))
    metrics["vault_total_files"]=sum(p.is_file() for p in Path(vault).rglob("*"))
    env=dict(os.environ,OMP_NUM_THREADS="4",MKL_NUM_THREADS="4",NUMBA_NUM_THREADS="4",NUMBA_THREADING_LAYER="workqueue",
             OPENBLAS_NUM_THREADS="1",CUDA_VISIBLE_DEVICES="")
    with tempfile.TemporaryDirectory(prefix="vincent-continuity-"+MODE+"-",dir="/tmp") as tmp:
        deadline=start+BUDGET_SECONDS
        outcome=None
        try:
            subprocess.run([sys.executable,"-c","import sys;from vincent.learning_control.continuity import child_main;child_main(sys.argv[1:])",
                            tmp,str(deadline),MODE],cwd=root,env=env,check=True,timeout=max(1,deadline-time.monotonic()),
                           stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        except (subprocess.TimeoutExpired,subprocess.CalledProcessError) as exc:
            outcome=type(exc).__name__
        p=Path(tmp)/"receipt.json"
        child={}
        if p.is_file() and not p.is_symlink() and p.stat().st_size<65536:
            child=json.loads(p.read_text())
        metrics.update(child)
        if (outcome is None and child.get("status")=="COMPLETE" and child.get("parent_unchanged")==1
                and child.get("actual_model")==1 and child.get("marker_unchanged")==1 and child.get("continuity_exact")==1
                and child.get("parent_from_vault")==1 and metrics["grant_read"]==1 and metrics["write_refused"]==1 and metrics["vault_matches_original"]==1
                and not (metrics["grant_write"] or metrics["grant_all"] or metrics["grant_manage"] or metrics["vault_owned_by_trainer"])):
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
