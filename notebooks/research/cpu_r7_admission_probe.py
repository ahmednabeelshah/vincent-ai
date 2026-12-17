# Databricks notebook source
"""Read-only authenticated readiness check for the existing Round 7 pilot.
No model restore, training, panel evaluation, secret mutation, or persistence.
Do not output secret values, paths, hashes, or any panel text/labels.
"""
import json,os,sys,time
from pathlib import Path
started=time.monotonic()
metrics=dict(training_performed=False,optimizer_steps=0,promotion_allowed=False,
             scientific_admission=False,sealed_clearance=False)
stage="PRIVATE_BOUNDARY"
try:
    if "GITHUB_ACTIONS" in os.environ or os.getenv("VINCENT_CPU_PROFILE")=="github-public":
        raise PermissionError("private executor")
    root=next(p for p in (Path.cwd(),*Path.cwd().parents) if (p/"experiments/v9b_round7_pilot/admit.py").is_file())
    sys.path.insert(0,str(root))
    from experiments.v9b_round7_pilot.admit import open_grant,private_file,private,require
    from experiments.v9b_round7_pilot.source_stage import bound_source,DEST
    private()
    stage="EXISTING_AUTHENTICATED_PILOT_GRANT"
    metrics["source_stage_present"]=DEST.is_dir()
    g,lease=open_grant(dbutils,root/"notebooks/research/cpu_r7_actual_curriculum_pilot.py","pilot")
    metrics["pilot_grant_verified"]=True
    metrics["native_reference_requested"]=g["plan"].get("execution_profile")=="native_reference"
    stage="INDEPENDENT_DENY_FILE"
    private_file(g["deny_path"],g["deny_sha256"])
    metrics["deny_file_hash_verified"]=True
    stage="DEVELOPMENT_PANEL_FILE"
    private_file(g["panel_path"],g["panel_file_sha256"])
    metrics["development_panel_hash_verified"]=True
    stage="STAGED_SOURCE_BINDING"
    bound_source(g,lease)
    metrics["staged_source_binding_verified"]=True
    lease()
    status="R7_PILOT_METADATA_PREFLIGHT_COMPLETE"
except Exception as exc:
    status="R7_PILOT_METADATA_HOLD_"+stage+"_"+type(exc).__name__
metrics.update(elapsed_s=time.monotonic()-started)
dbutils.notebook.exit(json.dumps(dict(status=status,execution_device="cpu",quality_claim_allowed=False,promotion_allowed=False,quality_gate=dict(status=status,metrics=metrics)),sort_keys=True,allow_nan=False))
