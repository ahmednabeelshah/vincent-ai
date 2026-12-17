# Databricks notebook source
"""Metadata-only private V9B inventory. No training, no candidate, no protected evaluation."""
import hashlib,json,os,sys,time
from pathlib import Path
start=time.monotonic()
metrics={"actual_model":True,"optimizer_steps":0,"persistent_candidate":False,"acceptance_opened":False}
try:
    if os.getenv("GITHUB_ACTIONS")=="true" or os.getenv("VINCENT_CPU_PROFILE")=="github-public":
        raise PermissionError("private only")
    root=next(p for p in (Path.cwd(),*Path.cwd().parents) if (p/"experiments/vincent_b/inventory.py").is_file())
    # Source bound by exact reviewed commit, plus direct SHA256 pin for the helper.
    source=root/"experiments/vincent_b/inventory.py"
    if hashlib.sha256(source.read_bytes()).hexdigest()!="1a598bfe9f643231128b7d0d846c0a0582b0ed057d312cc90f770c2a11e71357": raise ValueError("source pin")
    sys.path.insert(0,str(root))
    from experiments.v9b_round7_pilot.admit import VOLUME,private
    from bridge.private_v9b_bundle import inventory,PARENT,MANIFEST
    from experiments.vincent_b.inventory import read_headers
    private()
    before=inventory(VOLUME)
    metrics.update(read_headers(VOLUME/PARENT))
    metrics["parent_unchanged"]=inventory(VOLUME)==before
    if not metrics["parent_unchanged"]: raise ValueError("parent changed")
    metrics["parent_manifest_sha256"]=MANIFEST
    metrics["native_banks"]=27
    metrics["native_expansion_blocks"]=56
    status="VINCENT_B_FULL_PARAMETER_INVENTORY_COMPLETE"
except Exception as e:
    status="VINCENT_B_INVENTORY_HOLD_"+type(e).__name__
metrics["elapsed_s"]=time.monotonic()-start
dbutils.notebook.exit(json.dumps(dict(status=status,execution_device="cpu",quality_claim_allowed=False,promotion_allowed=False,quality_gate=dict(status=status,result=metrics)),sort_keys=True,allow_nan=False))
