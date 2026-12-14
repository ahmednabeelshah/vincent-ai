# Databricks notebook source
"""Bounded private CPU expansion; use only an explicitly authorized native workload."""
import sys,json,time,tempfile
from pathlib import Path
root=next((p for p in [Path.cwd(),*Path.cwd().parents] if (p/"vincent/neural_fusion/real_glm_expansion.py").is_file()),None)
if root is None:raise RuntimeError("Pinned source missing")
sys.path.insert(0,str(root))
import torch
from vincent.neural_fusion.real_glm_expansion import run_private
from vincent.neural_fusion.vincent_native.pilot_acceptance import sha,preserve_private_checkpoint
torch.set_num_threads(2)
volume=Path("/Volumes/workspace/default/vincent_checkpoints")
parent=volume/"native_sampled_peer_a10_structured_v3"
dest=volume/"native_sampled_peer_glm_expansion_v6"
if dest.exists():raise FileExistsError("Preserve existing candidate")
t0=time.monotonic()
with tempfile.TemporaryDirectory(prefix='vincent-glm-expansion-') as tmp:
    local=Path(tmp)/'candidate'
    report=run_private(parent,local)
    report['private_volume']=preserve_private_checkpoint(local,dest)

report.update(elapsed_seconds=round(time.monotonic()-t0,3),gpu_used=False,production_ready=False)
report["manifest_sha256"]=sha(dest/"provenance_manifest.json")
path=dest/"expansion_report.json"
with path.open("x") as f:f.write(json.dumps(report,sort_keys=True,indent=2,allow_nan=False))
report["report_sha256"]=sha(path)
dbutils.notebook.exit(json.dumps(report,allow_nan=False))
