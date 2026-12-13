# Databricks notebook source
"""Verify numerical composition from the real V4 component; no training or model promotion."""
import hashlib,json,sys,time
from pathlib import Path
import torch
root=next((p for p in [Path.cwd(),*Path.cwd().parents] if (p/"vincent/neural_fusion/numerical_composition.py").is_file()),None)
if root is None:raise RuntimeError("Pinned source missing")
sys.path.insert(0,str(root))
from vincent.neural_fusion.numerical_composition import NumericalKernel,benchmark,PARENT,CELL_SHA
from vincent.neural_fusion.digit_arithmetic import load_component
from vincent.neural_fusion.vincent_native.pilot_acceptance import sha
volume=Path("/Volumes/workspace/default/vincent_checkpoints")
src=volume/"native_sampled_peer_digit_component_v4"
parent=volume/"native_sampled_peer_a10_structured_v3"
dest=volume/"native_sampled_peer_composition_v5"
if dest.exists():raise RuntimeError("Preserve existing report")
if sha(parent/"provenance_manifest.json")!=PARENT or sha(src/"digit_cell.safetensors")!=CELL_SHA:raise RuntimeError("Immutable parent mismatch")
if not torch.cuda.is_available() or torch.cuda.device_count()!=1 or "A10G" not in torch.cuda.get_device_name(0):raise RuntimeError("A10G required")
torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32=False
torch.cuda.reset_peak_memory_stats()
t0=time.monotonic()
cell=load_component(src,PARENT).cuda().eval()
kernel=NumericalKernel(cell)
result=benchmark(kernel)
cpu=NumericalKernel(cell.cpu())
if cpu.table!=kernel.table or benchmark(cpu)!=result:raise RuntimeError("CPU/GPU parity mismatch")
gate=all(result[k]["correct"]==result[k]["tested"] for k in ("division","rounded_ratio","structured_routed","financial")) and result["unsupported"]["rejected"]==result["unsupported"]["tested"]
report={"status":"A10G_NUMERICAL_COMPOSITION_COMPLETED","gpu":torch.cuda.get_device_name(0),"parent_manifest_sha256":PARENT,"digit_component_sha256":CELL_SHA,"results":result,"composition_gate_passed":gate,"cpu_gpu_table_parity":True,"parent_weights_changed":False,"production_ready":False,"promotion_allowed":False,"full_model_fusion":False,"general_phase_locked":True,"elapsed_seconds":round(time.monotonic()-t0,3),"peak_reserved_bytes":torch.cuda.max_memory_reserved()}
if "spark" in globals():report["effective_runner_sha256"]=hashlib.sha256(spark.sql("SELECT current_user() AS runner").first()["runner"].encode()).hexdigest()
dest.mkdir(parents=True,exist_ok=False)
path=dest/"report.json";raw=json.dumps(report,sort_keys=True,indent=2,allow_nan=False)
with path.open("x") as f:f.write(raw)
if path.read_text()!=raw:raise RuntimeError("Report readback mismatch")
report["private_report_sha256"]=sha(path)
dbutils.notebook.exit(json.dumps(report,allow_nan=False))
