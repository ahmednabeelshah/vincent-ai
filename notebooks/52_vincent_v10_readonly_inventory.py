# Databricks notebook source
"""Fixed, read-only original V10 inventory. Not admitted to a live workload.

Requires explicit private-volume read authorization. No training, GPU allocation,
file creation, deletion, upload, or checkpoint restoration.
"""
import json, sys
from pathlib import Path
root=next((p for p in [Path.cwd(),*Path.cwd().parents] if (p/"vincent/neural_fusion/v10_resume.py").is_file()),None)
if root is None:raise RuntimeError("Pinned source missing")
sys.path.insert(0,str(root))
from vincent.neural_fusion.v10_resume import inspect_original_checkpoint
result=inspect_original_checkpoint(Path("/Volumes/workspace/default/vincent_checkpoints/native_sampled_functional_fusion_v10"))
dbutils.notebook.exit(json.dumps(result,allow_nan=False))
