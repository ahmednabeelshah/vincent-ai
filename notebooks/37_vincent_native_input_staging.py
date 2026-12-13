# Databricks notebook source
"""Bounded CPU-only input preparation; no training or source-weight transfer."""
import hashlib
import json
import sys
import tempfile
from pathlib import Path

root = next((p for p in [Path.cwd(), *Path.cwd().parents] if (p / "vincent/neural_fusion/native_input_staging.py").is_file()), None)
if root is None:
    raise RuntimeError("Pinned Vincent Git source root unavailable")
sys.path.insert(0, str(root))
from vincent.neural_fusion.native_input_staging import download_source, stage

volume = Path("/Volumes/workspace/default/vincent_checkpoints")
if not volume.is_dir() or volume.is_symlink():
    raise RuntimeError("Verified existing Vincent volume unavailable")
with tempfile.TemporaryDirectory(prefix="vincent-input-download-") as tmp:
    tmp = Path(tmp)
    download_source(tmp / "source", tmp / "metadata")
    report = stage(tmp / "source", tmp / "metadata", volume / "native_unification_inputs_v2")
if "spark" in globals():
    principal = spark.sql("SELECT current_user() AS runner").first()["runner"]
    report["effective_runner_sha256"] = hashlib.sha256(principal.encode()).hexdigest()
dbutils.notebook.exit(json.dumps(report, allow_nan=False))
