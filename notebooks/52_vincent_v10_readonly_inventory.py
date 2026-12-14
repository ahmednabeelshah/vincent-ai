# Databricks notebook source
"""Fixed CPU-only, private V10 inventory; does not write or restore checkpoints."""
import hashlib,json,sys
from pathlib import Path
root=next((p for p in [Path.cwd(),*Path.cwd().parents] if (p/"vincent/neural_fusion/v10_inventory.py").is_file()),None)
if root is None:raise RuntimeError("Pinned source missing")
sys.path.insert(0,str(root))
from vincent.neural_fusion.v10_inventory import inventory
result=inventory(Path("/Volumes/workspace/default/vincent_checkpoints"))
result["effective_runner_sha256"]=hashlib.sha256(spark.sql("SELECT current_user() AS runner").first()["runner"].encode()).hexdigest()
dbutils.notebook.exit(json.dumps(result,allow_nan=False))
