# Databricks notebook source
"""Read-only score recovery from the existing V10 slot-1 cache."""

import json
from pathlib import Path
import sys

root = next((p for p in (Path.cwd(), *Path.cwd().parents)
             if (p / "vincent/neural_fusion/v10_cached_baseline.py").is_file()), None)
if root is None:
    raise RuntimeError("Pinned Vincent Git source missing")
sys.path.insert(0, str(root))

from vincent.neural_fusion.v10_cached_baseline import score_cached_baseline

result = score_cached_baseline("/Volumes/workspace/default/vincent_checkpoints")
dbutils.notebook.exit(json.dumps(result, sort_keys=True, allow_nan=False))
