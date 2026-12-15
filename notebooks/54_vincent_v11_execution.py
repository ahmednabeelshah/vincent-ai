# Databricks notebook source
"""Use only with a reviewed server-controlled source, plan, lease and job settings."""

import json
from pathlib import Path
import sys

root = next((p for p in (Path.cwd(), *Path.cwd().parents)
             if (p / "vincent/neural_fusion/v11_databricks.py").is_file()), None)
if root is None:
    raise RuntimeError("Pinned Vincent Git source missing")
sys.path.insert(0, str(root))

from vincent.neural_fusion.v11_databricks import run_job

dbutils.widgets.text("reviewed_plan_path", "")
dbutils.widgets.text("reviewed_plan_sha256", "")
dbutils.widgets.dropdown("stage", "preflight", ["preflight", "train", "evaluate", "export"])
report = run_job(dbutils.widgets.get("reviewed_plan_path"), dbutils.widgets.get("reviewed_plan_sha256"),
                 dbutils.widgets.get("stage"))
dbutils.notebook.exit(json.dumps(report, sort_keys=True, allow_nan=False))
