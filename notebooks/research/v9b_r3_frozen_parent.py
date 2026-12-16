# Databricks notebook source
"""Actual frozen V9B diagnosis; no training or private artifact writes."""
import json,sys
from pathlib import Path
root=next(p for p in (Path.cwd(),*Path.cwd().parents) if (p/"experiments/v9b_r3/frozen_parent_diagnostic.py").is_file())
sys.path.insert(0,str(root))
from experiments.v9b_r3.frozen_parent_diagnostic import run
dbutils.notebook.exit(json.dumps(run(),sort_keys=True,allow_nan=False))
