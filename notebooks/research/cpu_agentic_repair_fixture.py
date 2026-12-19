# Databricks notebook source
# Public synthetic fixture only. No weights, private data, GPU or installs.
import json
import sys
from pathlib import Path

root = next(p for p in (Path.cwd(), *Path.cwd().parents)
            if (p / "experiments/agentic_repair_fixture.py").is_file())
sys.path.insert(0, str(root))
from experiments.agentic_repair_fixture import benchmark

receipt = benchmark()
assert receipt["actual_model"] is False
assert receipt["results"]["adaptive_feedback"]["cases"] == 150
dbutils.notebook.exit(json.dumps(receipt, sort_keys=True))
