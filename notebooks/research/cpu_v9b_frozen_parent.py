# Databricks notebook source
"""Actual V9B diagnostic, strictly CPU-only and read-only."""
import json, os, sys
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES'] = ''
root = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / 'experiments/v9b_r3/frozen_parent_diagnostic.py').is_file())
sys.path.insert(0, str(root))
import torch
if torch.cuda.is_available():
    raise RuntimeError('CPU-only execution required')
from experiments.v9b_r3.frozen_parent_diagnostic import run
result = run(device='cpu', threads=2, max_seconds=14400)
if result.get('execution_device') != 'cpu' or result.get('optimizer_steps') != 0 or result.get('checkpoint_readback') is not True:
    raise RuntimeError('Invalid CPU diagnostic evidence')
dbutils.notebook.exit(json.dumps(result, sort_keys=True, allow_nan=False))
