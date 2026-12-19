# Databricks notebook source
"""Read-only cold-job recovery of the synthetic private storage probe."""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path('/Volumes/workspace/default/vincent_research_state')
MARKER = ROOT / 'provider-custody-probe-v1.bin'
PAYLOAD = b'vincent-private-custody-provider-probe-v1\n' + bytes(range(256))
metrics = dict(actual_model=False, optimizer_steps=0, probe=True, cold_job_readback=False)
try:
    assert os.getenv('GITHUB_ACTIONS') != 'true'
    assert ROOT.is_dir() and ROOT.resolve() == ROOT and not ROOT.is_symlink()
    with os.fdopen(os.open(MARKER, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), 'rb') as f:
        raw = f.read(len(PAYLOAD)+1)
    assert raw == PAYLOAD and hashlib.sha256(raw).digest() == hashlib.sha256(PAYLOAD).digest()
    metrics['cold_job_readback'] = True
    status = 'PRIVATE_STORAGE_COLD_JOB_PASSED'
except Exception as exc:
    status = 'PRIVATE_STORAGE_COLD_JOB_HOLD_' + type(exc).__name__
dbutils.notebook.exit(json.dumps(dict(status=status, execution_device='cpu', promotion_allowed=False,
    quality_claim_allowed=False, quality_gate=dict(status=status, result=metrics)), sort_keys=True))
