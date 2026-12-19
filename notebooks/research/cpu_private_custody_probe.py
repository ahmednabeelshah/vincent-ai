# Databricks notebook source
"""Free CPU-only private storage admission probe; no model access/training."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path('/Volumes/workspace/default/vincent_research_state')
MARKER = ROOT / 'provider-custody-probe-v1.bin'
PAYLOAD = b'vincent-private-custody-provider-probe-v1\n' + bytes(range(256))
HASH = hashlib.sha256(PAYLOAD).hexdigest()
metrics = dict(actual_model=False, optimizer_steps=0, probe=True, stage='ADMISSION',
               private_read_write=False, exclusive_create=False, fsync=False,
               fresh_process_readback=False)
try:
    assert os.getenv('GITHUB_ACTIONS') != 'true'
    assert ROOT.is_dir() and not ROOT.is_symlink() and ROOT.resolve() == ROOT
    assert not MARKER.exists(), 'probe already exists; never overwrite'
    metrics['stage'] = 'WRITE'
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    with os.fdopen(os.open(MARKER, flags, 0o600), 'wb') as f:
        assert f.write(PAYLOAD) == len(PAYLOAD)
        f.flush()
        os.fsync(f.fileno())
    metrics['fsync'] = True
    assert MARKER.read_bytes() == PAYLOAD
    metrics['private_read_write'] = True
    metrics['stage'] = 'EXCLUSIVE'
    try:
        fd = os.open(MARKER, flags, 0o600)
    except FileExistsError:
        metrics['exclusive_create'] = True
    else:
        os.close(fd)
        raise RuntimeError('provider does not enforce exclusive creation')
    metrics['stage'] = 'COLD_READ'
    child = subprocess.run([sys.executable, '-c',
        'import hashlib,sys; from pathlib import Path; print(hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest())',
        str(MARKER)], check=True, capture_output=True, text=True, timeout=30)
    assert child.stdout.strip() == HASH and MARKER.read_bytes() == PAYLOAD
    metrics['fresh_process_readback'] = True
    metrics['stage'] = 'COMPLETE'
    status = 'PRIVATE_STORAGE_PROBE_PASSED'
except Exception as exc:
    status = 'PRIVATE_STORAGE_PROBE_HOLD_' + metrics['stage'] + '_' + type(exc).__name__
# Output is strictly bounded aggregate booleans. No private weights, paths or credentials.
dbutils.notebook.exit(json.dumps(dict(status=status, execution_device='cpu',
    promotion_allowed=False, quality_claim_allowed=False,
    quality_gate=dict(status=status, result=metrics)), sort_keys=True))
