# Databricks notebook source
"""Read-only V9B R1 diagnostic. The archive includes the 900-second scientific guard."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import zipfile

root = next(p for p in (Path.cwd(), *Path.cwd().parents)
            if (p / 'Vincent_V9B_R1.zip').is_file())
archive = root / 'Vincent_V9B_R1.zip'
expected = '22592c26b18602e723b6c2a32f3f16669115dc3a6e836572797ddecc33f9a368'
if archive.is_symlink() or hashlib.sha256(archive.read_bytes()).hexdigest() != expected:
    raise RuntimeError('R1 package mismatch')
with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(archive) as bundle:
    prefix = 'Vincent_V9B_R1/experiments/v9b_programs/'
    members = ('native.py', 'compare.py', 'holdout.py', 'inventory.json', 'inventory.py',
               'learner.py', 'panels.py', 'screen.py')
    for name in members:
        (Path(tmp) / name).write_bytes(bundle.read(prefix + name))
    sys.path[:0] = [tmp, str(root)]
    import native
    for filename in members:
        if filename.endswith('.py'):
            module = sys.modules[filename[:-3]]
            if Path(module.__file__).resolve() != Path(tmp).resolve() / filename:
                raise RuntimeError('Unexpected R1 module')
    report = native.run()
    del sys.path[:2]
dbutils.notebook.exit(json.dumps(report, sort_keys=True, allow_nan=False))
