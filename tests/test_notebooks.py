"""Execute every generated Databricks notebook in DRY_RUN mode (dbutils-free) to prove the cells run end to end."""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

NB = sorted((Path(__file__).resolve().parent.parent / "notebooks").glob("*.py"))


@pytest.mark.parametrize("path", NB, ids=lambda p: p.stem)
def test_notebook_dry_run(path, tmp_path):
    src = path.read_text()
    code = "\n".join(l for l in src.splitlines() if not l.startswith("# MAGIC") and not l.startswith("%"))
    code = code.replace("dbutils.library.restartPython()", "pass")
    script = tmp_path / path.name
    script.write_text(code)
    env = {**os.environ, "DRY_RUN": "true", "RUN_TESTS": "false", "OUT_DIR": str(tmp_path / "data"), "N_EXAMPLES": "300",
           "PYTHONPATH": str(path.parent.parent)}
    r = subprocess.run([sys.executable, str(script)], cwd=path.parent, env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-1500:]
