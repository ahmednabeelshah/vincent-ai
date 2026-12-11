"""G15: the generated Databricks notebook is fresh, pinned, compiles, and fails safely."""
from tests.gptoss_stack import require_gptoss_stack

require_gptoss_stack()

import ast
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "vincent_gptoss_20b_v1.ipynb"


def _cells():
    return [("".join(c["source"]), c["cell_type"]) for c in json.loads(NB.read_text())["cells"]]


def test_notebook_is_fresh_and_pins_match():
    r = subprocess.run([sys.executable, "scripts/build_gptoss_notebook.py", "--check"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    src = _cells()[2][0]
    pins = json.loads(src[src.index("{"):src.index("}") + 1])
    import hashlib
    for rel, h in pins.items():
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == h, rel
    assert "vincent/gptoss/receipts.py" in pins and "data/gptoss/quant_v1/manifest.json" in pins


def test_all_code_cells_compile_and_defaults_are_safe():
    for src, kind in _cells():
        if kind == "code":
            ast.parse(src)
    cfg = _cells()[1][0]
    assert 'widget("MODE", "report")' in cfg and 'widget("DRY_RUN", "1")' in cfg
    text = "\n".join(s for s, _ in _cells())
    assert "dbutils.secrets.get" in text and "print(key" not in text
    assert "required_receipts" in text and "finish(\"BLOCKED\"" in text
    assert "NOT_MEASURED" in text


@pytest.mark.parametrize("mode,needles", [
    ("report", ["no CUDA", "model:"]),
    ("train", ["DRY_RUN is on", "confirmation phrase", "signing key"]),
])
def test_first_cells_run_and_block_safely_on_cpu(tmp_path, mode, needles):
    cells = [s for s, k in _cells() if k == "code"][:3]       # config, pins, preflight (stops on BLOCKED)
    script = tmp_path / "nb.py"
    script.write_text("\n\n".join(cells))
    env = dict(os.environ, REPO_ROOT=str(ROOT), MODE=mode, MODEL_DIR=str(tmp_path / "no_model"),
               OUT_DIR=str(tmp_path / "out"), RECEIPTS_DIR=str(tmp_path / "rc"), OMP_NUM_THREADS="1")
    r = subprocess.run([sys.executable, str(script)], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 1, r.stdout + r.stderr
    last = json.loads(r.stdout.strip().splitlines()[-1])
    assert last["status"] == "BLOCKED"
    for n in needles:
        assert any(n in b for b in last["blockers"]), (n, last["blockers"])
    assert not (tmp_path / "out").exists()                   # nothing written when blocked
