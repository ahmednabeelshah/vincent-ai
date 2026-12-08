"""The downloadable GPU smoke notebook: valid nbformat-4 JSON, up to date, and fail-safe on a machine without the GPU."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "vincent_gpu_smoke_rtxpro6000.ipynb"


def _code(nb):
    out = []
    for c in nb["cells"]:
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"])
        lines = [l for l in src.splitlines() if not l.startswith("%") and "dbutils.library.restartPython" not in l]
        out.append("\n".join(lines))
    return out


def _run(tmp_path, env):
    nb = json.loads(NB.read_text())
    script = tmp_path / "nb.py"
    script.write_text("\n\n".join(_code(nb)) + "\nprint('REPORT=' + json.dumps(REPORT, default=str))\n")
    import os
    p = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=300,
                       env={**os.environ, "CUDA_VISIBLE_DEVICES": "", **env}, cwd=tmp_path)
    assert p.returncode == 0, p.stderr[-2000:]
    line = [l for l in p.stdout.splitlines() if l.startswith("REPORT=")][-1]
    return json.loads(line[len("REPORT="):]), p.stdout


def test_notebook_is_valid_and_current():
    nb = json.loads(NB.read_text())
    assert nb["nbformat"] == 4 and nb["cells"][-1]["cell_type"] == "code"
    assert "application/vnd.databricks.v1+notebook" in nb["metadata"]
    for src in _code(nb):
        compile(src, "cell", "exec")
    assert subprocess.run([sys.executable, str(ROOT / "scripts/build_smoke_notebook.py"), "--check"]).returncode == 0
    text = NB.read_text()
    assert "c1899de289a04d12100db370d81485cdf75e47ca" in text and "9216db5781bf21249d130ec9da846c4624c16137" in text


def test_default_is_dry_run_and_touches_nothing(tmp_path):
    report, out = _run(tmp_path, {})
    assert report["verdict"] == "DRY_RUN" and report["stages"] == {}
    assert "skip hardware" in out


def test_without_license_ack_nothing_runs(tmp_path):
    report, _ = _run(tmp_path, {"RUN": "yes"})
    assert report["verdict"] == "FAIL" and "LICENSE_ACK" in report["stopped_reason"] and report["stages"] == {}


def test_without_blackwell_gpu_stops_at_hardware_and_final_cell_reports(tmp_path):
    report, out = _run(tmp_path, {"RUN": "yes", "LICENSE_ACK": "Test Operator 2026-12-08", "LOAD_32B": "yes"})
    assert report["verdict"] == "FAIL" and "CUDA" in report["stopped_reason"]
    assert set(report["stages"]) <= {"hardware"}
    for later in ("dependencies", "kernels", "qlora_0.6b", "qlora_32b"):
        assert f"skip {later}" in out
