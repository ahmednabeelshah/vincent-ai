"""Tests for non-interactive Termux V7 quality configurator (scripts/termux/setup_v7_quality.py)."""
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SETUP_PATH = ROOT / "scripts" / "termux" / "setup_v7_quality.py"
CTL_PATH = ROOT / "scripts" / "termux" / "v7_controller.py"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_setup_v7_quality_auto_discovers_without_nano_or_secrets(tmp_path):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    log = tmp_path / "cli.log"
    stub = bindir / "databricks"
    stub.write_text(f"""#!/usr/bin/env bash
echo "$@" >> {log}
case "$1 $2" in
  "current-user me") echo '{{"userName": "owner@example.com"}}';;
  "jobs list") echo '{{"jobs": [{{"job_id": 901, "settings": {{"name": "vincent-quant-v7-a10g"}}}}]}}';;
  "clusters list") echo '{{"clusters": []}}';;
  *) echo '{{}}';;
esac
""", encoding="utf-8")
    stub.chmod(0o755)
    conf = tmp_path / "v7.env"
    env = {
        **{k: v for k, v in os.environ.items() if not k.startswith("DATABRICKS")},
        "PATH": f"{bindir}{os.pathsep}{os.environ['PATH']}",
        "VINCENT_V7_CONF": str(conf),
        "VINCENT_DATABRICKS_PROFILE": "phone",
        "VINCENT_BRANCH": "dev/vincent-training-ready",
    }
    p = subprocess.run(
        [sys.executable, str(SETUP_PATH), "--conf", str(conf), "--plan"],
        capture_output=True, text=True, env=env, stdin=subprocess.DEVNULL, timeout=60,
    )
    assert p.returncode == 0, p.stderr + p.stdout
    assert conf.is_file()
    ctl = _load("v7_ctl_check", CTL_PATH)
    parsed = ctl.load_conf(conf)
    assert parsed["VINCENT_JOB_ID"] == "901"
    assert parsed["REPO_ROOT"] == "/Workspace/Users/owner@example.com/vincent-ai"
    assert parsed["TRAIN_ROWS"] == "5600" and parsed["VAL_ROWS"] == "240"
    assert parsed["VRAM_STOP_FRACTION"] == "0.90" and parsed["ACT_OFFLOAD"] == "yes"
    assert '"RUN": "no"' in p.stdout
    assert "plan only: nothing was sent" in p.stdout
    calls = log.read_text(encoding="utf-8").splitlines()
    assert all("--profile phone" in c for c in calls)
