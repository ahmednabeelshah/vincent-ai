"""scripts/termux/v7_controller.py: settings without secrets, a launch that needs a human at a terminal, and the
exit-JSON memory summary. The Databricks CLI is replaced by a stub on PATH that logs every call."""
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CTL_PATH = ROOT / "scripts/termux/v7_controller.py"
spec = importlib.util.spec_from_file_location("v7_controller", CTL_PATH)
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)

CONF_OK = """
# test settings
VINCENT_CLUSTER_ID=0101-abc   # an A10G cluster
VINCENT_NOTEBOOK_PATH=/Users/someone/vincent_quant_v7_memory
REPO_ROOT=/Workspace/Users/someone/vincent-ai
CKPT_DEST=/Volumes/main/default/ck/vincent/quant_v7
LICENSE_ACK="Test Owner 2026-12-09"
STAGES=stress
"""


def _stub(tmp_path, report=None):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    log = tmp_path / "cli.log"
    (tmp_path / "get-run.json").write_text(json.dumps(
        {"run_id": 77, "state": {"life_cycle_state": "TERMINATED", "result_state": "SUCCESS"}, "tasks": [{"run_id": 78}]}))
    (tmp_path / "get-run-output.json").write_text(json.dumps(
        {"notebook_output": {"result": json.dumps(report or {"verdict": "DRY_RUN"}), "truncated": False}}))
    stub = bindir / "databricks"
    stub.write_text(f"""#!/usr/bin/env bash
echo "$@" >> {log}
case "$1 $2" in
  "jobs get-run") cat {tmp_path}/get-run.json;;
  "jobs get-run-output") cat {tmp_path}/get-run-output.json;;
  "jobs submit"|"jobs run-now") echo '{{"run_id": 77}}';;
  *) echo '{{}}';;
esac
""")
    stub.chmod(0o755)
    conf = tmp_path / "v7.env"
    conf.write_text(CONF_OK)
    env = {**{k: v for k, v in os.environ.items() if not k.startswith("DATABRICKS")},
           "PATH": f"{bindir}{os.pathsep}{os.environ['PATH']}", "VINCENT_V7_CONF": str(conf),
           "XDG_STATE_HOME": str(tmp_path / "state"), "VINCENT_DATABRICKS_PROFILE": "phone"}
    return env, log


def _ctl(env, *args, stdin=subprocess.DEVNULL):
    return subprocess.run([sys.executable, str(CTL_PATH), *args], capture_output=True, text=True, env=env,
                          stdin=stdin, timeout=120)


def test_param_keys_are_exactly_the_v7_notebook_widgets():
    nb = json.loads((ROOT / "notebooks/vincent_quant_32b_a10_v7_memory.ipynb").read_text())
    src = "".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    widgets = set(re.findall(r'(?:widget|flag)\("([A-Z_]+)"', src))
    assert set(C.PARAM_KEYS) == widgets
    assert C.GPU_CONFIRM_PHRASE in src


def test_settings_parse_and_refuse_secrets_and_guard_keys(tmp_path):
    p = tmp_path / "v7.env"
    p.write_text(CONF_OK)
    conf = C.load_conf(p)
    assert conf["LICENSE_ACK"] == "Test Owner 2026-12-09" and conf["VINCENT_CLUSTER_ID"] == "0101-abc"
    for bad, msg in (("DATABRICKS_TOKEN=dapi0123456789abcdef0123456789", "credential"),
                     ("CKPT_DEST=dapi0123456789abcdef0123456789ab", "credential"),
                     ("RUN=yes", "only by `launch`"), ("CONFIRM_GPU=I-RUN-THIS-ON-ONE-A10G", "only by `launch`"),
                     ("LORA_RANK=128", "unknown setting")):
        p.write_text(CONF_OK + bad + "\n")
        with pytest.raises(C.ControllerError, match=re.escape(msg)):
            C.load_conf(p)
    example = C.load_conf(ROOT / "scripts/termux/v7.env.example")       # the shipped example parses
    assert example["STAGES"] == "stress" and example["VINCENT_JOB_ID"] == ""


def test_params_and_payloads(tmp_path):
    p = tmp_path / "v7.env"
    p.write_text(CONF_OK)
    conf = C.load_conf(p)
    plan = C.build_params(conf, {"STRESS_STEPS": "2"}, confirm=None)
    assert plan["RUN"] == "no" and "CONFIRM_GPU" not in plan and plan["RESUME"] == "auto"
    with pytest.raises(C.ControllerError, match="does not match"):
        C.build_params(conf, {}, confirm="yes please")
    with pytest.raises(C.ControllerError, match="0.90"):
        C.build_params(conf, {"VRAM_STOP_FRACTION": "0.95"}, confirm=None)
    with pytest.raises(C.ControllerError, match="only by `launch`"):
        C.parse_overrides(["RUN=yes"])
    live = C.build_params(conf, {}, confirm=C.GPU_CONFIRM_PHRASE)
    pay = C.build_payload(live, conf)
    task = pay["body"]["tasks"][0]
    assert pay["mode"] == "submit" and task["existing_cluster_id"] == "0101-abc"
    assert task["notebook_task"]["base_parameters"]["RUN"] == "yes"
    assert all(isinstance(v, str) for v in task["notebook_task"]["base_parameters"].values())
    assert C.GPU_CONFIRM_PHRASE not in json.dumps(C.redacted(pay))
    job = C.build_payload(live, {**conf, "VINCENT_JOB_ID": "42"})
    assert job == {"mode": "run-now", "body": {"job_id": 42, "notebook_params": live}}


def test_launch_without_a_terminal_sends_nothing(tmp_path):
    env, log = _stub(tmp_path)
    r = _ctl(env, "launch", stdin=subprocess.PIPE)
    assert r.returncode == 1 and "interactive terminal" in r.stderr
    assert not log.exists()                                          # the CLI was never called
    r = _ctl(env, "plan", "STRESS_STEPS=2")
    assert r.returncode == 0 and "nothing was sent" in r.stdout and not log.exists()
    assert '"RUN": "no"' in r.stdout


def test_result_fetches_exit_json_and_prints_memory_numbers(tmp_path):
    G = 2 ** 30
    report = {"verdict": "FAIL", "notebook_build": "V7_MEMORY_STRESS_LRGRID",
              "stopped_reason": "1024-token stress test failed: OutOfMemoryError: CUDA out of memory.",
              "allocator": {"env_after": "expandable_segments:True", "applied_via": "environment"},
              "stages": {"memory_v7": {"allocator": {"after_prepare": {"segments": 9, "expandable_segments": 1}},
                                       "phases": [{"phase": "ready", "cuda": True, "allocated_bytes": 17 * G,
                                                   "reserved_bytes": 17 * G + 2 ** 20, "cached_unused_bytes": 2 ** 20,
                                                   "device_free_bytes": 4 * G,
                                                   "segments": {"largest_free_block_bytes": 2 ** 20}}]},
                         "activation_offload_equivalence": {"passed": True, "bitwise_equal": False,
                                                            "offload": {"relative_l2": 1e-6},
                                                            "control": {"relative_l2": 1e-6}}},
              "memory_failures": [{"stage": "train_step", "error": "OutOfMemoryError: CUDA out of memory.",
                                   "last_phase": "stress_optimizer_ready", "true_peak_reserved_bytes": 19 * G,
                                   "limit_bytes": int(19.854 * G), "file": "/Volumes/x/memory/memory_failure_1.json",
                                   "oom": {"tried_to_allocate_bytes": 250 * 2 ** 20,
                                           "reserved_unallocated_bytes": 2 ** 30},
                                   "memory": {"allocated_bytes": 18 * G, "reserved_bytes": 19 * G,
                                              "device_free_bytes": G // 2, "cached_unused_bytes": G}}],
              "quality_claim_allowed": False, "promotion_allowed": False}
    env, log = _stub(tmp_path, report)
    r = _ctl(env, "result", "77")
    assert r.returncode == 0, r.stderr
    out = r.stdout
    assert "FAILURE at train_step" in out and "tried to allocate 0.244 GiB" in out and "17.000 GiB" in out
    assert "expandable: 1" in out and "offload equivalence: passed=True" in out
    saved = tmp_path / "state" / "vincent" / "results" / "run_77.json"
    assert json.loads(saved.read_text())["verdict"] == "FAIL"
    calls = log.read_text().splitlines()
    assert calls[0].startswith("jobs get-run 77") and calls[1].startswith("jobs get-run-output 78")
    assert all("--profile phone" in c for c in calls)                    # the saved profile, nothing else


def test_summary_of_the_v6_record_and_wrapper_syntax():
    r = subprocess.run([sys.executable, str(CTL_PATH), "summary",
                        str(ROOT / "runs/gpu_smoke/quant_32b_a10_v6_stress_fail_20261209.json")],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and "recorded no stress measurement" in r.stdout
    assert subprocess.run(["bash", "-n", str(ROOT / "scripts/termux/vincent_v7.sh")]).returncode == 0
    src = CTL_PATH.read_text()
    assert src.count("input(") == 1 and "getpass" not in src                  # the only prompt is the GPU phrase
