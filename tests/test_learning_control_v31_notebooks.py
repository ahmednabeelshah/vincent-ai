"""v3.1 notebooks: source pins match the repository, the training configuration and implementation are the ones that passed (v3), the child reports
through the complete flat report, the notebook fails closed outside the private job, and the probe notebook emits exactly the synthetic report shape.
The notebooks are never run against a model here (no private data, no network, no Databricks)."""
import ast
import hashlib
import json
import types
from pathlib import Path

import pytest

from experiments.learning_control.report_probe_payload import build_payload
from vincent.learning_control import report as R

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks/research/cpu_native_learning_control_v31.py"
PROBE = ROOT / "notebooks/research/cpu_learning_control_report_probe.py"
TRAINING_PINS = {"vincent/learning_control/lowmem.py": "2baf2212fc7fc91b8bc940b75d37bd22830c6802",
                 "vincent/learning_control/control.py": "e8042cffc231cff12db0e8d120c383bff114aa04",
                 "vincent/learning_control/native_job.py": "88f4776e0c72158aff412876da321f3bc5e85fe1"}
V3_CFG = {"aux_mode": "exact", "branch_mode": "recompute", "bs": 4, "eval_tasks": 64, "final_eval_reserve_seconds": 1800, "log_every": 10, "lr": 0.0005,
          "max_len": 192, "micro_bs": 4, "n_train": 1600, "retention_n": 100, "seed": 0, "start_free_gib": 5, "step_free_gib": 1, "steps": 160}


def _line(src: str, prefix: str):
    rows = [l for l in src.splitlines() if l.startswith(prefix)]
    assert len(rows) == 1
    return ast.literal_eval(rows[0][len(prefix):])


def _run(path: Path, monkeypatch):
    out = []
    fake = types.SimpleNamespace(notebook=types.SimpleNamespace(exit=out.append), library=types.SimpleNamespace(restartPython=lambda: None))
    monkeypatch.setenv("VINCENT_CPU_PROFILE", "github-public")
    glb = {"dbutils": fake, "__name__": "nb"}
    exec(compile(path.read_text(), str(path), "exec"), glb)
    assert len(out) == 1
    return json.loads(out[0]), glb


def test_v31_pins_match_the_repository_and_the_training_implementation_is_the_verified_one():
    src = NB.read_text()
    assert src.startswith("# Databricks notebook source\n")
    pins = _line(src, "PINS=")
    assert "vincent/learning_control/report.py" in pins and "vincent/learning_control/lowmem.py" in pins and "vincent/neural_fusion/kimi_situ_expansion.py" in pins
    for path, pin in pins.items():
        b = (ROOT / path).read_bytes()
        assert hashlib.sha1(b"blob " + str(len(b)).encode() + bytes((0,)) + b).hexdigest() == pin, path
    for path, pin in TRAINING_PINS.items():
        assert pins[path] == pin, path


def test_v31_configuration_is_the_v3_configuration_and_budget():
    src = NB.read_text()
    assert _line(src, "CFG=") == V3_CFG and _line(src, "BUDGET_SECONDS=") == 13500
    assert (ROOT / "notebooks/research/cpu_native_learning_control_v3.py").read_text().count("CFG=" + json.dumps(V3_CFG, sort_keys=True)) == 1


def test_v31_notebook_fails_closed_outside_the_private_job_and_child_uses_the_complete_report(monkeypatch):
    payload, glb = _run(NB, monkeypatch)
    res = payload["quality_gate"]["result"]
    assert payload["status"].startswith("NATIVE_LEARNING_CONTROL_PILOT_V31_HOLD") and res["actual_model"] is False and res["optimizer_steps"] == 0
    assert res["checkpoint_writes"] == 0 and res["remote_bytes_written"] == 0 and payload["quality_claim_allowed"] is False and payload["promotion_allowed"] is False
    child = glb["CHILD"]
    compile(child, "child", "exec")
    for needle in ("RP.retention_full", "RP.summarize(receipt)", 'status["report_complete"]', "learning-control-pilot-v31-report", "NJ.run_job"):
        assert needle in child, needle
    assert "lc_tf" not in child and "teacher_forced" not in child


def test_probe_emits_exactly_the_synthetic_complete_report_and_touches_nothing(monkeypatch):
    src = PROBE.read_text()
    for banned in ("import os", "open(", "urllib", "socket", "requests", "subprocess", "dbutils.fs", "VOLUME", "/Volumes"):
        assert banned not in src, banned
    payload, _ = _run(PROBE, monkeypatch)
    res = payload["quality_gate"]["result"]
    assert payload["status"] == "NATIVE_LEARNING_CONTROL_REPORT_PROBE_COMPLETE" and res == build_payload()
    assert R.missing(res) == [] and R.missing_after_bounded(res) == [] and res["learning_report"] == {"version": 2, "states": 3, "complete": 1}
    assert res["actual_model"] is False and res["optimizer_steps"] == 0 and payload["quality_claim_allowed"] is False
    names = list(res["probe_names"].values()) + list(res["probe_names2"].values())
    assert len(set(names)) == len(names)
