"""Read only bank contribution notebook: source pins match the repository, the training implementation pins are the verified ones, the notebook fails closed
outside the private job, the child imports no trainer or optimizer and reports through the flat bank report. Never run against a model here."""
import ast
import hashlib
import json
import types
from pathlib import Path

import pytest

NB = Path(__file__).resolve().parents[1] / "notebooks/research/cpu_native_bank_contribution_v1.py"
ROOT = NB.parents[2]
if not NB.exists():
    pytest.skip("notebook is added in its own commit", allow_module_level=True)
TRAINING_PINS = {"vincent/learning_control/lowmem.py": "2baf2212fc7fc91b8bc940b75d37bd22830c6802",
                 "vincent/learning_control/control.py": "e8042cffc231cff12db0e8d120c383bff114aa04",
                 "vincent/learning_control/native_job.py": "88f4776e0c72158aff412876da321f3bc5e85fe1"}


def _line(src, prefix):
    rows = [l for l in src.splitlines() if l.startswith(prefix)]
    assert len(rows) == 1
    return ast.literal_eval(rows[0][len(prefix):])


def _run(monkeypatch):
    out = []
    fake = types.SimpleNamespace(notebook=types.SimpleNamespace(exit=out.append), library=types.SimpleNamespace(restartPython=lambda: None))
    monkeypatch.setenv("VINCENT_CPU_PROFILE", "github-public")
    glb = {"dbutils": fake, "__name__": "nb"}
    exec(compile(NB.read_text(), str(NB), "exec"), glb)
    assert len(out) == 1
    return json.loads(out[0]), glb


def test_pins_match_the_repository_and_include_the_unchanged_training_files_and_the_bank_job():
    src = NB.read_text()
    assert src.startswith("# Databricks notebook source\n")
    pins = _line(src, "PINS=")
    assert "vincent/learning_control/bank_job.py" in pins and "vincent/neural_fusion/expanded_fusion.py" in pins
    for path, pin in pins.items():
        b = (ROOT / path).read_bytes()
        assert hashlib.sha1(b"blob " + str(len(b)).encode() + bytes((0,)) + b).hexdigest() == pin, path
    for path, pin in TRAINING_PINS.items():
        assert pins[path] == pin, path


def test_configuration_is_small_read_only_and_has_a_budget():
    src = NB.read_text()
    cfg = _line(src, "CFG=")
    assert cfg == {"eval_bs": 8, "eval_tasks": 16, "max_len": 192, "retention_n": 32, "rotations": [0, 1], "seed": 0, "start_free_gib": 5, "step_free_gib": 1}
    assert _line(src, "BUDGET_SECONDS=") == 7200
    assert not any(k in cfg for k in ("steps", "lr", "n_train", "choice_aux", "micro_bs"))


def test_fails_closed_outside_the_private_job_and_the_child_never_trains(monkeypatch):
    payload, glb = _run(monkeypatch)
    res = payload["quality_gate"]["result"]
    assert payload["status"].startswith("NATIVE_BANK_CONTRIBUTION_READONLY_V1_HOLD") and res["actual_model"] is False and res["optimizer_steps"] == 0
    assert res["checkpoint_writes"] == 0 and res["remote_bytes_written"] == 0 and payload["quality_claim_allowed"] is False and payload["promotion_allowed"] is False
    child = glb["CHILD"]
    compile(child, "child", "exec")
    for needle in ("BJ.run_bank_job", "BJ.summarize_banks", 'status["report_complete"]', "native-bank-contribution-readonly-v1", 'status["optimizer_steps"]=0',
                   "parent_unchanged", "inventory(VOLUME)==before"):
        assert needle in child, needle
    for banned in ("ControlTrainer", "LowMemTrainer", "NJ.run_job", "NJ.", "torch.optim", "optimizer.", ".step(", "backward", "choice_aux", "AdamW", "torch.save", "write_bytes", "shutil", "dbutils.fs"):
        assert banned not in child, banned
    assert "restore_expanded_checkpoint(VOLUME/PARENT)" in child        # read only restore of the immutable parent
