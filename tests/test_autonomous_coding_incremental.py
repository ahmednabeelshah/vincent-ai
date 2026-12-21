from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from vincent.autonomous_coding.budgeted_ollama import MODEL, bounded_payload
from vincent.autonomous_coding.engine import CodingConfig, CodingError
from vincent.autonomous_coding.incremental import EditStage, IncrementalCodingEngine, capsule, digest, splice


def test_capsule_preserves_every_non_target_byte_and_signature():
    src = "import os\n\n\ndef first(x: int) -> int:\n    return x\n\n\ndef second():\n    return 2\n"
    stage = EditStage("first","mod.py","first","fix","first",("_helper",))
    assert capsule(src,stage) == "def first(x: int) -> int:\n    return x\n"
    edit = "def _helper(x):\n    return x + 1\n\ndef first(x: int) -> int:\n    return _helper(x)\n"
    result = splice(src,stage,edit)
    assert result.startswith("import os\n\n\n")
    assert result.endswith("\n\ndef second():\n    return 2\n")
    with pytest.raises(CodingError, match="signature"):
        splice(src,stage,edit.replace("x: int", "y: int"))
    with pytest.raises(CodingError, match="unapproved"):
        splice(src,stage,"import socket\n"+edit)


def test_local_generation_payload_has_real_cpu_and_token_limits():
    raw = {"model":MODEL,"messages":[{"role":"user","content":"sample"}],
           "options":{"num_ctx":32768,"num_predict":-1,"num_gpu":99}}
    data = bounded_payload(raw)
    assert data["options"] == {"num_ctx":4096,"num_predict":600,"num_gpu":0,"temperature":0}
    assert data["messages"] == raw["messages"]
    with pytest.raises(ValueError):
        bounded_payload({"model":"other"})
    with pytest.raises(ValueError):
        bounded_payload({"model":MODEL,"prompt":"x"*25000})


def test_verified_stage_checkpoint_resumes_without_repeating_editor(tmp_path, monkeypatch):
    from vincent.autonomous_coding import incremental
    repo=tmp_path/"repo"
    repo.mkdir()
    monkeypatch.setenv("XDG_DATA_HOME",str(tmp_path/"data"))
    def git(*args):
        return subprocess.run(("git", *args), cwd=repo, check=True, capture_output=True, text=True)
    git("init","-b","research")
    git("config","user.name","test")
    git("config","user.email","test@example.com")
    (repo/"ops.py").write_text("def alpha():\n    return 0\n\n\ndef beta():\n    return 0\n")
    git("add","ops.py")
    git("commit","-m","fixture")
    regression=tmp_path/"test_external.py"
    regression.write_text("import ops\n\ndef test_alpha():\n    assert ops.alpha()==1\n\ndef test_beta():\n    assert ops.beta()==2\n")
    stages=(EditStage("alpha","ops.py","alpha","fix alpha","alpha"),EditStage("beta","ops.py","beta","fix beta","beta"))
    state=tmp_path/"coding-state.json"
    cfg=CodingConfig(model="ollama_chat/"+MODEL,editable_files=("ops.py",),
                     total_timeout_seconds=180,per_model_timeout_seconds=60,max_repair_cycles=0,
                     test_command=(sys.executable,"-m","pytest","-q",str(regression)))
    calls=[]
    def fake(config,stage,*args):
        calls.append(stage.name)
        return "def alpha():\n    return 1\n" if stage.name=="alpha" else "def beta():\n    return 3\n"
    monkeypatch.setattr(incremental,"_edit_capsule",fake)
    engine=IncrementalCodingEngine(cfg)
    first=engine.run(repo,"real staged fixture",stages,regression,state)
    assert not first.ok
    saved=json.loads(state.read_text())
    assert saved["completed"]==["alpha"]
    patch=(tmp_path/"coding-checkpoint.patch").read_bytes()
    assert digest(patch)==saved["checkpoint_sha256"]
    assert b"+    return 1" in patch and b"+    return 3" not in patch
    assert calls==["alpha","beta"]
    # Refuse unrequested duplicate launch without corrupting accepted state.
    refused=engine.run(repo,"real staged fixture",stages,regression,state)
    assert not refused.ok and json.loads(state.read_text())==saved
    def repair(config,stage,*args):
        calls.append(stage.name)
        assert stage.name=="beta"
        return "def beta():\n    return 2\n"
    monkeypatch.setattr(incremental,"_edit_capsule",repair)
    resumed=engine.run(repo,"real staged fixture",stages,regression,state,resume=True)
    assert resumed.ok, resumed.error
    assert resumed.commit and resumed.changed_files==["ops.py"]
    assert calls==["alpha","beta","beta"]
    assert json.loads(state.read_text())["status"]=="verified"
    assert subprocess.check_output(["git","show","HEAD:ops.py"],cwd=resumed.worktree,text=True)=="def alpha():\n    return 1\n\n\ndef beta():\n    return 2\n"
