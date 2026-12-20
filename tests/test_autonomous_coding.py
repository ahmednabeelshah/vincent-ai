from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from vincent.autonomous_coding.engine import CodingError, _safe_paths, _validate_editable_files, _safe_env
from vincent.autonomous_coding.memory import ProjectMemory


def test_project_memory_persists_only_outcome_metadata(tmp_path):
    db = tmp_path / "memory.sqlite3"
    mem = ProjectMemory(db)
    mem.record("fix parser", "vincent/agent/fix-parser", "abc123", ["src/parser.py"], True, "tests passed")
    assert "fix parser" in ProjectMemory(db).recent_context()
    with sqlite3.connect(db) as conn:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(runs)")}
    assert "prompt" not in columns
    assert "secret" not in columns


def test_memory_is_bounded_to_recent_500_records(tmp_path):
    mem = ProjectMemory(tmp_path / "memory.sqlite3")
    for i in range(505):
        mem.record(f"task {i}", "branch", None, [], False, "failed")
    with sqlite3.connect(mem.path) as conn:
        count = conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
    assert count == 500


def test_protected_native_and_qwen_paths_are_rejected(tmp_path):
    (tmp_path / "experiments" / "qwen480").mkdir(parents=True)
    with pytest.raises(CodingError, match="Protected"):
        _safe_paths(tmp_path, ["experiments/qwen480/agent.py"], False)
    with pytest.raises(CodingError, match="Protected"):
        _safe_paths(tmp_path, ["vincent/training/trainer.py"], False)


def test_existing_tests_are_immutable_by_default(tmp_path):
    (tmp_path / ".git").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_core.py").write_text("def test_ok(): pass")
    import subprocess
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "test"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=tmp_path, check=True)
    subprocess.run(["git", "add", "tests/test_core.py"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-m", "fixture"], cwd=tmp_path, check=True, capture_output=True)
    with pytest.raises(CodingError, match="Existing test file"):
        _safe_paths(tmp_path, ["tests/test_core.py"], False)
    _safe_paths(tmp_path, ["tests/test_core.py"], True)


def test_path_traversal_and_symlink_changes_are_rejected(tmp_path):
    with pytest.raises(CodingError, match="Unsafe"):
        _safe_paths(tmp_path, ["../escape.py"], False)
    target = tmp_path / "link"
    target.symlink_to(tmp_path)
    with pytest.raises(CodingError, match="Symlink"):
        _safe_paths(tmp_path, ["link"], False)


def test_editable_file_targets_are_confined_and_protected(tmp_path):
    assert _validate_editable_files(tmp_path, ["src/module.py"]) == ["src/module.py"]
    with pytest.raises(CodingError, match="Unsafe"):
        _validate_editable_files(tmp_path, ["../outside.py"])
    with pytest.raises(CodingError, match="Protected"):
        _validate_editable_files(tmp_path, ["experiments/qwen480/stage.py"])
    with pytest.raises(CodingError, match="Protected"):
        _validate_editable_files(tmp_path, ["vincent/memory/store.py"])


def test_model_process_environment_excludes_github_credentials(tmp_path, monkeypatch):
    monkeypatch.setenv("GH_TOKEN", "must-not-leak")
    monkeypatch.setenv("GITHUB_TOKEN", "must-not-leak-either")
    env = _safe_env(tmp_path, "http://127.0.0.1:11434")
    assert "GH_TOKEN" not in env
    assert "GITHUB_TOKEN" not in env
    assert env["OLLAMA_API_BASE"] == "http://127.0.0.1:11434"
    assert env["AIDER_ANALYTICS_DISABLE"] == "1"


def test_persistent_memory_redacts_credentials(tmp_path):
    mem = ProjectMemory(tmp_path / "memory.sqlite3")
    secret = "ghp_" + "a" * 30
    mem.record(f"configure api_key={secret}", "branch", None, ["src/client.py"], False,
               f"failed with password={secret}")
    context = mem.recent_context()
    assert secret not in context
    assert "[REDACTED]" in context
