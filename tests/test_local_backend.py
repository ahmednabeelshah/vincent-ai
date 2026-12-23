import pytest

from vincent.serve.local_backend import LocalCoderBackend
from vincent.serve.registry import ModelRegistry


def test_registry_builds_the_local_backend():
    spec = {"models": {"vincent-local": {"default": "v1", "versions": {"v1": {"backend": "local", "served_model": "openset-llm"}}}}}
    _, backend, _ = ModelRegistry(spec).get("vincent-local")
    assert isinstance(backend, LocalCoderBackend) and backend.base == "http://127.0.0.1:8080/v1" and backend.key == ""


def test_remote_hosts_are_refused():
    with pytest.raises(ValueError):
        LocalCoderBackend("https://api.example.com/v1")


def test_solve_runs_the_agent(tmp_path):
    (tmp_path / "test.py").write_text("assert True\n")
    r = LocalCoderBackend().solve("noop", tmp_path, send=lambda u, p: {"choices": [{"message": {"content": "done"}}]})
    assert r == {"steps": 1, "tool_calls": 0, "completion_tokens": 0}
