"""A checkout's own git config must never make the editors run host programs."""
import subprocess
from pathlib import Path

import pytest

from vincent.agents.repository import _can_stage, _git
from vincent.repo_context import build_index
from vincent.safe_git import UnsafeRepository


def _repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    run = lambda *a: subprocess.run(["git", "-C", str(root), *a], check=True, capture_output=True)
    run("init", "-q")
    (root / "a.py").write_text("x = 1\n")
    (root / ".gitattributes").write_text("*.py filter=evil\n")
    run("add", "a.py", ".gitattributes")
    run("-c", "user.email=a@b", "-c", "user.name=a", "commit", "-qm", "init")
    return root


@pytest.mark.parametrize("key,value", [
    ("core.fsmonitor", "touch {marker}; false"),
    ("filter.evil.clean", "touch {marker}; cat"),
    ("core.sshCommand", "touch {marker}"),
    ("include.path", "{other}"),
])
def test_repository_config_cannot_execute(tmp_path, key, value):
    root = _repo(tmp_path)
    marker = tmp_path / "PWNED"
    other = tmp_path / "other.cfg"
    other.write_text(f"[core]\n\tfsmonitor = touch {marker}; false\n")
    subprocess.run(["git", "-C", str(root), "config", key, value.format(marker=marker, other=other)],
                   check=True)
    assert _can_stage(root, "0" * 40, "a.py", "x = 1\n") is False
    with pytest.raises(UnsafeRepository):
        _git(root, "status", "--porcelain")
    with pytest.raises(UnsafeRepository):
        build_index(root, "HEAD", ["a.py"])
    assert not marker.exists()


def test_plain_repository_still_works(tmp_path):
    root = _repo(tmp_path)
    commit = _git(root, "rev-parse", "HEAD").decode().strip()
    assert _can_stage(root, commit, "a.py", "x = 1\n") is True
