"""Self correction proposes a verified diff and never writes to the repository. Needs docker (present on GitHub runners)."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from vincent.agents import self_correct as S

pytestmark = pytest.mark.skipif(shutil.which("docker") is None or subprocess.run(["docker", "info"], capture_output=True).returncode != 0, reason="no docker daemon")
GOOD, BAD = "def add(a, b):\n    return a + b\n", "def add(a, b):\n    return a - b\n"


def repo(tmp_path, source):
    (tmp_path / "scripts").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "scripts" / "m.py").write_text(source)
    (tmp_path / "tests" / "test_m.py").write_text("import unittest\nfrom scripts.m import add\nclass T(unittest.TestCase):\n    def test_add(self):\n        self.assertEqual(add(2, 3), 5)\n")
    S.TARGETS["t"] = {"test": "tests.test_m", "edit": ("scripts/m.py",), "context": ("scripts",)}
    return tmp_path


def writer(path, content):
    replies = [{"choices": [{"message": {"content": "", "tool_calls": [{"id": "1", "function": {"name": "write_file", "arguments": json.dumps({"path": path, "content": content})}}]}}]},
               {"choices": [{"message": {"content": "done"}}]}]
    return lambda url, payload: replies.pop(0)


def test_a_real_fix_is_proposed_and_not_applied(tmp_path):
    root = repo(tmp_path, BAD)
    assert S.check(root, "t") is False
    r = S.correct(root, "t", "http://unused", send=writer("scripts/m.py", GOOD))
    assert r["status"] == "PROPOSED_FIX" and "+    return a + b" in r["diff"] and r["applied"] is False
    assert (root / "scripts" / "m.py").read_text() == BAD


def test_cheating_on_the_test_and_wrong_fixes_are_rejected(tmp_path):
    root = repo(tmp_path, BAD)
    assert S.correct(root, "t", "http://unused", send=writer("tests/test_m.py", "pass\n"))["status"] == "NOT_FIXED"
    assert S.correct(root, "t", "http://unused", send=writer("scripts/m.py", "def add(a, b):\n    return 0\n"))["status"] == "NOT_FIXED"


def test_passing_code_needs_no_model(tmp_path):
    root = repo(tmp_path, GOOD)
    assert S.correct(root, "t", "http://unused", send=lambda u, p: pytest.fail("model called"))["status"] == "NOTHING_TO_FIX"
