"""The sandbox isolates model written code and fails closed. Isolation tests need docker (present on GitHub runners)."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from vincent.security import container_jail as J

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "openset"))
import grade  # noqa: E402

DOCKER = shutil.which("docker") is not None and subprocess.run(["docker", "info"], capture_output=True).returncode == 0
needs_docker = pytest.mark.skipif(not DOCKER, reason="no docker daemon")


def test_no_docker_means_no_execution(tmp_path, monkeypatch):
    monkeypatch.setattr(J.shutil, "which", lambda name: None)
    monkeypatch.setattr(J, "_READY", set())
    monkeypatch.setattr(J.subprocess, "Popen", lambda *a, **k: pytest.fail("something was executed"))
    with pytest.raises(J.SandboxUnavailable):
        J.run(tmp_path, ["python", "-c", "print(1)"])


def test_the_container_is_locked_down(tmp_path):
    cmd = " ".join(J.command(tmp_path, ["python"], "n"))
    for flag in ("--network none", "--read-only", "--cap-drop ALL", "no-new-privileges", "--user 65534:65534", "--pids-limit 64", "--memory 1g"):
        assert flag in cmd
    assert f"{tmp_path}:/w:ro" in cmd and "--privileged" not in cmd and "docker.sock" not in cmd


@needs_docker
def test_network_host_files_writes_and_privileges_are_denied(tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("s3cret")
    work = tmp_path / "w"
    work.mkdir()
    (work / "p.py").write_text(
        "import os, socket\n"
        "out = {'uid': os.getuid(), 'secret': os.path.exists(%r), 'sock': os.path.exists('/var/run/docker.sock'), 'env': 'HOME_MARK' in os.environ}\n"
        "for k, f in (('net', lambda: socket.create_connection(('1.1.1.1', 80), 2)), ('write', lambda: open('/w/x', 'w')), ('root', lambda: open('/x', 'w'))):\n"
        "    try:\n        f(); out[k] = 'allowed'\n    except OSError:\n        out[k] = 'denied'\n"
        "import json; print(json.dumps(out))\n" % str(secret))
    r = J.run(work, ["python", "p.py"])
    assert r.ok, r.stderr
    assert json.loads(r.stdout) == {"uid": 65534, "secret": False, "sock": False, "env": False, "net": "denied", "write": "denied", "root": "denied"}


@needs_docker
def test_timeouts_and_output_floods_are_killed(tmp_path):
    assert J.run(tmp_path, ["python", "-c", "while True: pass"], timeout=3).returncode is None
    r = J.run(tmp_path, ["python", "-c", "while True: print('x' * 1000)"], timeout=30)
    assert r.returncode is None and len(r.stdout) <= J.OUTPUT_LIMIT
    left = subprocess.run(["docker", "ps", "-q", "--filter", "name=vjail-"], capture_output=True, text=True).stdout.strip()
    assert left == ""


def test_grader_accepts_only_one_verdict_for_its_own_reply(tmp_path):
    reply = tmp_path / "outputs" / "arm" / "he-0.r0.txt"
    reply.parent.mkdir(parents=True)
    reply.write_text("x")
    good = {"arm": "arm", "prompt_id": "he-0", "pass": True}
    for stdout, code, expected in ((json.dumps(good), 0, True), (json.dumps(good) + "\n" + json.dumps(good), 0, False),
                                   (json.dumps({**good, "prompt_id": "he-1"}), 0, False), (json.dumps(good), 1, False), ("junk", 0, False)):
        row = grade.grade_one(tmp_path, reply, runner=lambda *a, **k: J.JailResult(code, stdout, ""))
        assert row["pass"] is expected and row["prompt_id"] == "he-0"
