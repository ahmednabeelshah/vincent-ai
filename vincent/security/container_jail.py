"""Fail-closed container sandbox for model written code.

Every run is a fresh container with no network, a read-only root, no capabilities, an unprivileged user and process, memory and CPU limits. The
code sees only a copy of the given directory, read-only, plus a small private /tmp. There is no host execution fallback: if a container cannot be
started the call raises SandboxUnavailable and nothing runs."""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional, Sequence

IMAGE = "python@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14"      # python:3.12-slim
OUTPUT_LIMIT = 64_000                                   # bytes kept per stream (the tail)
OUTPUT_KILL = 4_000_000                                 # a program that prints more than this is killed


class SandboxUnavailable(RuntimeError):
    pass


@dataclass
class JailResult:
    returncode: Optional[int]                           # None: timed out or killed for output
    stdout: str
    stderr: str

    @property
    def ok(self) -> bool:
        return self.returncode == 0


def command(src: Path, argv: Sequence[str], name: str, *, mounts: Mapping[str, str] = {}, memory: str = "1g", image: str = IMAGE) -> list:
    cmd = ["docker", "run", "--rm", "--name", name, "--network", "none", "--read-only", "--cap-drop", "ALL",
           "--security-opt", "no-new-privileges", "--user", "65534:65534", "--pids-limit", "64", "--memory", memory, "--memory-swap", memory,
           "--cpus", "1", "--ipc", "none", "--log-driver", "none", "--tmpfs", "/tmp:rw,size=64m", "-v", f"{src}:/w:ro", "-w", "/w"]
    for host, inside in mounts.items():
        cmd += ["-v", f"{host}:{inside}:ro"]
    return cmd + [image, *argv]


def _copy(workdir: Path, dst: Path) -> None:
    """World readable copy for the unprivileged user; symlinks stay symlinks, so they can only point inside the container."""
    shutil.copytree(workdir, dst, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", ".git"), dirs_exist_ok=True)
    for root, dirs, files in os.walk(dst):
        os.chmod(root, 0o755)
        for f in files:
            p = os.path.join(root, f)
            if not os.path.islink(p):
                os.chmod(p, 0o644)


_READY: set = set()


def ensure(image: str = IMAGE) -> None:
    """Daemon reachable and image present, checked outside the program's time limit."""
    if image in _READY:
        return
    if shutil.which("docker") is None:
        raise SandboxUnavailable("docker is not installed")
    for cmd, limit in ((["docker", "image", "inspect", image], 30), (["docker", "pull", "-q", image], 600)):
        try:
            if subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, timeout=limit).returncode == 0:
                _READY.add(image)
                return
        except subprocess.TimeoutExpired:
            break
    raise SandboxUnavailable("docker daemon or sandbox image unavailable")


def run(workdir: Path, argv: Sequence[str], *, timeout: float = 20.0, mounts: Mapping[str, str] = {}, memory: str = "1g") -> JailResult:
    ensure()
    with tempfile.TemporaryDirectory(prefix="vjail-") as tmp:
        src = Path(tmp) / "w"
        _copy(Path(workdir), src)
        name = "vjail-" + uuid.uuid4().hex
        proc = subprocess.Popen(command(src, argv, name, mounts=mounts, memory=memory), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE)
        tails, total, flooded = [bytearray(), bytearray()], [0], threading.Event()

        def drain(stream, tail):                        # never blocks on anything but the pipe, so docker kill can finish
            for chunk in iter(lambda: stream.read1(65536), b""):
                tail += chunk
                del tail[:-OUTPUT_LIMIT]
                total[0] += len(chunk)
                if total[0] > OUTPUT_KILL:
                    flooded.set()

        readers = [threading.Thread(target=drain, args=(s, t), daemon=True) for s, t in zip((proc.stdout, proc.stderr), tails)]
        for r in readers:
            r.start()
        deadline = time.monotonic() + timeout
        while proc.poll() is None and not flooded.is_set() and time.monotonic() < deadline:
            flooded.wait(0.05)
        timed_out = proc.poll() is None and not flooded.is_set()
        if proc.poll() is None:
            _kill(name, proc)
        for r in readers:
            r.join(10)
        out, err = (bytes(t).decode("utf-8", "replace") for t in tails)
        if proc.returncode == 125 and not timed_out and not flooded.is_set():          # docker itself failed: nothing ran
            raise SandboxUnavailable(err.strip()[-300:] or "docker run failed")
        return JailResult(None if timed_out or flooded.is_set() else proc.returncode, out, err)


def _kill(name: str, proc: subprocess.Popen) -> None:
    subprocess.run(["docker", "kill", name], stdin=subprocess.DEVNULL, capture_output=True, timeout=30)
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
