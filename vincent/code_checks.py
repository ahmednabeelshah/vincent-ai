"""Run server-owned Python function contracts against the exact code returned to clients.

The expected answers and other cases stay outside the candidate's filesystem and process.
"""
from __future__ import annotations

import ast
import hashlib
import hmac
import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path
from threading import BoundedSemaphore
from typing import NamedTuple

from .verifiers import extract_code

MAX_BYTES = 65536
MAX_CASES = 16
_SANDBOX_SLOTS = BoundedSemaphore(2)
WORKER = """\
import json, resource, sys
from pathlib import Path

resource.setrlimit(resource.RLIMIT_NPROC, (1, 1))
sys.stderr.write('VINCENT_WORKER_READY\\n')
sys.stderr.flush()
sys.stdout = sys.stderr
entry, args, kwargs = json.loads(Path('/request.json').read_bytes())
serialize = json.dumps
write = sys.__stdout__.write
namespace = {'__name__': 'candidate'}
exec(compile(Path('/candidate.py').read_bytes(), 'candidate.py', 'exec'), namespace)
write(serialize(namespace[entry](*args, **kwargs), allow_nan=False))
"""


class Check(NamedTuple):
    status: str
    detail: str
    suite: str | None = None


def load_contract(question: str) -> tuple | None:
    """Look up a contract by SHA-256 of the exact UTF-8 request. Only operators supply oracles."""
    path = os.environ.get("VINCENT_CODE_CONTRACTS")
    if not path or len(question) > MAX_BYTES:
        return None
    key = hashlib.sha256(question.encode()).hexdigest()
    try:
        with open(path, "rb") as stream:
            data = stream.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            return None
        contract = json.loads(data).get(key)
        if not contract:
            return None
        entry, cases = contract["entry_point"], contract["cases"]
        if not isinstance(entry, str) or not entry.isidentifier() or not 2 <= len(cases) <= MAX_CASES:
            return None
        if any(not isinstance(c["args"], list) or not isinstance(c.get("kwargs", {}), dict)
               for c in cases):
            return None
        requests = [_canonical([c["args"], c.get("kwargs", {})]) for c in cases]
        if len(set(requests)) != len(cases):
            return None
        for c in cases:
            _canonical(c["expected"])
        digest = hashlib.sha256(_canonical([key, contract]).encode()).hexdigest()
        return entry, cases, digest
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError):
        return None


def _canonical(value) -> str:
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def _run_case(code: str, entry: str, case: dict, timeout: float) -> tuple[str, str]:
    with tempfile.TemporaryDirectory(prefix="vincent-case-") as directory:
        root = Path(directory)
        (root / "candidate").write_text(code, encoding="utf-8")
        (root / "request").write_text(_canonical([entry, case["args"], case.get("kwargs", {})]),
                                      encoding="utf-8")
        (root / "worker").write_text(WORKER, encoding="utf-8")
        # Bind only system runtime files. No application tree, home, devices, proc or inherited environment.
        command = [
            "/usr/bin/prlimit", "--as=268435456", "--cpu=2", "--fsize=65536", "--nofile=32",
            "--core=0", "--", "/usr/bin/bwrap", "--unshare-all", "--disable-userns",
            "--die-with-parent", "--clearenv", "--ro-bind", "/usr", "/usr",
            "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
            "--ro-bind", str(root / "candidate"), "/candidate.py",
            "--ro-bind", str(root / "request"), "/request.json",
            "--ro-bind", str(root / "worker"), "/worker.py", "--remount-ro", "/",
            "--chdir", "/", "/usr/bin/python3", "-IBS", "/worker.py",
        ]
        try:
            with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
                run = subprocess.run(command, timeout=timeout, stdin=subprocess.DEVNULL,
                                     stdout=out, stderr=err, env={}, cwd="/")
                err.seek(0)
                diagnostics = err.read(MAX_BYTES)
                if diagnostics.startswith((b"bwrap:", b"prlimit:")):
                    return "skipped", "Isolation unavailable"
                if run.returncode:
                    return "failed", "Candidate execution failed"
                out.seek(0)
                value = _canonical(json.loads(out.read(MAX_BYTES)))
        except OSError:
            return "skipped", "Isolation unavailable"
        except subprocess.TimeoutExpired:
            return "failed", "Execution timed out"
        except (ValueError, RecursionError):
            return "failed", "Candidate did not return a JSON result"
    if hmac.compare_digest(value, _canonical(case["expected"])):
        return "passed", ""
    return "failed", "Result differs from the independent expected value"


def check_reply(reply: str, contract: tuple | None, seconds: float) -> Check:
    if contract is None:
        return Check("skipped", "No independent test contract")
    entry, cases, suite = contract
    fences = re.findall(r"^\s*```[^\n]*$", reply, re.MULTILINE)
    if len(reply.encode()) > MAX_BYTES or (fences and len(fences) != 2):
        return Check("skipped", "Expected one Python implementation within the size limit", suite)
    return check_source(extract_code(reply), contract, seconds)


def check_source(code: str, contract: tuple, seconds: float) -> Check:
    """Verify source bytes directly when the caller already has a source artifact."""
    entry, cases, suite = contract
    if len(code.encode()) > MAX_BYTES:
        return Check("skipped", "Source exceeds the size limit", suite)
    try:
        ast.parse(code)
    except (SyntaxError, ValueError, RecursionError):
        return Check("failed", "Candidate has invalid Python syntax", suite)
    if not _SANDBOX_SLOTS.acquire(blocking=False):
        return Check("skipped", "Sandbox capacity exhausted", suite)
    try:
        return _check_cases(code, entry, cases, suite, seconds)
    finally:
        _SANDBOX_SLOTS.release()


def _check_cases(code: str, entry: str, cases: list, suite: str, seconds: float) -> Check:
    deadline = time.monotonic() + min(10, seconds)
    for case in cases:
        remaining = deadline - time.monotonic()
        if remaining < 0.1:
            return Check("skipped", "Execution budget exhausted", suite)
        status, detail = _run_case(code, entry, case, min(2, remaining))
        if status != "passed":
            return Check(status, detail, suite)
    return Check("passed", f"{len(cases)} independent cases passed", suite)
