"""Operator-owned hidden test suites run against a read-only snapshot of a candidate package tree.

The suite lives outside the candidate's writable tree and outside the model prompt. It runs
inside the same prlimit/unshare/bwrap isolation as the JSON contracts (shared launcher), with a
small stdlib runner (plain ``test_*`` functions with ``assert`` and ``unittest.TestCase``), so no
third-party test framework has to be importable by the sandbox interpreter.

Limitation: the runner executes in the candidate's process. A per-run nonce delivered on stdin
before any candidate import binds the report to this run, but deliberately adversarial code that
introspects the runner could still forge a report; treat a pass as strong evidence, not proof.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import secrets
import stat
import subprocess
import tempfile
import time
from pathlib import Path, PurePosixPath
from typing import NamedTuple

from ..code_checks import Check, _SANDBOX_SLOTS, _sandbox_python, isolated_command, share_with_sandbox

MAX_TEST_FILES = 32
MAX_TEST_BYTES = 128 * 1024
MAX_TREE_FILES = 256
MAX_TREE_BYTES = 1024 * 1024
MAX_REPORT = 64 * 1024
_TEST_NAME = re.compile(r"test_[A-Za-z0-9_]+\.py|conftest_helpers\.py|[A-Za-z_][A-Za-z0-9_]*_fixture\.py")

RUNNER = """\
import importlib.util, inspect, json, os, resource, sys, traceback, unittest
resource.setrlimit(resource.RLIMIT_NPROC, (1, 1))
nonce = sys.stdin.readline().strip()
report_fd = os.dup(1)
os.dup2(2, 1)
sys.stdout = sys.stderr
config = json.loads(open('/request.json', 'rb').read())
for root in reversed(config['roots']):
    sys.path.insert(0, '/pkg/' + root if root else '/pkg')
sys.path.append('/tests')
results = []
def record(name, error):
    kind = error if isinstance(error, str) or error is None else type(error).__name__
    frames = []
    if isinstance(error, BaseException):
        # Line numbers inside candidate package files only; never hidden test frames or messages.
        frames = [[f.filename[5:], f.lineno] for f in traceback.extract_tb(error.__traceback__)
                  if f.filename.startswith('/pkg/')][-3:]
    results.append([name, 'passed' if kind is None else 'failed', kind, frames])
for filename in config['tests']:
    label = filename[:-3]
    try:
        spec = importlib.util.spec_from_file_location('hidden_' + label, '/tests/' + filename)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    except BaseException as error:
        record(label + ':<import>', error)
        continue
    for attr in sorted(vars(module)):
        obj = getattr(module, attr)
        if inspect.isfunction(obj) and attr.startswith('test') and obj.__module__ == module.__name__:
            try:
                obj()
            except BaseException as error:
                record(label + ':' + attr, error)
            else:
                record(label + ':' + attr, None)
        elif inspect.isclass(obj) and issubclass(obj, unittest.TestCase) and obj.__module__ == module.__name__:
            for case in unittest.defaultTestLoader.loadTestsFromTestCase(obj):
                outcome = unittest.TestResult()
                case.run(outcome)
                problems = outcome.errors + outcome.failures
                error = None
                if problems:
                    error = 'AssertionError' if outcome.failures else 'Error'
                record(label + ':' + case.id().rsplit('.', 2)[-2] + '.' + case.id().rsplit('.', 1)[-1], error)
os.write(report_fd, json.dumps({'nonce': nonce, 'results': results}).encode())
"""


class TestSuite(NamedTuple):
    files: dict  # filename -> source
    digest: str


def _regular(path: Path) -> os.stat_result:
    info = os.lstat(path)
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"Hidden test files must be regular files: {path.name}")
    return info


def load_test_suite(directory: Path, repository_root: Path) -> TestSuite:
    """Snapshot an operator test directory, which must be outside the candidate repository."""
    if directory.is_symlink():
        raise ValueError("Hidden test directory must not be a symlink")
    directory = directory.resolve(strict=True)
    root = repository_root.resolve()
    if directory == root or root in directory.parents or directory in root.parents:
        raise ValueError("Hidden test directory must be outside the candidate repository")
    files, total = {}, 0
    for entry in sorted(os.listdir(directory)):
        if entry.startswith(".") or entry == "__pycache__":
            continue
        if not _TEST_NAME.fullmatch(entry):
            continue
        info = _regular(directory / entry)
        total += info.st_size
        if len(files) >= MAX_TEST_FILES or total > MAX_TEST_BYTES:
            raise ValueError("Hidden test suite exceeds limits")
        source = (directory / entry).read_text(encoding="utf-8")
        ast.parse(source)
        files[entry] = source
    if not any(name.startswith("test_") for name in files):
        raise ValueError("Hidden test directory contains no test_*.py files")
    digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    return TestSuite(files, digest)


def run_hidden_tests(tree: dict[str, str], roots: list[str], suite: TestSuite, seconds: float) -> Check:
    """Run the hidden suite against ``tree`` (repo-relative path -> source). Feedback is summarized."""
    if len(tree) > MAX_TREE_FILES or sum(len(s.encode()) for s in tree.values()) > MAX_TREE_BYTES:
        return Check("skipped", "Package snapshot exceeds limits", suite.digest)
    for path, source in tree.items():
        name = PurePosixPath(path)
        if name.is_absolute() or ".." in name.parts or any(p.startswith(".") for p in name.parts):
            return Check("failed", "Invalid snapshot path", suite.digest)
        if path.endswith(".py"):
            try:
                ast.parse(source)
            except (SyntaxError, ValueError, RecursionError):
                return Check("failed", f"Invalid Python syntax in {path}", suite.digest)
    python = _sandbox_python()
    if python is None:
        return Check("skipped", "Isolation unavailable", suite.digest)
    if not _SANDBOX_SLOTS.acquire(blocking=False):
        return Check("skipped", "Sandbox capacity exhausted", suite.digest)
    try:
        return _run(python, tree, roots, suite, max(0.1, min(15, seconds)))
    finally:
        _SANDBOX_SLOTS.release()


def _run(python: str, tree: dict[str, str], roots: list[str], suite: TestSuite, timeout: float) -> Check:
    with tempfile.TemporaryDirectory(prefix="vincent-pkg-") as directory:
        base = Path(directory)
        pkg, tests = base / "pkg", base / "tests"
        pkg.mkdir()
        tests.mkdir()
        for path, source in tree.items():
            target = pkg / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(source, encoding="utf-8")
        for name, source in suite.files.items():
            (tests / name).write_text(source, encoding="utf-8")
        (base / "request").write_text(json.dumps({
            "roots": roots, "tests": sorted(n for n in suite.files if n.startswith("test_"))}), encoding="utf-8")
        (base / "runner").write_text(RUNNER, encoding="utf-8")
        share_with_sandbox(base)
        command = isolated_command(python, [
            (pkg, "/pkg"), (tests, "/tests"), (base / "request", "/request.json"),
            (base / "runner", "/runner.py")], "/runner.py", cpu=4, nofile=64)
        nonce = secrets.token_hex(16)
        try:
            with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
                run = subprocess.run(command, timeout=timeout, input=(nonce + "\n").encode(),
                                     stdout=out, stderr=err, env={}, cwd="/")
                err.seek(0)
                if err.read(64).startswith((b"bwrap:", b"prlimit:", b"unshare:", b"setpriv:")):
                    return Check("skipped", "Isolation unavailable", suite.digest)
                out.seek(0)
                raw = out.read(MAX_REPORT + 1)
        except OSError:
            return Check("skipped", "Isolation unavailable", suite.digest)
        except subprocess.TimeoutExpired:
            return Check("failed", "Hidden tests timed out", suite.digest)
    if run.returncode or len(raw) > MAX_REPORT:
        return Check("failed", "Hidden test run crashed", suite.digest)
    try:
        report = json.loads(raw)
        results = report["results"]
        if report["nonce"] != nonce or not isinstance(results, list):
            raise ValueError
        failed = [r for r in results if r[1] != "passed"]
    except (ValueError, KeyError, TypeError, IndexError):
        return Check("failed", "Hidden test report invalid", suite.digest)
    if not results:
        return Check("failed", "Hidden suite collected no tests", suite.digest)
    if not failed:
        return Check("passed", f"{len(results)} hidden tests passed", suite.digest)
    kinds = sorted({str(r[2]) for r in failed})[:4]
    # Only counts, ordinal indices, exception types and candidate line numbers reach the
    # model; test names, sources, messages and expected values stay hidden.
    return Check("failed", f"{len(failed)} of {len(results)} hidden tests failed ({', '.join(kinds)})",
                 suite.digest, _diagnostic(results, tree))


def _diagnostic(results: list, tree: dict[str, str]) -> dict:
    failing, kinds, frames = [], set(), []
    for index, row in enumerate(results):
        if not isinstance(row, list) or len(row) < 3 or row[1] == "passed":
            continue
        failing.append(index)
        if isinstance(row[2], str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,63}", row[2]):
            kinds.add(row[2])
        for frame in (row[3] if len(row) > 3 and isinstance(row[3], list) else [])[:3]:
            if (isinstance(frame, list) and len(frame) == 2 and frame[0] in tree
                    and type(frame[1]) is int and 0 < frame[1] < 10 ** 6 and frame not in frames):
                frames.append(frame)
    return {"failed": len(failing), "total": len(results), "failing_indices": failing[:16],
            "exceptions": sorted(kinds)[:4], "frames": frames[:8]}
