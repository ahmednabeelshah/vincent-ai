"""Operator-owned hidden test suites run against a read-only snapshot of a candidate package tree.

Forge resistance. The verdict is computed only in the trusted host process. Hidden tests are
*probes*: top-level ``test_*`` functions that call into the candidate package and **return** a
JSON value. The operator's expected values live in ``expected.json`` next to the probes; that file
is read on the host, never mounted into the sandbox and never shown to the model. The sandboxed
runner only reports what each probe returned; the host compares it with the expected value.

Candidate code runs in the same sandboxed process as the runner, so it can rewrite the report,
patch builtins, exit early or print anything. None of that helps: a pass requires the host to
receive, for every expected test, a value equal to an expected value the sandbox never sees.
What remains is the inherent limit of black-box testing: a candidate that *guesses* or hard-codes
the expected outputs (probe sources are mounted read-only, so their inputs are visible to the
candidate) passes. Expected values must therefore be non-trivial: ``null`` and booleans are
rejected as guessable. ``assert``-style and ``unittest`` tests are not supported, because their
pass/fail would be self-reported by the candidate's process. The runner executes inside the same
prlimit/unshare/bwrap+seccomp isolation as the JSON contracts (shared launcher).
"""
from __future__ import annotations

import ast
import hashlib
import hmac
import json
import os
import re
import stat
import subprocess
import tempfile
from pathlib import Path, PurePosixPath
from typing import NamedTuple

from ..code_checks import (Check, _SANDBOX_SLOTS, _canonical, _sandbox_python, isolated_command,
                           share_with_sandbox)
from ..seccomp import filter_fd

MAX_TEST_FILES = 32
MAX_TEST_BYTES = 128 * 1024
MAX_TESTS = 256
MAX_TREE_FILES = 256
MAX_TREE_BYTES = 1024 * 1024
MAX_REPORT = 256 * 1024
EXPECTED = "expected.json"
_TEST_NAME = re.compile(r"test_[A-Za-z0-9_]+\.py|conftest_helpers\.py|[A-Za-z_][A-Za-z0-9_]*_fixture\.py")
_KIND = re.compile(r"[A-Za-z_][A-Za-z0-9_.]{0,63}")

# Untrusted once candidate code is imported: it only *reports* returned values.
RUNNER = """\
import importlib.util, json, os, resource, sys, traceback
resource.setrlimit(resource.RLIMIT_NPROC, (1, 1))
report = os.dup(1)
os.dup2(2, 1)
sys.stdout = sys.stderr
config = json.loads(open('/request.json', 'rb').read())
for root in reversed(config['roots']):
    sys.path.insert(0, '/pkg/' + root if root else '/pkg')
sys.path.append('/tests')
results, modules = {}, {}
for test_id in config['tests']:
    filename, function = test_id.split('::')
    try:
        if filename not in modules:
            spec = importlib.util.spec_from_file_location('hidden_' + filename[:-3], '/tests/' + filename)
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module
            modules[filename] = module
            spec.loader.exec_module(module)
        value = getattr(modules[filename], function)()
        results[test_id] = ['value', json.loads(json.dumps(value, allow_nan=False))]
    except BaseException as error:
        # Candidate-file line numbers only: never probe frames, messages or values.
        frames = [[f.filename[5:], f.lineno] for f in traceback.extract_tb(error.__traceback__)
                  if f.filename.startswith('/pkg/')][-3:]
        results[test_id] = ['error', type(error).__name__, frames]
os.write(report, json.dumps({'results': results}).encode())
"""


class TestSuite(NamedTuple):
    files: dict  # filename -> source (mounted read-only in the sandbox)
    digest: str
    expected: dict  # "file.py::test_name" -> expected JSON value (host only)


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
    expected = _load_expected(directory, files)
    digest = hashlib.sha256(_canonical([files, expected]).encode()).hexdigest()
    return TestSuite(files, digest, expected)


def _probes(source: str) -> list[str]:
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and any(
                isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name.startswith("test")
                for item in node.body):
            raise ValueError("Hidden tests must be top-level test_* probe functions, not classes")
    return [node.name for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name.startswith("test_")]


def _load_expected(directory: Path, files: dict) -> dict:
    """Expected probe results: one non-guessable JSON value per top-level ``test_*`` function."""
    path = directory / EXPECTED
    try:
        info = _regular(path)
    except FileNotFoundError:
        raise ValueError(f"Hidden test directory needs {EXPECTED} with operator expected values") from None
    if info.st_size > MAX_TEST_BYTES:
        raise ValueError("Hidden expected values exceed limits")
    expected = json.loads(path.read_bytes())
    if not isinstance(expected, dict):
        raise ValueError(f"{EXPECTED} must map 'file.py::test_name' to expected values")
    probes = {f"{name}::{function}" for name, source in files.items() if name.startswith("test_")
              for function in _probes(source)}
    if not probes or set(expected) != probes or len(probes) > MAX_TESTS:
        raise ValueError(f"{EXPECTED} must list exactly the test_* probe functions "
                         f"(missing {sorted(probes - set(expected))[:4]}, "
                         f"unknown {sorted(set(expected) - probes)[:4]})")
    for key, value in expected.items():
        _canonical(value)
        if value is None or isinstance(value, bool):
            raise ValueError(f"Expected value for {key} is guessable (null/boolean); return data instead")
    return expected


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
    raw = _execute(python, tree, roots, suite.files, sorted(suite.expected), timeout)
    if isinstance(raw, str):
        return Check("failed" if raw == "timeout" else "skipped",
                     "Hidden tests timed out" if raw == "timeout" else raw, suite.digest)
    return _verdict(raw, suite, tree)


def probe_values(tree: dict[str, str], roots: list[str], files: dict, tests: list[str],
                 seconds: float) -> dict | None:
    """Run probes against a TRUSTED operator tree (e.g. a reference implementation) and return
    ``test_id -> ["value", v] | ["error", kind, frames]``. Never use on candidate code: the report
    comes from the sandboxed process. ``None`` when isolation is unavailable or the run timed out."""
    python = _sandbox_python()
    if python is None or not _SANDBOX_SLOTS.acquire(blocking=False):
        return None
    try:
        raw = _execute(python, tree, roots, files, sorted(tests), max(0.1, min(30, seconds)))
    finally:
        _SANDBOX_SLOTS.release()
    if isinstance(raw, str) or len(raw) > MAX_REPORT:
        return None
    try:
        results = json.loads(raw)["results"]
    except (ValueError, KeyError, TypeError):
        return None
    return results if isinstance(results, dict) else None


def _execute(python: str, tree: dict[str, str], roots: list[str], files: dict, test_ids: list[str],
             timeout: float) -> bytes | str:
    with tempfile.TemporaryDirectory(prefix="vincent-pkg-") as directory:
        base = Path(directory)
        pkg, tests = base / "pkg", base / "tests"
        pkg.mkdir()
        tests.mkdir()
        for path, source in tree.items():
            target = pkg / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(source, encoding="utf-8")
        # Probe sources only: expected values never enter the sandbox's filesystem.
        for name, source in files.items():
            (tests / name).write_text(source, encoding="utf-8")
        (base / "request").write_text(json.dumps({"roots": roots, "tests": test_ids}),
                                      encoding="utf-8")
        (base / "runner").write_text(RUNNER, encoding="utf-8")
        share_with_sandbox(base)
        binds = [(pkg, "/pkg"), (tests, "/tests"), (base / "request", "/request.json"),
                 (base / "runner", "/runner.py")]
        try:
            with filter_fd() as seccomp, tempfile.TemporaryFile() as out, \
                    tempfile.TemporaryFile() as err:
                command = isolated_command(python, binds, "/runner.py", seccomp_fd=seccomp,
                                           cpu=4, nofile=64)
                subprocess.run(command, timeout=timeout, stdin=subprocess.DEVNULL, stdout=out,
                               stderr=err, env={}, cwd="/", pass_fds=(seccomp,))
                err.seek(0)
                if err.read(64).startswith((b"bwrap:", b"prlimit:", b"unshare:", b"setpriv:")):
                    return "Isolation unavailable"
                out.seek(0)
                return out.read(MAX_REPORT + 1)
        except OSError:
            return "Isolation unavailable"
        except subprocess.TimeoutExpired:
            return "timeout"


def _verdict(raw: bytes, suite: TestSuite, tree: dict | None = None) -> Check:
    """Trusted comparison. The sandbox's report is untrusted data; only expected values decide."""
    reported = {}
    if len(raw) <= MAX_REPORT:
        try:
            reported = json.loads(raw)["results"]
        except (ValueError, KeyError, TypeError, RecursionError):
            reported = {}
    if not isinstance(reported, dict):
        reported = {}
    failures, positions, frames = [], [], []
    for position, (test_id, expected) in enumerate(sorted(suite.expected.items())):
        entry = reported.get(test_id)
        if isinstance(entry, list) and len(entry) == 3 and entry[0] == "error":
            # Untrusted: keep only (path in the candidate tree, positive int line) pairs.
            for frame in entry[2] if isinstance(entry[2], list) else []:
                if (isinstance(frame, list) and len(frame) == 2 and tree is not None
                        and isinstance(frame[0], str) and frame[0] in tree
                        and type(frame[1]) is int and 0 < frame[1] < 10 ** 6 and frame not in frames):
                    frames.append(frame)
            entry = entry[:2]
        kind = "Missing"
        if isinstance(entry, list) and len(entry) == 2 and entry[0] == "value":
            try:
                if hmac.compare_digest(_canonical(entry[1]), _canonical(expected)):
                    continue
            except (ValueError, TypeError, RecursionError):
                pass
            kind = "WrongResult"
        elif isinstance(entry, list) and len(entry) == 2 and entry[0] == "error":
            kind = entry[1] if isinstance(entry[1], str) and _KIND.fullmatch(entry[1]) else "Error"
        failures.append(kind)
        positions.append(position)
    total = len(suite.expected)
    if not failures:
        return Check("passed", f"{total} hidden tests passed", suite.digest)
    kinds = sorted(set(failures))[:4]
    # Only counts and (candidate-reported) exception kinds reach the model; names stay hidden.
    diagnostic = {"failed": len(failures), "total": total, "failing_indices": positions[:16],
                  "exceptions": kinds, "frames": frames[:8]}
    return Check("failed", f"{len(failures)} of {total} hidden tests failed ({', '.join(kinds)})",
                 suite.digest, diagnostic)
