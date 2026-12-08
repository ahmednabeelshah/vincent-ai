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
import sys
import tempfile
import time
from pathlib import Path
from threading import BoundedSemaphore
from typing import NamedTuple

from .seccomp import exec_lock_prelude, filter_fd
from .verifiers import extract_code

MAX_BYTES = 65536
MAX_CASES = 16
_SANDBOX_SLOTS = BoundedSemaphore(2)
# stderr prefixes of launcher / stage-2 seccomp failures: isolation unavailable, never a verdict.
ISOLATION_ERRORS = (b"bwrap:", b"prlimit:", b"unshare:", b"setpriv:", b"seccomp-stage2:")
WORKER = """\
import json, os, resource, sys, traceback
from pathlib import Path

resource.setrlimit(resource.RLIMIT_NPROC, (1, 1))
sys.stderr.write('VINCENT_WORKER_READY\\n')
sys.stderr.flush()
sys.stdout = sys.stderr
serialize, decode, read, close, write_fd = json.dumps, json.JSONDecoder().decode, os.read, os.close, os.write
write = sys.__stdout__.write
sys.path.insert(0, '/modules')
namespace = {'__name__': 'candidate'}
extract_tb, exit = traceback.extract_tb, os._exit


def diagnose(kind, error):
    # Only the exception type and line numbers inside candidate files leave the sandbox:
    # never messages, values, or frames from the worker itself.
    frames = [[f.filename, f.lineno] for f in extract_tb(error.__traceback__)
              if f.filename == 'candidate.py' or f.filename.startswith('/modules/')]
    write(serialize({'vincent_diagnostic': {'failure': kind, 'exception': type(error).__name__,
                                            'frames': frames[-4:]}}))
    sys.__stdout__.flush()
    exit(3)


try:
    exec(compile(Path('/candidate.py').read_bytes(), 'candidate.py', 'exec'), namespace)
    # The hidden input exists in this process only from here on: the host writes it to stdin only
    # after this marker (i.e. after the candidate module is loaded); it is never in a file, argv or
    # the environment.
    write_fd(2, b'\\nVINCENT_INPUT_READY\\n')
    chunks = []
    while True:
        chunk = read(0, 65536)
        if not chunk:
            break
        chunks.append(chunk)
    close(0)
    entry, case = decode(b''.join(chunks).decode())
    del chunks
    args, kwargs = case['args'], case.get('kwargs', {})
    if 'operations' in case:
        clock = [0]
        if case.get('clock'):
            kwargs['clock'] = lambda: clock[0]
        instance = namespace[entry](*args, **kwargs)
        result = []
        for operation in case['operations']:
            clock[0] = operation.get('at', clock[0])
            method = getattr(instance, operation['method'])
            result.append(method(*operation.get('args', []), **operation.get('kwargs', {})))
    else:
        result = namespace[entry](*args, **kwargs)
except BaseException as error:
    diagnose('exception', error)
try:
    output = serialize(result, allow_nan=False)
except BaseException as error:
    diagnose('invalid_result', error)
write(output)
"""


class Check(NamedTuple):
    status: str
    detail: str
    suite: str | None = None
    # Structured, non-leaking failure facts for debugging loops (see agents/debugging.py):
    # case index and operator category, failure kind, exception type, candidate line numbers.
    # Never expected values, inputs, exception messages, or hidden test text.
    diagnostic: dict | None = None


_CATEGORY = re.compile(r"[a-z][a-z0-9_]{0,23}")
_DIAG_FILE = re.compile(r"candidate\.py|/modules/[A-Za-z_][A-Za-z0-9_]*\.py")


def _valid_case(case: dict) -> bool:
    if "category" in case and not (isinstance(case["category"], str)
                                   and _CATEGORY.fullmatch(case["category"])):
        return False
    if not isinstance(case["args"], list) or not isinstance(case.get("kwargs", {}), dict):
        return False
    operations = case.get("operations")
    if operations is None:
        return "operations" not in case and "clock" not in case
    if not isinstance(operations, list) or not 1 <= len(operations) <= 64:
        return False
    if type(case.get("clock", False)) is not bool:
        return False
    elapsed = 0
    for operation in operations:
        method = operation["method"]
        if not isinstance(method, str) or not method.isidentifier() or method.startswith("_"):
            return False
        if not isinstance(operation.get("args", []), list) or not isinstance(operation.get("kwargs", {}), dict):
            return False
        when = operation.get("at", elapsed)
        if type(when) is not int or not elapsed <= when <= 10 ** 12:
            return False
        elapsed = when
    return isinstance(case["expected"], list) and len(case["expected"]) == len(operations)


def _case_input(case: dict) -> dict:
    payload = {"args": case["args"], "kwargs": case.get("kwargs", {})}
    if "operations" in case:
        payload["clock"] = case.get("clock", False)
        payload["operations"] = []
        elapsed = 0
        for operation in case["operations"]:
            elapsed = operation.get("at", elapsed)
            payload["operations"].append({"method": operation["method"], "at": elapsed,
                                          "args": operation.get("args", []),
                                          "kwargs": operation.get("kwargs", {})})
    return payload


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
        if any(not _valid_case(case) for case in cases):
            return None
        requests = [_canonical(_case_input(case)) for case in cases]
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


def _sandbox_python() -> str | None:
    """Real path of the system interpreter, which must live under the read-only /usr bind.

    Distributions often make /usr/bin/python3 a symlink through /etc/alternatives, which
    is not mounted in the sandbox. Resolve it on the host; refuse anything outside /usr.
    """
    real = os.path.realpath("/usr/bin/python3")
    return real if real.startswith("/usr/") and os.access(real, os.X_OK) else None


def _drop_root() -> list[str]:
    # The kernel exempts host root from RLIMIT_NPROC even inside a user namespace,
    # so the worker's fork limit would be void. Run the sandbox as an unprivileged
    # host user (callers make the inputs readable with share_with_sandbox).
    if os.geteuid() == 0:
        return ["/usr/bin/setpriv", "--reuid=65534", "--regid=65534", "--clear-groups", "--"]
    return []


def share_with_sandbox(root: Path) -> None:
    """Make a private temp tree readable by the unprivileged sandbox user (root hosts only).

    Only sandbox inputs may live under root: never expected values or secrets.
    """
    if os.geteuid() != 0:
        return
    for item in Path(root).rglob("*"):
        item.chmod(0o755 if item.is_dir() else 0o644)
    Path(root).chmod(0o711)


def isolated_command(python: str, binds: list, script: str, *, seccomp_fd: int,
                     address_space: int = 268435456, cpu: int = 2, fsize: int = 65536,
                     nofile: int = 32) -> list[str]:
    """Launcher shared by all trusted checks: read-only binds, no network, no inherited state.

    ``seccomp_fd`` must come from ``vincent.seccomp.filter_fd()`` (and be passed to the child with
    ``pass_fds``); Bubblewrap installs that syscall filter on the interpreter. There is no way to
    build a command without it.

    Binds only system runtime files plus the given (host path, sandbox path) pairs.
    No application tree, home, devices, proc or inherited environment.
    """
    mounts = []
    for host, target in binds:
        mounts += ["--ro-bind", str(host), target]
    return [
        "/usr/bin/prlimit", f"--as={address_space}", f"--cpu={cpu}", f"--fsize={fsize}",
        f"--nofile={nofile}", "--core=0", "--", *_drop_root(),
        # Create the private network namespace before Bubblewrap starts. Loopback
        # stays down, and Bubblewrap retains this isolated namespace.
        "/usr/bin/unshare", "--user", "--map-root-user", "--net", "--",
        "/usr/bin/bwrap", "--unshare-all", "--unshare-user", "--share-net", "--disable-userns",
        "--cap-drop", "ALL", "--die-with-parent", "--clearenv", "--seccomp", str(int(seccomp_fd)), "--ro-bind", "/usr", "/usr",
        "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
        *mounts, "--remount-ro", "/", "--chdir", "/", python, "-IBS", script,
    ]


def _sanitize_diagnostic(raw: bytes) -> dict:
    """Validate a worker diagnostic; candidate code could have forged it, so keep only safe shapes."""
    try:
        data = json.loads(raw)["vincent_diagnostic"]
        failure, exception = data["failure"], data["exception"]
        frames = [[str(f), int(n)] for f, n in data["frames"]][:4]
        if (failure not in ("exception", "invalid_result") or not isinstance(exception, str)
                or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,63}", exception)
                or any(not _DIAG_FILE.fullmatch(f) or not 0 < n < 10 ** 6 for f, n in frames)):
            raise ValueError
    except (ValueError, KeyError, TypeError, RecursionError):
        # Exit code 3 is reserved for the worker's own diagnostic; a malformed one means the candidate wrote it.
        return {"failure": "forged_diagnostic"}
    return {"failure": failure, "exception": exception,
            "frames": [[f.removeprefix("/modules/"), n] for f, n in frames]}


def _run_case(code: str, entry: str, case: dict, timeout: float, *,
              modules: dict[str, str] | None = None) -> tuple[str, str, dict]:
    status, detail, diagnostic, value = _execute_case(code, entry, case, timeout, modules=modules)
    if status != "ran":
        return status, detail, diagnostic
    if hmac.compare_digest(value, _canonical(case["expected"])):
        return "passed", "", {}
    return "failed", "Result differs from the independent expected value", {"failure": "wrong_result"}


def run_value(code: str, entry: str, case: dict, timeout: float, *,
              modules: dict[str, str] | None = None) -> tuple[str, str | None]:
    """Run one case input in the sandbox and return ("ok", canonical JSON result) or (status, None).

    Used to compute expected values from an operator REFERENCE implementation (differential
    testing); candidates are still checked host-side by ``check_source``."""
    if not _SANDBOX_SLOTS.acquire(timeout=30):
        return "skipped", None
    try:
        status, _detail, _diagnostic, value = _execute_case(code, entry, case, timeout, modules=modules)
    finally:
        _SANDBOX_SLOTS.release()
    return ("ok" if status == "ran" else status), value


_INPUT_READY = b"\nVINCENT_INPUT_READY\n"


def _run_with_late_input(command: list, request: bytes, timeout: float, out, seccomp: int):
    """Start the sandbox, wait until the worker reports (on stderr) that the candidate module is loaded, and only then
    write the hidden input to its stdin. Returns (CompletedProcess, first MAX_BYTES of stderr).
    Raises subprocess.TimeoutExpired (after killing the sandbox) when ``timeout`` elapses."""
    import threading

    deadline = time.monotonic() + timeout
    proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=out, stderr=subprocess.PIPE, env={}, cwd="/",
                            pass_fds=(seccomp,))
    captured, ready = bytearray(), threading.Event()

    def drain():
        while True:
            chunk = proc.stderr.read1(65536)
            if not chunk:
                break
            if len(captured) < MAX_BYTES + len(_INPUT_READY):
                captured.extend(chunk)
                if _INPUT_READY in captured:
                    ready.set()
        ready.set()                                   # process gone: stop waiting

    reader = threading.Thread(target=drain, daemon=True)
    reader.start()
    try:
        ready.wait(max(0.0, deadline - time.monotonic()))
        if not ready.is_set():
            raise subprocess.TimeoutExpired(command, timeout)
        def feed():                                   # a thread, so a worker that never reads cannot block us
            try:
                proc.stdin.write(request)
            except (OSError, ValueError):
                pass
            finally:
                try:
                    proc.stdin.close()
                except (OSError, ValueError):
                    pass
        threading.Thread(target=feed, daemon=True).start()
        proc.wait(max(0.01, deadline - time.monotonic()))
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
        reader.join(1)
        raise
    reader.join(1)
    proc.stderr.close()
    diagnostics = bytes(captured[:MAX_BYTES])
    return subprocess.CompletedProcess(command, proc.returncode), diagnostics


def _execute_case(code: str, entry: str, case: dict, timeout: float, *,
                  modules: dict[str, str] | None = None) -> tuple[str, str, dict, str | None]:
    """Run one call in the sandbox. Returns (status, detail, diagnostic, canonical JSON result);
    status is "ran" when a JSON result was produced, else "failed"/"skipped"."""
    python = _sandbox_python()
    if python is None:
        return "skipped", "Isolation unavailable", {}, None
    with tempfile.TemporaryDirectory(prefix="vincent-case-") as directory:
        root = Path(directory)
        (root / "candidate").write_text(code, encoding="utf-8")
        # The hidden input never touches the sandbox filesystem: it goes over stdin (see WORKER).
        request = _canonical([entry, _case_input(case)]).encode()
        (root / "worker").write_text(exec_lock_prelude() + WORKER, encoding="utf-8")
        if modules:
            directory = root / "modules"
            directory.mkdir()
            for name, source in modules.items():
                (directory / name).write_text(source, encoding="utf-8")
        share_with_sandbox(root)
        binds = [(root / "candidate", "/candidate.py"), (root / "worker", "/worker.py")]
        if modules:
            binds.append((directory, "/modules"))
        try:
            with filter_fd() as seccomp, tempfile.TemporaryFile() as out:
                command = isolated_command(python, binds, "/worker.py", seccomp_fd=seccomp)
                run, diagnostics = _run_with_late_input(command, request, timeout, out, seccomp)
                if diagnostics.startswith(ISOLATION_ERRORS):
                    return "skipped", "Isolation unavailable", {}, None
                out.seek(0)
                if run.returncode == 3:
                    return "failed", "Candidate execution failed", _sanitize_diagnostic(out.read(4096)), None
                if run.returncode:
                    diagnostic = {"failure": "crash"}
                    # Killed by a signal (rlimit CPU/file size, OOM kill, ...): negative directly, 128+N via
                    # bwrap. Advisory only (the candidate can choose its own exit code); never used for gating.
                    if run.returncode < 0 or 128 < run.returncode < 160:
                        diagnostic["signal"] = -run.returncode if run.returncode < 0 else run.returncode - 128
                    return "failed", "Candidate execution failed", diagnostic, None
                value = _canonical(json.loads(out.read(MAX_BYTES)))
        except OSError:
            return "skipped", "Isolation unavailable", {}, None
        except subprocess.TimeoutExpired:
            return "failed", "Execution timed out", {"failure": "timeout"}, None
        except (ValueError, RecursionError):
            return "failed", "Candidate did not return a JSON result", {"failure": "invalid_result"}, None
    return "ran", "", {}, value


def check_reply(reply: str, contract: tuple | None, seconds: float) -> Check:
    if contract is None:
        return Check("skipped", "No independent test contract")
    _, _, suite = contract
    fences = re.findall(r"^\s*```[^\n]*$", reply, re.MULTILINE)
    if len(reply.encode()) > MAX_BYTES or (fences and len(fences) != 2):
        return Check("skipped", "Expected one Python implementation within the size limit", suite)
    return check_source(extract_code(reply), contract, seconds)


def check_source(code: str, contract: tuple, seconds: float, *,
                 modules: dict[str, str] | None = None) -> Check:
    """Verify source bytes directly when the caller already has a source artifact."""
    entry, cases, suite = contract
    if modules is not None:
        # Only operator-selected, flat Python modules are supported. Never mount
        # the checkout, test suite, credentials or arbitrary filesystem paths.
        if (not isinstance(modules, dict) or not 1 <= len(modules) <= 8
                or any(not isinstance(name, str)
                       or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*\.py", name)
                       or name[:-3] in sys.stdlib_module_names
                       or not isinstance(source, str)
                       for name, source in modules.items())):
            return Check("failed", "Invalid isolated module set", suite)
        modules = dict(modules)
        if sum(len(source.encode()) for source in modules.values()) + len(code.encode()) > MAX_BYTES:
            return Check("skipped", "Combined source exceeds the size limit", suite)
        try:
            for source in modules.values():
                ast.parse(source)
        except (SyntaxError, ValueError, RecursionError):
            return Check("failed", "Candidate module has invalid Python syntax", suite)
    if len(code.encode()) > MAX_BYTES:
        return Check("skipped", "Source exceeds the size limit", suite)
    try:
        ast.parse(code)
    except (SyntaxError, ValueError, RecursionError):
        return Check("failed", "Candidate has invalid Python syntax", suite)
    if not _SANDBOX_SLOTS.acquire(blocking=False):
        return Check("skipped", "Sandbox capacity exhausted", suite)
    try:
        if modules is None:
            return _check_cases(code, entry, cases, suite, seconds)
        return _check_cases(code, entry, cases, suite, seconds, modules=modules)
    finally:
        _SANDBOX_SLOTS.release()


def run_outputs(code: str, entry: str, inputs: list, seconds: float = 2.0) -> list:
    """Run ``code`` on caller-generated inputs (no expected values) and return one canonical outcome
    string per input: the JSON result, ``"!timeout"``, ``"!error"`` or ``"!skipped"``. Used to rank
    candidate programs by behaviour on independently generated inputs; no verdict is implied."""
    try:
        ast.parse(code)
    except (SyntaxError, ValueError, RecursionError):
        return ["!error"] * len(inputs)
    if len(code.encode()) > MAX_BYTES:
        return ["!skipped"] * len(inputs)
    out = []
    with _SANDBOX_SLOTS:
        for args in inputs:
            status, _, diagnostic, value = _execute_case(code, entry, {"args": list(args)}, seconds)
            if status == "ran":
                out.append(value)
            elif status == "skipped":
                out.append("!skipped")
            else:
                out.append("!timeout" if diagnostic.get("failure") == "timeout" else "!error")
    return out


def _check_cases(code: str, entry: str, cases: list, suite: str, seconds: float, *,
                 modules: dict[str, str] | None = None) -> Check:
    deadline = time.monotonic() + min(10, seconds)
    for index, case in enumerate(cases):
        remaining = deadline - time.monotonic()
        if remaining < 0.1:
            return Check("skipped", "Execution budget exhausted", suite)
        if modules is None:
            status, detail, diagnostic = _run_case(code, entry, case, min(2, remaining))
        else:
            status, detail, diagnostic = _run_case(code, entry, case, min(2, remaining), modules=modules)
        if status != "passed":
            if status == "failed":
                diagnostic = {"case_index": index, "cases": len(cases),
                              "category": case.get("category"), **diagnostic}
                return Check(status, detail, suite, diagnostic)
            return Check(status, detail, suite)
    return Check("passed", f"{len(cases)} independent cases passed", suite)
