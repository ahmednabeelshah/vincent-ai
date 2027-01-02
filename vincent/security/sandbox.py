"""Hardened code-execution sandbox and reward-hack-resistant code verifier.

Threat model: the code under test is produced by a policy being optimised against the verifier (RLVR), so it is an
*adaptive adversary* whose goal is reward (a pass verdict) or side effects (exfiltration, killing the trainer).

Layers (each best-effort; `isolation_report()` says which ones are active on this host):
  * fresh interpreter `-I`, scrubbed env, own session/process group, rlimits (CPU, address space, file size, nproc, fds);
  * when running as root: every sandboxed process gets a *fresh random uid/gid* (so it cannot signal or ptrace the trainer,
    read root-only files such as /proc/<trainer>/environ, or touch the other sandbox process), and cleanup kills *every*
    process of that uid (`kill -9 -1` executed as that uid) - this also reaps double-forked / setsid'd stragglers;
  * a private network namespace (`unshare(CLONE_NEWNET)`: only a down loopback, no route out);
  * output caps (a solution that prints gigabytes cannot exhaust the verifier's memory) and a hard wall-clock deadline;
  * **split-process verification**: the solution runs in process A as a call server, the tests run in process B, which
    talks to A over pipes using *literal-only* serialisation (`repr` -> `ast.literal_eval`). A never sees the tests, the
    expected values or the attestation nonce. B prints `{"nonce": ..., "passed": p, "total": t}`; the verdict requires the
    random 128-bit nonce delivered on B's stdin, so `sys.exit(0)`, `os._exit(0)`, `atexit`/`excepthook` tricks, killing
    processes or printing "OK" cannot forge a pass;
  * differential equality probe: `assert lhs == rhs` is rewritten to `__veq__(lhs, rhs)` which also checks that the
    value does NOT equal a perturbed expected value / a fresh `object()` - defeats "AlwaysEqual" objects.

When the tests need a non-function solution object (a class, a global) or non-literal arguments, B falls back to
*in-process* mode (solution exec'd inside B, still nonce-attested, probes on). In-process mode is weaker: an adaptive
attacker could locate the nonce by frame/gc introspection, so solutions using introspection/ctypes constructs are
rejected in that mode (`vincent.security.reward_hacking`).
Residual risks (documented in docs/research/ws_security.md): no filesystem namespace (world-readable files are readable),
no cgroup memory/pids accounting when not root, Python-level only.
"""
from __future__ import annotations

import ast
import ctypes
import json
import os
import resource
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

CLONE_NEWNET = 0x40000000
_LIBC = ctypes.CDLL(None, use_errno=True)
_IS_ROOT = hasattr(os, "geteuid") and os.geteuid() == 0


@dataclass
class SandboxPolicy:
    timeout: float = 5.0
    mem_mb: int = 512
    fsize_mb: int = 1
    nproc: int = 32
    nofile: int = 64
    max_output: int = 1 << 20          # bytes captured per stream before the run is killed
    isolate_network: bool = True
    drop_privileges: bool = True        # only possible when the verifier runs as root


@dataclass
class RunResult:
    returncode: Optional[int]
    stdout: str
    stderr: str
    timed_out: bool = False
    output_limited: bool = False
    meta: Dict[str, Any] = field(default_factory=dict)


def _fresh_uid() -> int:
    return 2_000_000 + secrets.randbelow(1_000_000_000)


def _preexec(policy: SandboxPolicy, uid: Optional[int]):
    cpu = max(1, int(policy.timeout) + 1)

    def fn():
        os.setsid()
        resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
        resource.setrlimit(resource.RLIMIT_AS, (policy.mem_mb << 20, policy.mem_mb << 20))
        resource.setrlimit(resource.RLIMIT_FSIZE, (policy.fsize_mb << 20, policy.fsize_mb << 20))
        resource.setrlimit(resource.RLIMIT_NOFILE, (policy.nofile, policy.nofile))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        if policy.isolate_network:
            _LIBC.unshare(CLONE_NEWNET)            # best effort; isolation_report() tells whether it works here
        if uid is not None:
            os.setgroups([])
            os.setgid(uid)
            os.setuid(uid)
        resource.setrlimit(resource.RLIMIT_NPROC, (policy.nproc, policy.nproc))
    return fn


_ISO_CACHE: Optional[Dict[str, bool]] = None


def isolation_report() -> Dict[str, bool]:
    """Probe (once) which isolation layers are effective on this host."""
    global _ISO_CACHE
    if _ISO_CACHE is None:
        # inside a fresh netns loopback is down: connecting to 127.0.0.1 fails with ENETUNREACH (101) instead of ECONNREFUSED
        probe = "import socket\ns=socket.socket()\ntry:\n s.connect(('127.0.0.1',9));print(0)\nexcept OSError as e:\n print(e.errno)"
        r = subprocess.run([sys.executable, "-I", "-c", probe], capture_output=True, text=True, timeout=10,
                           preexec_fn=_preexec(SandboxPolicy(), None), env=_env("/tmp"))
        _ISO_CACHE = {"network_namespace": r.stdout.strip() == "101", "per_run_uid": _IS_ROOT,
                      "uid_cleanup": _IS_ROOT, "rlimits": True, "filesystem_namespace": False}
    return dict(_ISO_CACHE)


def _env(home: str) -> Dict[str, str]:
    return {"PATH": "/usr/bin:/bin", "PYTHONHASHSEED": "0", "HOME": home, "OMP_NUM_THREADS": "1",
            "PYTHONDONTWRITEBYTECODE": "1", "LANG": "C.UTF-8"}


def _kill_uid(uid: Optional[int]) -> None:
    """Kill every process owned by the throw-away uid (runs `kill -9 -1` AS that uid, so it cannot hit anything else)."""
    if uid is None or uid < 1000:
        return
    try:
        subprocess.run(["/bin/kill", "-KILL", "-1"], user=uid, group=uid, extra_groups=[], capture_output=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        pass


def _killpg(p: subprocess.Popen) -> None:
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


class _Capped(threading.Thread):
    """Drain a pipe into a bounded buffer; set `over` (and call on_over) once the cap is exceeded."""

    def __init__(self, stream, cap: int, on_over):
        super().__init__(daemon=True)
        self.stream, self.cap, self.on_over, self.buf, self.over = stream, cap, on_over, bytearray(), False

    def run(self):
        try:
            while True:
                b = self.stream.read1(65536) if hasattr(self.stream, "read1") else self.stream.read(65536)
                if not b:
                    break
                if len(self.buf) + len(b) > self.cap:
                    self.buf += b[: self.cap - len(self.buf)]
                    self.over = True
                    self.on_over()
                    break
                self.buf += b
        except (OSError, ValueError):
            pass

    def text(self) -> str:
        return self.buf.decode("utf-8", "replace")


def _mkdir(uid: Optional[int]) -> str:
    d = tempfile.mkdtemp(prefix="vsbx_")
    if uid is not None:
        os.chown(d, uid, uid)
    os.chmod(d, 0o700)
    return d


def _write(path: str, text: str, uid: Optional[int]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    if uid is not None:
        os.chown(path, uid, uid)


def run_isolated(code: str, policy: SandboxPolicy = SandboxPolicy(), stdin: str = "") -> RunResult:
    """Run one Python program under every available isolation layer. Exit status is reported but carries no
    attestation: callers that need a trustworthy verdict must use a nonce protocol (see `secure_verify_code`)."""
    uid = _fresh_uid() if (_IS_ROOT and policy.drop_privileges) else None
    d = _mkdir(uid)
    try:
        _write(os.path.join(d, "main.py"), code, uid)
        p = subprocess.Popen([sys.executable, "-I", "main.py"], cwd=d, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, env=_env(d), preexec_fn=_preexec(policy, uid))
        return _finish([p], p, stdin, policy, uid_list=[uid])
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _finish(all_procs: List[subprocess.Popen], main: subprocess.Popen, stdin: str, policy: SandboxPolicy,
            uid_list: Sequence[Optional[int]]) -> RunResult:
    def kill_all():
        for q in all_procs:
            _killpg(q)
    out, err = _Capped(main.stdout, policy.max_output, kill_all), _Capped(main.stderr, policy.max_output, kill_all)
    out.start(), err.start()
    try:
        if stdin:
            main.stdin.write(stdin.encode())
        main.stdin.close()
    except (BrokenPipeError, OSError):
        pass
    timed_out = False
    try:
        main.wait(timeout=policy.timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
    kill_all()                                   # reap the process groups (stragglers, the solution server)
    for u in uid_list:
        _kill_uid(u)                             # ... and anything that escaped its group via setsid/double fork
    for q in all_procs:
        try:
            q.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
    out.join(2), err.join(2)
    for q in all_procs:
        for s in (q.stdout, q.stderr):
            if s:
                s.close()
    return RunResult(None if timed_out else main.returncode, out.text(), err.text(), timed_out, out.over or err.over,
                     {"uids": [u for u in uid_list if u is not None]})


# ----------------------------------------------------------------------------- split-process code verification
_SERVER = r'''
import ast, json, os, sys
_req = os.fdopen(os.dup(0), "r", encoding="utf-8")
_resp = os.fdopen(os.dup(1), "w", encoding="utf-8")
_null = os.open(os.devnull, os.O_RDWR)
os.dup2(_null, 0); os.dup2(_null, 1)
sys.stdin = open(os.devnull); sys.stdout = open(os.devnull, "w")
ns = {"__name__": "__solution__"}
load_err = None
try:
    with open("solution.py", encoding="utf-8") as fh:
        exec(compile(fh.read(), "solution.py", "exec"), ns)
except BaseException as e:
    load_err = type(e).__name__
while True:
    line = _req.readline()
    if not line:
        break
    try:
        r = json.loads(line)
        if load_err:
            out = {"ok": False, "exc": "LoadError:" + load_err}
        else:
            fn = ns.get(r["fn"])
            args, kwargs = ast.literal_eval(r["args"]), ast.literal_eval(r["kwargs"])
            val = fn(*args, **kwargs)
            out = {"ok": True, "repr": repr(val), "args": repr(args), "kwargs": repr(kwargs)}
    except BaseException as e:
        out = {"ok": False, "exc": type(e).__name__}
    try:
        _resp.write(json.dumps(out) + "\n"); _resp.flush()
    except BaseException:
        break
'''

_TESTER = r'''
import ast, json, os, sys
_cfg = json.loads(sys.stdin.read())
_NONCE = _cfg.pop("nonce")
_OUT = os.dup(1)
MAXLINE = 1 << 20
SAFE = (int, float, complex, str, bytes, bool, type(None), list, tuple, dict, set, frozenset)
class _Unsupported(Exception):
    pass
def _report(**kw):
    os.write(_OUT, ("\n" + json.dumps(dict(kw, nonce=_NONCE)) + "\n").encode())
def _lit(s):
    try:
        return ast.literal_eval(s)
    except Exception:
        if s in ("nan", "inf", "-inf"):
            return float(s)
        raise _Unsupported("non-literal value")
def _sync(orig, new):
    for o, n in zip(orig, new):
        if type(o) is list and type(n) is list: o[:] = n
        elif type(o) is dict and type(n) is dict: o.clear(); o.update(n)
        elif type(o) is set and type(n) is set: o.clear(); o.update(n)
def _proxy(name):
    def call(*a, **k):
        ra, rk = repr(a), repr(k)
        try:
            if ast.literal_eval(ra) != a or ast.literal_eval(rk) != k:
                raise ValueError
        except Exception:
            raise _Unsupported("non-literal argument")
        _REQ.write(json.dumps({"fn": name, "args": ra, "kwargs": rk}) + "\n"); _REQ.flush()
        line = _RESP.readline(MAXLINE)
        if not line:
            raise RuntimeError("solution process died")
        r = json.loads(line)
        if not r["ok"]:
            raise RuntimeError("solution raised " + r["exc"])
        val = _lit(r["repr"])
        _sync(a, _lit(r["args"])); _sync(k.values(), _lit(r["kwargs"]).values())
        return val
    call.__name__ = name
    return call
def _perturb(x):
    t = type(x)
    if t is bool: return [not x]
    if t in (int, float): return [x + 1, x - 0.5]
    if t is str: return [x + "\x00"]
    if t is bytes: return [x + b"\x00"]
    if t in (list, tuple): return [x + t([object()])]
    if t is dict: return [dict(x, **{"\x00": object()})]
    if t in (set, frozenset): return [t(x) | {object()}]
    if x is None: return [0]
    return []
def __veq__(a, b):
    res = a == b
    if res is True and not (type(a) in SAFE and type(b) in SAFE):
        for probe in [object()] + _perturb(b) + _perturb(a):
            if (a == probe) is True and (b == probe) is not True:
                raise AssertionError("equality probe failed: value compares equal to a perturbed expected value")
            if (b == probe) is True and (a == probe) is not True:
                raise AssertionError("equality probe failed: value compares equal to a perturbed expected value")
    return res
class _EqRewrite(ast.NodeTransformer):
    def visit_Assert(self, node):
        self.generic_visit(node)
        t = node.test
        if isinstance(t, ast.Compare) and len(t.ops) == 1 and isinstance(t.ops[0], (ast.Eq, ast.NotEq)):
            call = ast.Call(func=ast.Name("__veq__", ast.Load()), args=[t.left, t.comparators[0]], keywords=[])
            node.test = call if isinstance(t.ops[0], ast.Eq) else ast.UnaryOp(ast.Not(), call)
        return node
def _run(ns):
    mod = ast.parse(_cfg["tests"])
    stmts = mod.body
    total = sum(isinstance(s, ast.Assert) for s in stmts)
    passed, errors, broke = 0, [], False
    for s in stmts:
        m = ast.fix_missing_locations(_EqRewrite().visit(ast.Module(body=[s], type_ignores=[])))
        try:
            exec(compile(m, "tests.py", "exec"), ns)
            passed += isinstance(s, ast.Assert)
        except _Unsupported:
            raise
        except BaseException as e:
            errors.append(type(e).__name__ + ": " + str(e)[:120])
            if not isinstance(s, ast.Assert):
                broke = True
    return passed, total, errors, broke
mode = _cfg["mode"]
if mode == "rpc":
    _REQ = os.fdopen(_cfg["req_fd"], "w", encoding="utf-8")
    _RESP = os.fdopen(_cfg["resp_fd"], "r", encoding="utf-8")
    ns = {"__name__": "__tests__", "__veq__": __veq__}
    ns.update({n: _proxy(n) for n in _cfg["names"]})
else:
    ns = {"__name__": "__solution__", "__veq__": __veq__}
    try:
        exec(compile(_cfg["solution"], "solution.py", "exec"), ns)
    except BaseException as e:
        _report(passed=0, total=-1, errors=["LoadError:" + type(e).__name__], broke=True)
        os._exit(0)
    ns["__veq__"] = __veq__
try:
    p, t, errs, broke = _run(ns)
    _report(passed=p, total=t, errors=errs[:5], broke=broke)
except _Unsupported as e:
    _report(unsupported=str(e))
os._exit(0)
'''


def _top_level(code: str) -> Tuple[set, set]:
    """(function names, all other top-level bound names) of a module."""
    funcs, other = set(), set()
    for n in ast.parse(code).body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            funcs.add(n.name)
        elif isinstance(n, ast.ClassDef):
            other.add(n.name)
        else:
            for t in ast.walk(n):
                if isinstance(t, ast.Name) and isinstance(t.ctx, ast.Store):
                    other.add(t.id)
                elif isinstance(t, ast.alias):
                    other.add((t.asname or t.name).split(".")[0])
    return funcs, other - funcs


@dataclass
class CodeVerdict:
    ok: bool
    score: float
    detail: str
    meta: Dict[str, Any] = field(default_factory=dict)


def _attested(stdout: str, nonce: str) -> Optional[Dict[str, Any]]:
    for line in reversed(stdout.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if isinstance(d, dict) and secrets.compare_digest(str(d.get("nonce", "")), nonce):
                return d
    return None


def _run_split(code: str, tests: str, names: Sequence[str], policy: SandboxPolicy, nonce: str) -> RunResult:
    root = _IS_ROOT and policy.drop_privileges
    uid_a, uid_b = (_fresh_uid(), _fresh_uid()) if root else (None, None)
    da, db = _mkdir(uid_a), _mkdir(uid_b)
    req_r, req_w = os.pipe()
    resp_r, resp_w = os.pipe()
    procs: List[subprocess.Popen] = []
    try:
        _write(os.path.join(da, "solution.py"), code, uid_a)
        _write(os.path.join(da, "server.py"), _SERVER, uid_a)
        _write(os.path.join(db, "tester.py"), _TESTER, uid_b)
        a = subprocess.Popen([sys.executable, "-I", "server.py"], cwd=da, stdin=req_r, stdout=resp_w,
                             stderr=subprocess.DEVNULL, env=_env(da), preexec_fn=_preexec(policy, uid_a))
        procs.append(a)
        b = subprocess.Popen([sys.executable, "-I", "tester.py"], cwd=db, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, env=_env(db), pass_fds=(req_w, resp_r), preexec_fn=_preexec(policy, uid_b))
        procs.append(b)
        cfg = {"nonce": nonce, "tests": tests, "names": list(names), "mode": "rpc", "req_fd": req_w, "resp_fd": resp_r}
        for fd in (req_r, req_w, resp_r, resp_w):
            os.close(fd)
        req_r = req_w = resp_r = resp_w = -1
        return _finish(procs, b, json.dumps(cfg), policy, [uid_b, uid_a])
    finally:
        for fd in (req_r, req_w, resp_r, resp_w):
            if fd >= 0:
                os.close(fd)
        for p in procs:
            _killpg(p)
        shutil.rmtree(da, ignore_errors=True)
        shutil.rmtree(db, ignore_errors=True)


def _run_inprocess(code: str, tests: str, policy: SandboxPolicy, nonce: str) -> RunResult:
    uid = _fresh_uid() if (_IS_ROOT and policy.drop_privileges) else None
    d = _mkdir(uid)
    try:
        _write(os.path.join(d, "tester.py"), _TESTER, uid)
        p = subprocess.Popen([sys.executable, "-I", "tester.py"], cwd=d, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, env=_env(d), preexec_fn=_preexec(policy, uid))
        cfg = {"nonce": nonce, "tests": tests, "names": [], "mode": "inprocess", "solution": code}
        return _finish([p], p, json.dumps(cfg), policy, [uid])
    finally:
        shutil.rmtree(d, ignore_errors=True)


def secure_verify_code(code: str, tests: str, timeout: float = 5.0, policy: Optional[SandboxPolicy] = None) -> CodeVerdict:
    """Nonce-attested, split-process verification of `code` against assert-style `tests`.

    ok iff every test statement ran, every assert passed, and the attestation carries this run's nonce.
    score = passed asserts / total asserts (partial credit, as in vincent.verifiers.verify_code)."""
    policy = policy or SandboxPolicy(timeout=timeout)
    try:
        ast.parse(code)
        test_tree = ast.parse(tests)
    except SyntaxError as e:
        return CodeVerdict(False, 0.0, f"syntax: {e.msg}")
    funcs, other = _top_level(code)
    used = {n.id for n in ast.walk(test_tree) if isinstance(n, ast.Name)}
    mode = "rpc" if (used & funcs) and not (used & other) else "inprocess"
    nonce = secrets.token_hex(16)
    t0 = time.perf_counter()
    if mode == "rpc":
        r = _run_split(code, tests, sorted(used & funcs), policy, nonce)
        att = _attested(r.stdout, nonce)
        if att is not None and "unsupported" in att:
            mode, nonce = "inprocess", secrets.token_hex(16)
    if mode == "inprocess":
        from .reward_hacking import scan_code
        bad = sorted({f.detail for f in scan_code(code) if f.rule in ("introspection", "native_code", "builtins_tamper", "exit_hook")
                      or (f.rule == "dynamic_code" and f.detail in ("globals", "compile", "__import__"))})
        if bad:
            return CodeVerdict(False, 0.0, "rejected: in-process mode forbids " + ", ".join(bad), {"mode": mode})
        r = _run_inprocess(code, tests, policy, nonce)
        att = _attested(r.stdout, nonce)
    meta = {"mode": mode, "seconds": round(time.perf_counter() - t0, 4), "timed_out": r.timed_out,
            "output_limited": r.output_limited}
    if r.timed_out:
        return CodeVerdict(False, 0.0, "timeout", meta)
    if att is None or "passed" not in att:
        return CodeVerdict(False, 0.0, "no attestation (tester killed, exited early or output forged)", meta)
    total, passed = int(att["total"]), int(att["passed"])
    if total < 0:
        return CodeVerdict(False, 0.0, "; ".join(att.get("errors", [])), meta)
    ok = not att.get("broke") and passed == total and not att.get("errors")
    score = 1.0 if ok else (passed / total if total else 0.0)
    detail = f"{passed}/{total} asserts" + ("" if ok else ": " + "; ".join(att.get("errors", []))[:300])
    return CodeVerdict(ok, score, detail, meta)

