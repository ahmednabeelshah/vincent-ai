"""Vincent AI V11 — Autonomous Coding, Debugging & Secure Sandboxed Verification.

Implements:
1. ``StaticSecurityScanner``: AST-based pre-execution gate blocking forbidden
   imports, builtins (`eval`, `exec`, `open`, `__import__`), and dunder escapes
   (`__subclasses__`, `__globals__`, `__builtins__`, `__mro__`, `__class__`).
2. ``SecurePythonSandbox``: isolated subprocess execution (`python -I -S`) in a
   fresh temporary directory with stripped environment, wall-clock timeout,
   Unix ``resource`` CPU/file-size limits, and capped stdout/stderr.
3. ``MutationTester``: anti-false-verification gate ensuring candidate test suites
   actually fail against mutated broken code (catching vacuous/tautological tests).
4. ``AutonomousCodingAgent``: iterative Generate -> Scan -> Execute -> Diagnose ->
   Patch debugging loop with strict budget bounds and full audit trail.
"""
from __future__ import annotations

import ast
import os
import re
import secrets
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

__all__ = [
    "SecurityScanResult",
    "SandboxResult",
    "MutationAuditResult",
    "CodingTrace",
    "StaticSecurityScanner",
    "SecurePythonSandbox",
    "MutationTester",
    "extract_python_code",
    "AutonomousCodingAgent",
]

_CODE_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)

FORBIDDEN_MODULES: Set[str] = {
    "os",
    "sys",
    "subprocess",
    "shutil",
    "socket",
    "urllib",
    "http",
    "ftplib",
    "smtplib",
    "ssl",
    "ctypes",
    "multiprocessing",
    "threading",
    "signal",
    "resource",
    "pathlib",
    "glob",
    "tempfile",
    "importlib",
    "runpy",
    "pickle",
    "marshal",
    "shelve",
    "builtins",
    "inspect",
    "gc",
    "pty",
    "fcntl",
    "posix",
    "nt",
    "webbrowser",
    "sqlite3",
}

FORBIDDEN_CALLS: Set[str] = {
    "eval",
    "exec",
    "compile",
    "__import__",
    "open",
    "input",
    "breakpoint",
    "globals",
    "locals",
    "vars",
    "getattr",
    "setattr",
    "delattr",
    "memoryview",
}

# Fail-closed import policy: only these pure-computation modules may be imported.
ALLOWED_MODULES: Set[str] = {
    "math", "re", "json", "itertools", "functools", "collections", "heapq", "bisect",
    "decimal", "fractions", "statistics", "random", "dataclasses", "enum", "abc",
    "datetime", "array", "numbers", "textwrap", "__future__",
}

# Names that must not even be referenced (aliasing `e = eval` is an escape).
FORBIDDEN_NAME_REFS: Set[str] = {
    "eval", "exec", "compile", "__import__", "open", "breakpoint", "globals",
    "locals", "getattr", "setattr", "delattr", "exit", "quit", "SystemExit",
    "BaseException", "GeneratorExit", "KeyboardInterrupt",
}

# Attribute names enabling frame/stack walking, introspection or string-driven access.
FORBIDDEN_ATTRS: Set[str] = {
    "f_back", "f_locals", "f_globals", "f_builtins", "f_code", "tb_frame", "tb_next",
    "gi_frame", "gi_code", "cr_frame", "cr_code", "ag_frame", "ag_code", "mro",
    "format", "format_map", "__traceback__", "__getattribute__", "__getattr__",
    "__reduce__", "__reduce_ex__", "__self__", "__func__", "__wrapped__",
    "__init_subclass__", "__set_name__", "__subclasshook__", "__base__",
}

_DUNDER_STR_RE = re.compile(r"__[A-Za-z0-9_]+__")
_SAFE_DUNDER_STRINGS = {"__name__", "__main__", "__future__"}

FORBIDDEN_DUNDERS: Set[str] = {
    "__subclasses__",
    "__globals__",
    "__builtins__",
    "__code__",
    "__closure__",
    "__class__",
    "__bases__",
    "__mro__",
    "__dict__",
    "__import__",
    "__loader__",
    "__spec__",
}


@dataclass(frozen=True)
class SecurityScanResult:
    safe: bool
    violations: Tuple[str, ...]
    syntax_valid: bool


@dataclass(frozen=True)
class SandboxResult:
    passed: bool
    exit_code: int
    timed_out: bool
    stdout: str
    stderr: str
    elapsed_ms: float
    security_scan: SecurityScanResult
    failure_summary: Optional[str]


@dataclass(frozen=True)
class MutationAuditResult:
    mutants_tested: int
    mutants_killed: int
    kill_rate: float
    non_vacuous: bool


@dataclass
class CodingTrace:
    task_prompt: str
    verified: bool
    rounds_used: int
    final_code: str
    final_sandbox: SandboxResult
    mutation_audit: Optional[MutationAuditResult]
    round_history: List[Dict[str, Any]] = field(default_factory=list)


def extract_python_code(text: str) -> str:
    blocks = _CODE_FENCE_RE.findall(text or "")
    if blocks:
        return blocks[-1].strip()
    return (text or "").strip()


class StaticSecurityScanner:
    """Fail-closed Python AST static security gate."""

    def __init__(
        self,
        *,
        forbidden_modules: Optional[Set[str]] = None,
        forbidden_calls: Optional[Set[str]] = None,
        forbidden_dunders: Optional[Set[str]] = None,
        allowed_modules: Optional[Set[str]] = None,
        forbidden_attrs: Optional[Set[str]] = None,
        forbidden_name_refs: Optional[Set[str]] = None,
        max_code_bytes: int = 32768,
        max_ast_nodes: int = 1200,
    ) -> None:
        self.forbidden_modules = set(forbidden_modules or FORBIDDEN_MODULES)
        self.forbidden_calls = set(forbidden_calls or FORBIDDEN_CALLS)
        self.forbidden_dunders = set(forbidden_dunders or FORBIDDEN_DUNDERS)
        self.allowed_modules = set(allowed_modules if allowed_modules is not None else ALLOWED_MODULES)
        self.forbidden_attrs = set(forbidden_attrs if forbidden_attrs is not None else FORBIDDEN_ATTRS)
        self.forbidden_name_refs = set(forbidden_name_refs if forbidden_name_refs is not None else FORBIDDEN_NAME_REFS)
        self.max_code_bytes = int(max_code_bytes)
        self.max_ast_nodes = int(max_ast_nodes)

    def scan(self, code: str) -> SecurityScanResult:
        if not code or not code.strip():
            return SecurityScanResult(False, ("Empty code payload",), False)
        if len(code.encode("utf-8")) > self.max_code_bytes:
            return SecurityScanResult(False, ("Code exceeds max_code_bytes cap",), False)

        try:
            tree = ast.parse(code, mode="exec")
        except SyntaxError as exc:
            return SecurityScanResult(False, (f"SyntaxError line {exc.lineno}: {exc.msg}",), False)

        nodes = list(ast.walk(tree))
        if len(nodes) > self.max_ast_nodes:
            return SecurityScanResult(False, (f"AST node cap exceeded ({len(nodes)} > {self.max_ast_nodes})",), True)

        violations: List[str] = []
        for node in nodes:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_mod = alias.name.split(".")[0]
                    if root_mod in self.forbidden_modules or root_mod not in self.allowed_modules:
                        violations.append(f"Forbidden import: {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                root_mod = (node.module or "").split(".")[0]
                if node.level or not root_mod or root_mod in self.forbidden_modules or root_mod not in self.allowed_modules:
                    violations.append(f"Forbidden from-import: {node.module or '.'}")
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id in self.forbidden_calls:
                    violations.append(f"Forbidden builtin call: {node.func.id}")
                elif isinstance(node.func, ast.Attribute) and node.func.attr in self.forbidden_calls:
                    violations.append(f"Forbidden attribute call: {node.func.attr}")
            elif isinstance(node, ast.Attribute):
                if node.attr in self.forbidden_dunders or node.attr in self.forbidden_attrs:
                    violations.append(f"Forbidden attribute access: {node.attr}")
            elif isinstance(node, ast.Name):
                if node.id in self.forbidden_dunders:
                    violations.append(f"Forbidden dunder identifier: {node.id}")
                elif node.id in self.forbidden_name_refs:
                    violations.append(f"Forbidden name reference: {node.id}")
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                for m in _DUNDER_STR_RE.findall(node.value):
                    if m not in _SAFE_DUNDER_STRINGS:
                        violations.append(f"Forbidden dunder string literal: {m}")
            elif isinstance(node, (ast.Global, ast.Nonlocal)):
                violations.append("Forbidden global/nonlocal declaration")

        return SecurityScanResult(len(violations) == 0, tuple(sorted(set(violations))), True)


_RUNNER_SOURCE = """\
import sys
_nonce = sys.stdin.readline().strip()
_cand = open('candidate.py', encoding='utf-8').read()
_harn = open('harness.py', encoding='utf-8').read()
_ns = {'__name__': '__candidate__'}
exec(compile(_cand, 'candidate.py', 'exec'), _ns)
exec(compile(_harn, 'harness.py', 'exec'), _ns)
sys.stdout.flush()
sys.stdout.write('\\n' + _nonce + '\\n')
sys.stdout.flush()
"""


class SecurePythonSandbox:
    """Resource-limited subprocess runner for explicitly trusted test fixtures.

    Pass/fail is NOT inferred from the exit code alone: the runner prints a
    per-run secret nonce (delivered over stdin, never present in the candidate's
    namespace or source) only after the candidate AND harness both completed.
    Early ``exit``/``SystemExit``/``os._exit``-style forgeries cannot produce it.
    """

    def __init__(
        self,
        *,
        timeout_s: float = 3.0,
        max_output_bytes: int = 16384,
        cpu_limit_s: int = 3,
        max_file_bytes: int = 1024 * 1024,
        max_memory_bytes: int = 512 * 1024 * 1024,
        max_open_files: int = 32,
        scanner: Optional[StaticSecurityScanner] = None,
        trusted_fixture: bool = False,
    ) -> None:
        self.timeout_s = float(timeout_s)
        self.max_output_bytes = int(max_output_bytes)
        self.cpu_limit_s = int(cpu_limit_s)
        self.max_file_bytes = int(max_file_bytes)
        self.max_memory_bytes = int(max_memory_bytes)
        self.max_open_files = int(max_open_files)
        self.scanner = scanner or StaticSecurityScanner()
        self.trusted_fixture = trusted_fixture is True

    def _preexec_limits(self) -> Optional[Callable[[], None]]:
        try:
            import resource
        except ImportError:
            return None

        cpu_s = self.cpu_limit_s
        fsize = self.max_file_bytes
        mem = self.max_memory_bytes
        nofile = self.max_open_files

        def _apply() -> None:
            os.setsid()
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s))
            resource.setrlimit(resource.RLIMIT_FSIZE, (fsize, fsize))
            resource.setrlimit(resource.RLIMIT_AS, (mem, mem))
            resource.setrlimit(resource.RLIMIT_NOFILE, (nofile, nofile))
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

        return _apply

    def _fail(self, t0: float, scan: SecurityScanResult, summary: str, *, code: int = -1, timed_out: bool = False,
              stdout: str = "", stderr: str = "") -> SandboxResult:
        return SandboxResult(False, code, timed_out, stdout, stderr,
                             round((time.perf_counter() - t0) * 1000.0, 2), scan, summary)

    def run(self, candidate_code: str, test_harness: str) -> SandboxResult:
        t0 = time.perf_counter()
        scan = self.scanner.scan(candidate_code)
        if not scan.safe:
            return self._fail(t0, scan, "Security/Syntax gate failed: " + "; ".join(scan.violations))
        if not self.trusted_fixture or os.name != "posix":
            return self._fail(t0, scan, "Execution disabled: no approved isolation for untrusted code")
        if not (test_harness or "").strip():
            return self._fail(t0, scan, "Empty test harness cannot verify anything")
        try:
            ast.parse(test_harness, mode="exec")
        except SyntaxError as exc:
            return self._fail(t0, scan, f"Invalid test harness syntax: {exc.msg}")

        nonce = secrets.token_hex(16)
        with tempfile.TemporaryDirectory(prefix="vincent-v11-sandbox-") as tmp:
            tmpp = Path(tmp)
            (tmpp / "candidate.py").write_text(candidate_code, encoding="utf-8")
            (tmpp / "harness.py").write_text(test_harness, encoding="utf-8")
            (tmpp / "runner.py").write_text(_RUNNER_SOURCE, encoding="utf-8")
            env = {"PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": "0"}
            out_path, err_path = tmpp / "stdout.bin", tmpp / "stderr.bin"
            timed_out = False
            rc = -1
            try:
                with open(out_path, "wb") as fo, open(err_path, "wb") as fe:
                    proc = subprocess.Popen(
                        [sys.executable, "-I", "-S", "runner.py"],
                        cwd=tmp, env=env, stdin=subprocess.PIPE, stdout=fo, stderr=fe,
                        preexec_fn=self._preexec_limits() if os.name == "posix" else None,
                    )
                    try:
                        proc.communicate(input=(nonce + "\n").encode(), timeout=self.timeout_s)
                        rc = proc.returncode
                    except subprocess.TimeoutExpired:
                        timed_out = True
                        try:
                            if os.name == "posix":
                                os.killpg(proc.pid, 9)
                            else:
                                proc.kill()
                        except (ProcessLookupError, PermissionError):
                            proc.kill()
                        proc.wait()
                        rc = -9
            except OSError as exc:
                return self._fail(t0, scan, f"Sandbox launch failed: {exc}")

            cap = self.max_output_bytes
            raw_out = out_path.read_bytes() if out_path.exists() else b""
            raw_err = err_path.read_bytes() if err_path.exists() else b""
            elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
            if timed_out:
                return SandboxResult(False, -9, True, "", "", elapsed, scan,
                                     f"Execution exceeded timeout ({self.timeout_s}s)")
            marker = ("\n" + nonce + "\n").encode()
            completed = raw_out.endswith(marker)
            if completed:
                raw_out = raw_out[: -len(marker)]
            stdout = raw_out[:cap].decode("utf-8", errors="replace")
            stderr = raw_err[:cap].decode("utf-8", errors="replace")
            ok = rc == 0 and completed
            if ok:
                summary = None
            elif rc == 0:
                summary = "Process exited 0 without completing the verification harness (forged/early exit)"
            else:
                summary = stderr.strip().splitlines()[-1] if stderr.strip() else f"exit_code={rc}"
            return SandboxResult(ok, rc, False, stdout, stderr, elapsed, scan, summary)


class MutationTester:
    """Verifies that a test harness catches injected faults (anti-vacuous-test guard)."""

    def __init__(self, sandbox: Optional[SecurePythonSandbox] = None, *, min_kill_rate: float = 0.5) -> None:
        self.sandbox = sandbox or SecurePythonSandbox(timeout_s=2.0)
        self.min_kill_rate = float(min_kill_rate)

    @staticmethod
    def generate_mutants(code: str, *, max_mutants: int = 3) -> List[str]:
        mutants: List[str] = []
        tree = ast.parse(code, mode="exec")
        for idx, node in enumerate(ast.walk(tree)):
            if len(mutants) >= max_mutants:
                break
            if isinstance(node, ast.BinOp):
                swap = {ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.FloorDiv}
                if type(node.op) in swap:
                    m_tree = ast.parse(code, mode="exec")
                    target = list(ast.walk(m_tree))[idx]
                    target.op = swap[type(node.op)]()
                    mutants.append(ast.unparse(m_tree))
            elif isinstance(node, ast.Compare) and len(node.ops) == 1:
                swap_cmp = {ast.Gt: ast.Lt, ast.Lt: ast.Gt, ast.Eq: ast.NotEq, ast.GtE: ast.LtE}
                if type(node.ops[0]) in swap_cmp:
                    m_tree = ast.parse(code, mode="exec")
                    target = list(ast.walk(m_tree))[idx]
                    target.ops[0] = swap_cmp[type(node.ops[0])]()
                    mutants.append(ast.unparse(m_tree))
        if len(mutants) < max_mutants:
            m_tree = ast.parse(code, mode="exec")
            for n in m_tree.body:
                if isinstance(n, ast.FunctionDef):
                    n.body = [ast.Return(value=ast.Constant(value=None))]
                    mutants.append(ast.unparse(m_tree))
                    break
        return mutants[:max_mutants]

    def audit(self, verified_code: str, test_harness: str) -> MutationAuditResult:
        mutants = self.generate_mutants(verified_code)
        if not mutants:
            return MutationAuditResult(0, 0, 0.0, False)
        killed = 0
        for m_code in mutants:
            res = self.sandbox.run(m_code, test_harness)
            # A mutant only counts as killed if it was actually executed (passed the
            # security/syntax gate) and the harness rejected it; scan/launch failures
            # are infrastructure noise, not evidence the harness is discriminating.
            if res.security_scan.safe and not res.passed and "Empty test harness" not in (res.failure_summary or ""):
                killed += 1
        rate = killed / float(len(mutants))
        return MutationAuditResult(len(mutants), killed, round(rate, 4), rate >= self.min_kill_rate and killed > 0)


class AutonomousCodingAgent:
    """Generate -> Security-Scan -> Sandbox-Test -> Diagnose -> Debug/Patch loop."""

    def __init__(
        self,
        generator: Callable[[str, int], str],
        *,
        sandbox: Optional[SecurePythonSandbox] = None,
        max_rounds: int = 3,
        run_mutation_audit: bool = True,
    ) -> None:
        if max_rounds < 1:
            raise ValueError("max_rounds must be >= 1")
        self.generator = generator
        self.sandbox = sandbox or SecurePythonSandbox()
        self.max_rounds = int(max_rounds)
        self.run_mutation_audit = bool(run_mutation_audit)
        self.mutator = MutationTester(self.sandbox)

    def solve(self, task_prompt: str, test_harness: str) -> CodingTrace:
        history: List[Dict[str, Any]] = []
        current_prompt = task_prompt
        last_code = ""
        last_res: Optional[SandboxResult] = None

        for r in range(1, self.max_rounds + 1):
            raw = self.generator(current_prompt, r)
            code = extract_python_code(raw)
            res = self.sandbox.run(code, test_harness)
            history.append(
                {
                    "round": r,
                    "security_safe": res.security_scan.safe,
                    "passed": res.passed,
                    "timed_out": res.timed_out,
                    "elapsed_ms": res.elapsed_ms,
                    "failure_summary": res.failure_summary,
                }
            )
            last_code, last_res = code, res
            if res.passed:
                mut_audit = self.mutator.audit(code, test_harness) if self.run_mutation_audit else None
                if mut_audit is not None and not mut_audit.non_vacuous:
                    # Harness cannot discriminate faults: passing it is not verification.
                    history[-1]["failure_summary"] = "Vacuous/weak harness: mutation audit did not meet kill-rate gate"
                    return CodingTrace(
                        task_prompt=task_prompt,
                        verified=False,
                        rounds_used=r,
                        final_code=code,
                        final_sandbox=res,
                        mutation_audit=mut_audit,
                        round_history=history,
                    )
                return CodingTrace(
                    task_prompt=task_prompt,
                    verified=True,
                    rounds_used=r,
                    final_code=code,
                    final_sandbox=res,
                    mutation_audit=mut_audit,
                    round_history=history,
                )

            diag = res.failure_summary or "Tests failed"
            tb_tail = "\n".join(res.stderr.strip().splitlines()[-8:])
            current_prompt = (
                f"{task_prompt}\n\n"
                f"Previous code failed in sandbox (round {r}):\n```python\n{code}\n```\n"
                f"Diagnostic: {diag}\n"
                f"Stderr tail:\n{tb_tail}\n"
                f"Fix the bug and return complete working Python inside a ```python``` block."
            )

        assert last_res is not None
        return CodingTrace(
            task_prompt=task_prompt,
            verified=False,
            rounds_used=self.max_rounds,
            final_code=last_code,
            final_sandbox=last_res,
            mutation_audit=None,
            round_history=history,
        )
