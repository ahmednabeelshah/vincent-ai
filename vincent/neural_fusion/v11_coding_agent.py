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
        max_code_bytes: int = 32768,
        max_ast_nodes: int = 1200,
    ) -> None:
        self.forbidden_modules = set(forbidden_modules or FORBIDDEN_MODULES)
        self.forbidden_calls = set(forbidden_calls or FORBIDDEN_CALLS)
        self.forbidden_dunders = set(forbidden_dunders or FORBIDDEN_DUNDERS)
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
                    if root_mod in self.forbidden_modules:
                        violations.append(f"Forbidden import: {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    root_mod = node.module.split(".")[0]
                    if root_mod in self.forbidden_modules:
                        violations.append(f"Forbidden from-import: {node.module}")
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id in self.forbidden_calls:
                    violations.append(f"Forbidden builtin call: {node.func.id}")
                elif isinstance(node.func, ast.Attribute) and node.func.attr in self.forbidden_calls:
                    violations.append(f"Forbidden attribute call: {node.func.attr}")
            elif isinstance(node, ast.Attribute):
                if node.attr in self.forbidden_dunders:
                    violations.append(f"Forbidden dunder attribute access: {node.attr}")
            elif isinstance(node, ast.Name):
                if node.id in self.forbidden_dunders:
                    violations.append(f"Forbidden dunder identifier: {node.id}")

        return SecurityScanResult(len(violations) == 0, tuple(sorted(set(violations))), True)


class SecurePythonSandbox:
    """Isolated subprocess runner with AST security scan, timeouts, and output/resource caps."""

    def __init__(
        self,
        *,
        timeout_s: float = 3.0,
        max_output_bytes: int = 16384,
        cpu_limit_s: int = 3,
        max_file_bytes: int = 1024 * 1024,
        scanner: Optional[StaticSecurityScanner] = None,
    ) -> None:
        self.timeout_s = float(timeout_s)
        self.max_output_bytes = int(max_output_bytes)
        self.cpu_limit_s = int(cpu_limit_s)
        self.max_file_bytes = int(max_file_bytes)
        self.scanner = scanner or StaticSecurityScanner()

    def _preexec_limits(self) -> Optional[Callable[[], None]]:
        try:
            import resource
        except ImportError:
            return None

        cpu_s = self.cpu_limit_s
        fsize = self.max_file_bytes

        def _apply() -> None:
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s))
            resource.setrlimit(resource.RLIMIT_FSIZE, (fsize, fsize))

        return _apply

    def run(self, candidate_code: str, test_harness: str) -> SandboxResult:
        t0 = time.perf_counter()
        scan = self.scanner.scan(candidate_code)
        if not scan.safe:
            return SandboxResult(
                passed=False,
                exit_code=-1,
                timed_out=False,
                stdout="",
                stderr="",
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                security_scan=scan,
                failure_summary="Security/Syntax gate failed: " + "; ".join(scan.violations),
            )

        try:
            ast.parse(test_harness, mode="exec")
        except SyntaxError as exc:
            return SandboxResult(
                passed=False,
                exit_code=-1,
                timed_out=False,
                stdout="",
                stderr="",
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                security_scan=scan,
                failure_summary=f"Invalid test harness syntax: {exc.msg}",
            )

        combined = candidate_code + "\n\n# --- VERIFICATION HARNESS ---\n" + test_harness + "\n"
        with tempfile.TemporaryDirectory(prefix="vincent-v11-sandbox-") as tmp:
            script_path = Path(tmp) / "run_candidate.py"
            script_path.write_text(combined, encoding="utf-8")
            env = {
                "PATH": os.environ.get("PATH", ""),
                "PYTHONNOUSERSITE": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
            }
            try:
                proc = subprocess.run(
                    [sys.executable, "-I", "-S", str(script_path)],
                    cwd=tmp,
                    env=env,
                    capture_output=True,
                    timeout=self.timeout_s,
                    preexec_fn=self._preexec_limits() if os.name == "posix" else None,
                    check=False,
                )
                stdout = proc.stdout[: self.max_output_bytes].decode("utf-8", errors="replace")
                stderr = proc.stderr[: self.max_output_bytes].decode("utf-8", errors="replace")
                elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
                ok = proc.returncode == 0
                summary = None if ok else (stderr.strip().splitlines()[-1] if stderr.strip() else f"exit_code={proc.returncode}")
                return SandboxResult(ok, proc.returncode, False, stdout, stderr, elapsed, scan, summary)
            except subprocess.TimeoutExpired:
                return SandboxResult(
                    passed=False,
                    exit_code=-9,
                    timed_out=True,
                    stdout="",
                    stderr="",
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    security_scan=scan,
                    failure_summary=f"Execution exceeded timeout ({self.timeout_s}s)",
                )


class MutationTester:
    """Verifies that a test harness catches injected faults (anti-vacuous-test guard)."""

    def __init__(self, sandbox: Optional[SecurePythonSandbox] = None) -> None:
        self.sandbox = sandbox or SecurePythonSandbox(timeout_s=2.0)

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
            if not res.passed:
                killed += 1
        rate = killed / float(len(mutants))
        return MutationAuditResult(len(mutants), killed, round(rate, 4), killed > 0)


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
