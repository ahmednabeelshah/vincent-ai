"""Bounded, fail-closed executable checks adapted from the reviewed frontier feature.
An executable verifier is evidence of answer agreement, not proof of reasoning quality.
"""
from __future__ import annotations
import ast, json, math, os, re, resource, subprocess, sys, tempfile, time
from dataclasses import dataclass
from typing import Any, Optional, Dict, Tuple
from .os_sandbox import build_os_sandbox_command

FRONTIER_DOMAINS = ("mathematics","coding","scientific_research","neural_architecture","debugging","logical_reasoning")
MIN_SOLUTION_CHARS=80
MIN_PROMPT_CHARS=40

@dataclass(frozen=True)
class VerificationResult:
    passed: bool
    reason: str
    method: str
    computed_answer: Any = None
    diagnostics: str = ""


_ALLOWED_IMPORTS = frozenset(
    {
        "bisect",
        "cmath",
        "collections",
        "dataclasses",
        "decimal",
        "fractions",
        "functools",
        "heapq",
        "itertools",
        "json",
        "math",
        "operator",
        "random",
        "re",
        "statistics",
        "typing",
    }
)

_FORBIDDEN_NAMES = frozenset(
    {
        "__import__",
        "breakpoint",
        "compile",
        "delattr",
        "dir",
        "eval",
        "exec",
        "getattr",
        "globals",
        "input",
        "locals",
        "open",
        "setattr",
        "vars",
        "os",
        "sys",
        "subprocess",
        "socket",
        "urllib",
        "requests",
        "http",
        "pathlib",
        "shutil",
        "ctypes",
        "multiprocessing",
        "threading",
        "importlib",
    }
)

_FORBIDDEN_ATTRS = frozenset(
    {
        "__builtins__",
        "__class__",
        "__bases__",
        "__subclasses__",
        "__mro__",
        "__globals__",
        "__code__",
        "__closure__",
        "system",
        "popen",
        "environ",
    }
)


def validate_verifier_ast(code: str) -> Optional[str]:
    """Fail-closed AST security check for executable verifier code."""
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        return f"VERIFIER_SYNTAX_ERROR:{exc.msg}"

    if not any(isinstance(node,(ast.BinOp,ast.For,ast.While,ast.comprehension,ast.If,ast.FunctionDef,ast.Compare)) for node in ast.walk(tree)):
        return "NO_COMPUTATIONAL_CHECK"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in _ALLOWED_IMPORTS:
                    return f"FORBIDDEN_IMPORT:{alias.name}"
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if mod not in _ALLOWED_IMPORTS:
                return f"FORBIDDEN_IMPORT:{node.module}"
        elif isinstance(node, ast.Name):
            if node.id in _FORBIDDEN_NAMES:
                return f"FORBIDDEN_SYMBOL:{node.id}"
        elif isinstance(node, ast.Attribute):
            if node.attr in _FORBIDDEN_ATTRS:
                return f"FORBIDDEN_ATTR:{node.attr}"
    return None


def _run_sandboxed_python(code: str, timeout_seconds: float = 5.0) -> Tuple[bool, str, str]:
    """Execute verifier code in an isolated temp dir with AST gate, empty env, stripped builtins, and rlimits."""
    ast_err = validate_verifier_ast(code)
    if ast_err is not None:
        return False, "", ast_err

    # In-subprocess runtime lockdown: restrict __import__ and strip file/exec builtins.
    harness = (
        "import builtins, json, math, itertools, fractions, collections, heapq, bisect\n"
        f"_ALLOWED = {sorted(_ALLOWED_IMPORTS)!r}\n"
        "_orig_import = builtins.__import__\n"
        "def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):\n"
        "    if level != 0 or name.split('.')[0] not in _ALLOWED:\n"
        "        raise ImportError(f'Blocked import: {name}')\n"
        "    return _orig_import(name, globals, locals, fromlist, level)\n"
        "_safe_builtins = {\n"
        "    k: getattr(builtins, k) for k in (\n"
        "        'abs','all','any','bin','bool','bytes','callable','chr','complex','dict',\n"
        "        'divmod','enumerate','filter','float','format','frozenset','hash','hex',\n"
        "        'int','isinstance','issubclass','iter','len','list','map','max','min',\n"
        "        'next','oct','ord','pow','print','range','repr','reversed','round',\n"
        "        'set','slice','sorted','str','sum','tuple','type','zip',\n"
        "        'Exception','AssertionError','ValueError','TypeError','OverflowError',\n"
        "        'ZeroDivisionError','KeyError','IndexError','StopIteration','RuntimeError'\n"
        "    )\n"
        "}\n"
        "_safe_builtins['__import__'] = _safe_import\n"
        "_ns = {'__builtins__': _safe_builtins, 'json': json, 'math': math, 'itertools': itertools,\n"
        "       'fractions': fractions, 'collections': collections, 'heapq': heapq, 'bisect': bisect}\n"
        f"exec({code!r}, _ns, _ns)\n"
    )

    cpu_limit = max(1, int(math.ceil(timeout_seconds)))

    def _set_limits() -> None:
        os.umask(0o077)
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_limit, cpu_limit))
        resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
        try:
            resource.setrlimit(resource.RLIMIT_AS, (256 * 1024 * 1024, 256 * 1024 * 1024))
        except (ValueError, OSError):
            pass

    try:
        with tempfile.TemporaryDirectory(prefix="vincent_verify_") as sandbox_dir:
            _sandbox_started = time.monotonic()
            proc = subprocess.run(
                build_os_sandbox_command([sys.executable, "-S", "-c", harness]),
                cwd=sandbox_dir,
                capture_output=True,
                text=True,
                timeout=timeout_seconds + 1.0,
                env={"PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1", "LC_ALL": "C"},
                preexec_fn=_set_limits,
            )
            if proc.returncode in (-24, -9) or (proc.returncode != 0 and time.monotonic() - _sandbox_started >= timeout_seconds):
                return False, "", "VERIFIER_TIMEOUT"
            return proc.returncode == 0, proc.stdout.strip(), proc.stderr.strip()
    except subprocess.TimeoutExpired:
        return False, "", "VERIFIER_TIMEOUT"
    except Exception as exc:
        return False, "", f"VERIFIER_EXEC_ERROR:{type(exc).__name__}"


def _extract_final_answer(response: str) -> Optional[str]:
    m = re.search(r"Final answer:\s*(.+?)\.?\s*$", response.strip(), flags=re.IGNORECASE | re.MULTILINE)
    if m:
        return m.group(1).strip()
    return None


def _answers_match(expected: Any, actual: Any) -> bool:
    if isinstance(expected,bool) != isinstance(actual,bool):
        return False
    if any(isinstance(v,float) and not math.isfinite(v) for v in (expected,actual)):
        return False
    if expected == actual:
        return True
    try:
        if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
            return abs(float(expected) - float(actual)) <= 1e-6 * max(1.0, abs(float(expected)))
    except (TypeError, ValueError):
        pass
    s_exp = json.dumps(expected, sort_keys=True) if isinstance(expected, (list, dict)) else str(expected).strip().strip('"').strip("'")
    s_act = json.dumps(actual, sort_keys=True) if isinstance(actual, (list, dict)) else str(actual).strip().strip('"').strip("'")
    if s_exp == s_act:
        return True
    try:
        return json.loads(s_exp) == json.loads(s_act)
    except Exception:
        return False


_ELEMENTARY_PATTERNS = (
    re.compile(r"^\s*(?:what is|compute)\s+\d+\s*[+\-*/]\s*\d+\s*\??\s*$", re.IGNORECASE),
    re.compile(r"^\s*say\s+hello\b", re.IGNORECASE),
)


def _is_elementary_or_low_depth(prompt: str, response: str) -> Optional[str]:
    for pat in _ELEMENTARY_PATTERNS:
        if pat.match(prompt):
            return "ELEMENTARY_PROMPT"
    if len(prompt) < MIN_PROMPT_CHARS:
        return "PROMPT_TOO_SHORT"
    if len(response) < MIN_SOLUTION_CHARS:
        return "LOW_DEPTH_SOLUTION"
    if len(set(response.lower().split())) < 10:
        return "REPETITIVE_SOLUTION"
    return None


def verify_example(record: Dict[str, Any], *, timeout_seconds: float = 5.0) -> VerificationResult:
    """Independently verify an example using depth/difficulty gates + sandboxed Python validator."""
    if not isinstance(record, dict):
        return VerificationResult(False, "SCHEMA_INVALID", "schema")
    domain = str(record.get("domain") or "").strip()
    prompt = str(record.get("prompt") or "").strip()
    response = str(record.get("response") or record.get("solution") or "").strip()
    answer = record.get("answer")
    verifier_code = str(record.get("verifier_code") or "").strip()

    if domain not in FRONTIER_DOMAINS:
        return VerificationResult(False, f"INVALID_DOMAIN:{domain}", "schema")
    depth_err = _is_elementary_or_low_depth(prompt, response)
    if depth_err is not None:
        return VerificationResult(False, depth_err, "difficulty_gate")
    if answer is None or str(answer).strip() == "":
        return VerificationResult(False, "EMPTY_ANSWER", "schema")
    if not verifier_code:
        return VerificationResult(False, "NO_EXECUTABLE_VERIFIER", "policy")

    if domain == "debugging":
        buggy = str(record.get("buggy_code") or "").strip()
        fixed = str(record.get("fixed_code") or "").strip()
        if not buggy or not fixed or buggy == fixed:
            return VerificationResult(False, "DEBUGGING_MISSING_DIFF", "schema")

    ok, stdout, stderr = _run_sandboxed_python(verifier_code, timeout_seconds=timeout_seconds)
    if not ok:
        if any(tag in stderr for tag in ("FORBIDDEN_", "VERIFIER_TIMEOUT", "VERIFIER_SYNTAX_ERROR")):
            reason = stderr.splitlines()[-1][:200]
        else:
            reason = f"VALIDATOR_FAILED:{stderr.splitlines()[-1][:200] if stderr else 'NONZERO_EXIT'}"
        return VerificationResult(False, reason, "sandboxed_python", diagnostics=stderr[:400])

    computed = None
    if not stdout:
        return VerificationResult(False, "NO_VERIFIER_OUTPUT", "sandboxed_python")
    if stdout:
        last_line = stdout.splitlines()[-1].strip()
        try:
            computed = json.loads(last_line)
        except Exception:
            return VerificationResult(False,"NON_JSON_VERIFIER_OUTPUT","sandboxed_python")
        if not _answers_match(answer, computed):
            return VerificationResult(
                False,
                "ANSWER_MISMATCH",
                "sandboxed_python",
                computed_answer=computed,
                diagnostics=f"expected={answer!r}, computed={computed!r}",
            )

    extracted = _extract_final_answer(response)
    if extracted is None:
        return VerificationResult(False, "MISSING_FINAL_ANSWER_MARKER", "solution_consistency", computed_answer=computed)
    if not _answers_match(answer, extracted):
        return VerificationResult(
            False,
            "SOLUTION_ANSWER_INCONSISTENT",
            "solution_consistency",
            computed_answer=computed,
            diagnostics=f"answer={answer!r}, extracted={extracted!r}",
        )

    return VerificationResult(
        True,
        "PASS",
        "sandboxed_python",
        computed_answer=computed if computed is not None else answer,
    )

