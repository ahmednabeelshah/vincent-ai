"""Credential-free, resource-bounded CPU verification for generated patches."""
from __future__ import annotations

import ast
import builtins
import symtable
import json
import os
import re
import resource
import uuid
import subprocess
import sys
import time
from pathlib import Path, PurePosixPath
from typing import Sequence

from .client import CodingEngineError
from .pipeline import validate_patch

FORBIDDEN_IMPORTS = frozenset({
    "socket", "requests", "urllib", "http", "ftplib", "smtplib", "subprocess",
    "ctypes", "multiprocessing", "pickle", "marshal", "importlib", "runpy",
    "webbrowser", "pty",
})
FORBIDDEN_CALLS = frozenset({"eval", "exec", "compile", "__import__", "breakpoint", "input"})

def validate_python_source(source: str, path: str) -> None:
    """Deterministic AST policy for generated Python files."""
    try:
        tree = ast.parse(source, filename=path)
    except SyntaxError as exc:
        raise CodingEngineError(f"Syntax validation failed for {path}: {exc.msg} at line {exc.lineno}") from None
    # Python's symbol table resolves lexical scopes, including comprehensions and
    # nonlocal bindings. Reject references to undeclared module globals (not
    # just syntax errors); a model's PASS cannot waive this check.
    table = symtable.symtable(source, path, "exec")
    globals_defined = {symbol.get_name() for symbol in table.get_symbols()
                       if symbol.is_assigned() or symbol.is_imported() or symbol.is_namespace()}
    globals_defined.update(dir(builtins))
    globals_defined.update({"__name__", "__file__", "__package__", "__spec__", "__loader__",
                            "__cached__", "__builtins__", "__annotations__"})
    def inspect_scope(scope):
        for symbol in scope.get_symbols():
            if symbol.is_referenced() and symbol.is_global() and symbol.get_name() not in globals_defined:
                raise CodingEngineError(f"Undefined global {symbol.get_name()} in {path}:{scope.get_lineno()}")
        for child in scope.get_children():
            inspect_scope(child)
    inspect_scope(table)
    re_imported = any(
        isinstance(n, ast.Import) and any(a.name == "re" and a.asname is None for a in n.names)
        for n in tree.body
    )
    re_shadowed = False
    if re_imported:
        for n in ast.walk(tree):
            if isinstance(n, ast.Name) and n.id == "re" and isinstance(n.ctx, ast.Store):
                re_shadowed = True
                break
            if isinstance(n, ast.arg) and n.arg == "re":
                re_shadowed = True
                break
            if isinstance(n, ast.ImportFrom) and any((a.asname or a.name) == "re" for a in n.names):
                re_shadowed = True
                break
    re_safe = re_imported and not re_shadowed
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in FORBIDDEN_IMPORTS:
                    raise CodingEngineError(f"Security validation rejected import {alias.name} in {path}")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in FORBIDDEN_IMPORTS:
                raise CodingEngineError(f"Security validation rejected import-from {node.module} in {path}")
        elif isinstance(node, ast.Call):
            if (
                re_safe
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "compile"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "re"
            ):
                continue
            name = node.func.id if isinstance(node.func, ast.Name) else (
                node.func.attr if isinstance(node.func, ast.Attribute) else "")
            if name in FORBIDDEN_CALLS:
                raise CodingEngineError(f"Security validation rejected call {name} in {path}")
            if isinstance(node.func, ast.Attribute) and node.func.attr in ("system", "popen", "remove", "unlink", "rmtree"):
                raise CodingEngineError(f"Security validation rejected call {node.func.attr} in {path}")

def validate_python_interfaces(source: str, before: str | None, relative: str, repo: Path) -> None:
    """Check local import targets and preserve existing public Python declarations."""
    tree = ast.parse(source, filename=relative)
    def declarations(t):
        result = {}
        for node in t.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if not node.name.startswith("_"):
                    result[node.name] = ("function", ast.dump(node.args, include_attributes=False))
            elif isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
                methods = {member.name: ast.dump(member.args, include_attributes=False)
                           for member in node.body if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef))
                           and (not member.name.startswith("_") or member.name == "__init__")}
                result[node.name] = ("class", methods)
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for target in targets:
                    if isinstance(target, ast.Name) and not target.id.startswith("_"):
                        result[target.id] = ("value",)
        return result
    if before is not None:
        previous = declarations(ast.parse(before, filename=relative))
        current = declarations(tree)
        for name, contract in previous.items():
            new = current.get(name)
            if new is None:
                raise CodingEngineError(f"Public declaration removed: {relative}: {name}")
            if contract[0] == "class" and new[0] == "class":
                if any(new[1].get(method) != args for method, args in contract[1].items()):
                    raise CodingEngineError(f"Public method interface changed: {relative}: {name}")
            elif new != contract:
                raise CodingEngineError(f"Public interface changed: {relative}: {name}")
    package = PurePosixPath(relative).parent.parts
    def module_exists(parts):
        path = repo.joinpath(*parts)
        return path.with_suffix(".py").is_file() or path.is_dir()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level:
            if node.level > len(package):
                raise CodingEngineError(f"Unresolved relative import in {relative}:{node.lineno}")
            parts = package[:len(package)-node.level+1] + tuple((node.module or "").split(".") if node.module else [])
            if not module_exists(parts):
                raise CodingEngineError(f"Unresolved relative import in {relative}:{node.lineno}")
        else:
            modules = ([alias.name for alias in node.names] if isinstance(node, ast.Import)
                       else [node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
            for module in modules:
                parts = tuple(module.split("."))
                # A repository-owned package should resolve without importing any code.
                if (repo / parts[0]).is_dir() and not module_exists(parts):
                    raise CodingEngineError(f"Unresolved repository import {module} in {relative}:{node.lineno}")


def _clean_text(value: str) -> str:
    value = re.sub(r"(?i)\b(Bearer\s+)[A-Za-z0-9._~+/-]{12,}", r"\1[REDACTED]", value)
    value = re.sub(r"(?i)\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|dapi[a-f0-9]{20,})\b", "[REDACTED]", value)
    value = re.sub(r"(?i)(token|secret|password|api[_-]?key)\s*[:=]\s*\S+", r"\1=[REDACTED]", value)
    return value[-8000:]

def _validate_test_command(command: Sequence[str], repo: Path) -> list[str]:
    args = [str(item) for item in command]
    if not args or (Path(args[0]).name not in ("python", "python3") and args[0] != sys.executable):
        raise CodingEngineError("Test command must start with Python")
    if len(args) < 3 or args[1:3] not in (["-m", "pytest"], ["-m", "unittest"]):
        raise CodingEngineError("Only python -m pytest or python -m unittest is accepted")
    allowed_flags = {"-q", "-v", "discover", "-s", "-p"}
    for arg in args[3:]:
        if arg.startswith("-") and arg not in allowed_flags:
            raise CodingEngineError(f"Unsupported test argument: {arg}")
        if "/" in arg or arg.endswith(".py"):
            candidate = PurePosixPath(arg)
            if candidate.is_absolute() or ".." in candidate.parts:
                raise CodingEngineError("Test path must remain inside the checkout")
            target = repo / candidate
            if target.is_symlink():
                raise CodingEngineError(f"Test symlink refused: {arg}")
            if target.exists() and not target.resolve().is_relative_to(repo):
                raise CodingEngineError(f"Test path escapes checkout: {arg}")
    return [sys.executable, *args[1:]]

def _scrubbed_environment() -> dict[str, str]:
    blocked = ("TOKEN", "SECRET", "KEY", "PASS", "AUTH", "CREDENTIAL", "COOKIE")
    keep = {"PATH", "HOME", "SYSTEMROOT", "WINDIR", "TMP", "TEMP", "LANG", "LC_ALL"}
    result = {key: value for key, value in os.environ.items()
              if key in keep and not any(part in key.upper() for part in blocked)}
    result.update({
        "CUDA_VISIBLE_DEVICES": "",
        "ROCR_VISIBLE_DEVICES": "-1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUNBUFFERED": "1",
        "OMP_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
    })
    return result

def _run_command(command: Sequence[str], repo: Path, *, timeout_seconds: int, max_ram_mb: int):
    start = time.monotonic()
    before = os.times()
    def limits():
        try:
            memory = int(max_ram_mb) * 1024 * 1024
            resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
            resource.setrlimit(resource.RLIMIT_CPU, (int(timeout_seconds), int(timeout_seconds) + 2))
        except (ValueError, OSError):
            pass
    container = os.environ.get("VINCENT_EXTERNAL_CPU_CONTAINER")
    container_name = None
    try:
        if container:
            if not re.fullmatch(r"vincent-external-cpu:[a-z0-9._-]+", container):
                raise CodingEngineError("Unapproved CPU isolation image")
            container_name = "vincent-cpu-" + uuid.uuid4().hex
            # No runner environment, credentials, home, Docker socket, host PID
            # namespace, writable repository or network is exposed to generated code.
            docker_args = [
                "docker", "run", "--rm", "--name", container_name, "--pull", "never",
                "--network", "none", "--read-only", "--cap-drop", "ALL",
                "--security-opt", "no-new-privileges", "--user", "65534:65534",
                "--pids-limit", "128", "--memory", f"{int(max_ram_mb)}m",
                "--memory-swap", f"{int(max_ram_mb)}m", "--cpus", "2",
                "--tmpfs", "/tmp:rw,nosuid,nodev,size=512m", "--workdir", "/candidate",
                "--mount", f"type=bind,src={repo},dst=/candidate,readonly",
                "--env", "HOME=/tmp", "--env", "CUDA_VISIBLE_DEVICES=",
                "--env", "OMP_NUM_THREADS=2", "--env", "OPENBLAS_NUM_THREADS=2",
                "--env", "MKL_NUM_THREADS=2", "--env", "PYTHONDONTWRITEBYTECODE=1",
                "--env", "PYTEST_ADDOPTS=-p no:cacheprovider", container,
                "python3", *command[1:],
            ]
            proc = subprocess.run(docker_args, cwd=repo, env=_scrubbed_environment(), text=True,
                                  capture_output=True, timeout=max(1, int(timeout_seconds)))
        else:
            if os.environ.get("GITHUB_ACTIONS") == "true" and os.environ.get("VINCENT_REQUIRE_OS_SANDBOX") == "true":
                raise CodingEngineError("Required CPU isolation image not configured")
            proc = subprocess.run(
                list(command), cwd=repo, env=_scrubbed_environment(), text=True,
                capture_output=True, timeout=max(1, int(timeout_seconds)),
                preexec_fn=limits if os.name == "posix" else None,
            )
        timed_out = False
        stdout, stderr = proc.stdout, proc.stderr
        returncode = proc.returncode
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        stdout = exc.stdout or ""
        stderr = exc.stderr or ""
        if isinstance(stdout, bytes): stdout = stdout.decode("utf-8", "replace")
        if isinstance(stderr, bytes): stderr = stderr.decode("utf-8", "replace")
        returncode = -9
    finally:
        if container_name:
            subprocess.run(["docker", "rm", "-f", container_name], env=_scrubbed_environment(),
                           check=False, capture_output=True, timeout=15)
    after = os.times()
    try:
        peak_rss = int(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * 1024)
    except (AttributeError, OSError):
        peak_rss = 0
    return {
        "passed": returncode == 0 and not timed_out,
        "returncode": returncode,
        "timed_out": timed_out,
        "stdout_tail": _clean_text(stdout),
        "stderr_tail": _clean_text(stderr),
        "wall_seconds": round(time.monotonic() - start, 3),
        "cpu_seconds": None if container else round(max(0.0, (after.user - before.user) + (after.system - before.system)), 3),
        "peak_child_rss_bytes": peak_rss if not container else None,
        "os_isolation": "docker-network-none-read-only" if container else "local-subprocess",
    }

def _benchmark_measurement(result: dict) -> dict:
    if not result.get("passed"):
        return {"valid": False, "reason": "benchmark_command_failed"}
    for line in reversed(result.get("stdout_tail", "").splitlines()):
        try:
            payload = json.loads(line)
            if not isinstance(payload, dict):
                continue
            operations = float(payload["operations"])
            elapsed = float(payload["elapsed_seconds"])
            if operations < 0 or elapsed <= 0:
                continue
            value = {"valid": True, "operations": operations, "elapsed_seconds": elapsed,
                     "throughput_per_second": round(operations / elapsed, 6)}
            if "latency_ms" in payload:
                latency = float(payload["latency_ms"])
                if latency < 0:
                    continue
                value["latency_ms"] = latency
            return value
        except (ValueError, KeyError, TypeError):
            continue
    return {"valid": False, "reason": "benchmark_output_missing_operations_or_elapsed_seconds"}


def _pytest_counts(result):
    # pytest summary, not model assertions or candidate-emitted metrics.
    tail = result.get("stdout_tail", "") + "\n" + result.get("stderr_tail", "")
    lines = [l for l in tail.splitlines() if re.search(r"\b\d+ (?:passed|failed|skipped|error|xfailed|xpassed)\b", l)]
    if not lines:
        return None
    counts = {k: int(m.group(1)) if (m := re.search(r"\b(\d+) " + k + r"s?\b", lines[-1])) else 0
              for k in ("passed", "failed", "skipped", "error", "xfailed", "xpassed")}
    return counts if sum(counts.values()) > 0 else None


def research_outcome(baseline, candidate):
    """Repeated independent pytest parity and conservative measured improvement."""
    bc, cc = [_pytest_counts(x) for x in baseline], [_pytest_counts(x) for x in candidate]
    base_times = [x["wall_seconds"] for x in baseline]
    candidate_times = [x["wall_seconds"] for x in candidate]
    out = {"baseline_counts": bc, "candidate_counts": cc, "baseline_wall_seconds": base_times,
           "candidate_wall_seconds": candidate_times, "passed": False,
           "verdict": "INCONCLUSIVE"}
    if (len(bc) != 2 or len(cc) != 2 or any(x is None for x in bc+cc)
            or bc[0] != bc[1] or cc[0] != cc[1] or any(x["error"] for x in bc+cc)
            or any(x.get("timed_out") for x in baseline+candidate)
            or any(not x.get("passed") for x in candidate)
            or any(x.get("returncode") not in (0,1) for x in baseline)
            or sum(bc[0].values()) != sum(cc[0].values())
            or any(bc[0][k] != cc[0][k] for k in ("skipped","xfailed","xpassed"))):
        return out
    if bc[0]["failed"] > 0 and cc[0]["failed"] == 0 and all(x["returncode"] == 1 for x in baseline):
        out.update(passed=True, verdict="REPRODUCIBLE_REGRESSION_FIXED")
    elif all(x["passed"] for x in baseline) and bc[0] == cc[0]:
        # Conservative paired range comparison: no performance claim from one
        # noisy process or lower test count. This measures this test workload only.
        if min(base_times) > 0 and max(candidate_times) <= 0.90 * min(base_times):
            out.update(passed=True, verdict="MEASURED_TEST_WORKLOAD_SPEEDUP")
        else:
            out["verdict"] = "NO_VERIFIED_IMPROVEMENT"
    return out


def run_isolated_tests(
    repo: Path,
    patch: str,
    *,
    editable_paths: Sequence[str],
    base_sha: str,
    test_command: Sequence[str],
    benchmark_command: Sequence[str] | None = None,
    timeout_seconds: int = 360,
    max_ram_mb: int = 4096,
    research_experiment: bool = False,
) -> dict:
    """Baseline benchmark -> patch -> static checks -> independent tests -> candidate benchmark."""
    repo = Path(repo).resolve()
    def git(*args):
        return subprocess.run(["git", *args], cwd=repo, text=True, capture_output=True, check=False)
    head = git("rev-parse", "HEAD")
    if head.returncode or head.stdout.strip() != base_sha:
        raise CodingEngineError("Test checkout does not match candidate base SHA")
    if git("status", "--porcelain").stdout.strip():
        raise CodingEngineError("Test checkout must start clean")
    changed = validate_patch(patch, editable_paths)
    for relative in changed:
        target = repo / relative
        cursor = repo
        for part in PurePosixPath(relative).parts[:-1]:
            cursor = cursor / part
            if cursor.is_symlink():
                raise CodingEngineError(f"Symlink parent refused: {relative}")
        if target.is_symlink() or not target.resolve().is_relative_to(repo):
            raise CodingEngineError(f"Symlink or escaping path refused: {relative}")

    timeout_seconds = max(1, int(timeout_seconds))
    deadline = time.monotonic() + timeout_seconds
    def remaining():
        left = int(deadline - time.monotonic())
        if left <= 0:
            raise CodingEngineError("Total isolated verification budget exhausted")
        return left

    research_baselines = []
    if research_experiment:
        if list(test_command)[1:3] != ["-m", "pytest"]:
            raise CodingEngineError("Dynamic experiment requires independent pytest suite")
        for _ in range(2):
            research_baselines.append(_run_command(_validate_test_command(test_command, repo), repo,
                                                   timeout_seconds=remaining(), max_ram_mb=max_ram_mb))
        if git("status", "--porcelain").stdout.strip():
            raise CodingEngineError("Baseline changed immutable checkout")
        bcounts = [_pytest_counts(x) for x in research_baselines]
        if (None in bcounts or bcounts[0] != bcounts[1] or any(x["error"] for x in bcounts)
                or any(x["returncode"] not in (0,1) or x["timed_out"] for x in research_baselines)):
            return {"passed": False, "base_sha": base_sha, "changed_paths": changed,
                    "test": {"passed": False, "returncode": -1, "reason": "INDEPENDENT_BASELINE_UNAVAILABLE"},
                    "research_experiment": {"passed": False, "verdict": "INDEPENDENT_BASELINE_UNAVAILABLE",
                                            "baseline_counts": bcounts}, "benchmark": None}
    baseline = None
    baseline_measurement = None
    if benchmark_command:
        baseline = _run_command(_validate_test_command(benchmark_command, repo), repo,
                                timeout_seconds=remaining(), max_ram_mb=max_ram_mb)
        baseline_measurement = _benchmark_measurement(baseline)
        if git("status", "--porcelain").stdout.strip():
            raise CodingEngineError("Baseline benchmark modified the source checkout")
        if not baseline_measurement["valid"]:
            return {
                "passed": False,
                "base_sha": base_sha,
                "changed_paths": changed,
                "test": {"passed": False, "skipped": True, "reason": "baseline_benchmark_not_validated"},
                "benchmark": {"passed": False,
                              "baseline": {"execution": baseline, "measurement": baseline_measurement},
                              "candidate": None},
                "runner": {"cpu_count": os.cpu_count(), "cuda_visible_devices": "",
                           "credentials_present_in_child_env": False, "max_ram_mb": max_ram_mb,
                           "timeout_seconds": timeout_seconds},
            }

    check = subprocess.run(["git", "apply", "--check", "-"], cwd=repo, input=patch,
                           text=True, capture_output=True, check=False)
    if check.returncode:
        raise CodingEngineError("git apply --check failed: " + _clean_text(check.stderr))
    applied = subprocess.run(["git", "apply", "-"], cwd=repo, input=patch,
                             text=True, capture_output=True, check=False)
    if applied.returncode:
        raise CodingEngineError("git apply failed: " + _clean_text(applied.stderr))
    diff_check = git("diff", "--check")
    if diff_check.returncode:
        raise CodingEngineError("git diff --check failed")
    for relative in changed:
        if relative.endswith(".py"):
            source = (repo / relative).read_text(encoding="utf-8")
            validate_python_source(source, relative)
            old = git("show", f"{base_sha}:{relative}")
            validate_python_interfaces(source, old.stdout if old.returncode == 0 else None, relative, repo)

    tests = _run_command(_validate_test_command(test_command, repo), repo,
                         timeout_seconds=remaining(), max_ram_mb=max_ram_mb)
    experiment = None
    if research_experiment:
        research_candidates = [tests]
        if tests["passed"]:
            research_candidates.append(_run_command(_validate_test_command(test_command, repo), repo,
                                                    timeout_seconds=remaining(), max_ram_mb=max_ram_mb))
        # If initial candidate fails, preserve its real regression feedback for
        # the existing authorized CPU correction mechanism.
        if len(research_candidates) == 2:
            experiment = research_outcome(research_baselines, research_candidates)
        else:
            experiment = {"passed": False, "verdict": "CANDIDATE_REGRESSION_FAILED",
                          "baseline_counts": [_pytest_counts(x) for x in research_baselines]}
    candidate = None
    candidate_measurement = None
    benchmark = None
    if tests["passed"] and benchmark_command:
        candidate = _run_command(_validate_test_command(benchmark_command, repo), repo,
                                 timeout_seconds=remaining(), max_ram_mb=max_ram_mb)
        candidate_measurement = _benchmark_measurement(candidate)
        benchmark_passed = bool(candidate_measurement["valid"])
        baseline_rate = baseline_measurement["throughput_per_second"]
        candidate_rate = candidate_measurement.get("throughput_per_second")
        comparison = {
            "throughput_change_percent": round((candidate_rate / baseline_rate - 1.0) * 100.0, 4)
                if baseline_rate > 0 and candidate_rate is not None else None,
            "speedup_ratio": round(candidate_rate / baseline_rate, 6)
                if baseline_rate > 0 and candidate_rate is not None else None,
        }
        if (baseline_measurement.get("latency_ms") is not None
                and candidate_measurement.get("latency_ms") is not None):
            base_latency = baseline_measurement["latency_ms"]
            candidate_latency = candidate_measurement["latency_ms"]
            comparison["latency_change_percent"] = round(
                (candidate_latency / base_latency - 1.0) * 100.0, 4
            ) if base_latency > 0 else None
        benchmark = {
            "passed": benchmark_passed,
            "baseline": {"execution": baseline, "measurement": baseline_measurement},
            "candidate": {"execution": candidate, "measurement": candidate_measurement},
            "comparison": comparison,
        }
    elif benchmark_command:
        benchmark = {
            "passed": False,
            "baseline": {"execution": baseline, "measurement": baseline_measurement},
            "candidate": None,
            "comparison": None,
            "reason": "candidate_tests_failed",
        }

    return {
        "passed": tests["passed"] and (benchmark is None or benchmark["passed"]) and (experiment is None or experiment["passed"]),
        "research_experiment": experiment,
        "base_sha": base_sha,
        "changed_paths": changed,
        "test": tests,
        "benchmark": benchmark,
        "runner": {
            "cpu_count": os.cpu_count(),
            "cuda_visible_devices": "",
            "credentials_present_in_child_env": False,
            "max_ram_mb": max_ram_mb,
            "timeout_seconds": timeout_seconds,
            "verification_wall_seconds": round(timeout_seconds - max(0.0, deadline - time.monotonic()), 3),
        },
    }
