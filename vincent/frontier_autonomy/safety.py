"""Safety, isolation, and sandboxed execution guards for frontier autonomy."""
from __future__ import annotations

import ast
import json
import os
import resource
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

FORBIDDEN_IMPORTS = frozenset({
    "subprocess", "socket", "urllib", "requests", "http", "ftplib", "smtplib",
    "shutil", "ctypes", "multiprocessing", "webbrowser", "pickle", "marshal",
    "pty", "fcntl", "signal", "importlib", "runpy", "builtins",
})
FORBIDDEN_CALLS = frozenset({
    "eval", "exec", "compile", "__import__", "open", "input", "breakpoint",
    "system", "popen", "remove", "unlink", "rmdir", "rmtree",
})
FORBIDDEN_PATH_TOKENS = (
    "/Volumes/", "dbfs:", "databricks.com", "cloud.databricks", "databricks_token",
    "databricks_host", "vincent_checkpoints", ".env", "tokens/", "dapi",
)
SECRET_ENV_SUBSTRINGS = ("TOKEN", "SECRET", "KEY", "PASS", "AUTH", "CREDENTIAL", "COOKIE")


class SafetyViolation(RuntimeError):
    """Raised when a safety, isolation, or sandbox invariant fails."""


def assert_deployment_isolated(repo_root: Path) -> None:
    """Verify vercel.json blocks git deployments on this branch."""
    vj = Path(repo_root) / "vercel.json"
    if not vj.is_file():
        raise SafetyViolation("vercel.json missing")
    cfg = json.loads(vj.read_text(encoding="utf-8"))
    if cfg.get("git", {}).get("deploymentEnabled") is not False:
        raise SafetyViolation("vercel.json git.deploymentEnabled must be False")


def assert_cpu_only_public_env() -> None:
    """Refuse GPU, Databricks, or private-volume execution."""
    cuda_vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if cuda_vis not in ("", "-1"):
        raise SafetyViolation(f"CUDA_VISIBLE_DEVICES must be empty for CPU-only engine, got {cuda_vis!r}")
    for key in ("DATABRICKS_HOST", "DATABRICKS_TOKEN", "DATABRICKS_RUNTIME_VERSION"):
        if os.environ.get(key):
            raise SafetyViolation(f"Forbidden Databricks environment variable detected: {key}")
    try:
        import torch  # noqa: WPS433
        if torch.cuda.is_available():
            raise SafetyViolation("CUDA device visible inside CPU-only frontier engine")
    except ImportError:
        pass


def assert_no_private_references(payload: object) -> None:
    """Ensure serialized experiment specs/results never reference private paths."""
    raw = json.dumps(payload, sort_keys=True) if not isinstance(payload, str) else payload
    low = raw.lower()
    for token in FORBIDDEN_PATH_TOKENS:
        if token.lower() in low:
            raise SafetyViolation(f"Forbidden private path token in public payload: {token}")


def validate_sandbox_python(source: str, *, max_bytes: int = 16384) -> Tuple[bool, List[str]]:
    """Static AST allowlist check for synthesized/patched code snippets."""
    if len(source.encode("utf-8")) > max_bytes:
        return False, ["source exceeds max_bytes"]
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return False, [f"syntax error: {exc.msg} at line {exc.lineno}"]
    issues: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in FORBIDDEN_IMPORTS:
                    issues.append(f"forbidden import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in FORBIDDEN_IMPORTS:
                issues.append(f"forbidden import-from: {node.module}")
        elif isinstance(node, ast.Call):
            fn = node.func
            name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
            if name in FORBIDDEN_CALLS:
                issues.append(f"forbidden call: {name}")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__") and node.attr.endswith("__"):
            if node.attr not in ("__name__", "__main__"):
                issues.append(f"forbidden dunder access: {node.attr}")
    return (len(issues) == 0), issues


def scrubbed_env(extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """Strip all credentials/tokens before invoking sandboxed subprocesses."""
    env: Dict[str, str] = {}
    for k, v in os.environ.items():
        ku = k.upper()
        if any(tok in ku for tok in SECRET_ENV_SUBSTRINGS):
            continue
        env[k] = v
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["VINCENT_CPU_PROFILE"] = os.environ.get("VINCENT_CPU_PROFILE", "github-public")
    env["OMP_NUM_THREADS"] = os.environ.get("OMP_NUM_THREADS", "1")
    env["MKL_NUM_THREADS"] = os.environ.get("MKL_NUM_THREADS", "1")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if extra:
        env.update(extra)
    return env


def run_in_sandbox(
    code: str,
    *,
    cwd: Path,
    timeout_s: float = 30.0,
    max_ram_mb: int = 2048,
    max_cpu_s: int = 30,
    args: Sequence[str] = (),
    validate_ast: bool = True,
) -> Dict[str, object]:
    """Execute Python code in an isolated, secret-scrubbed, resource-bounded subprocess."""
    if validate_ast:
        ok, issues = validate_sandbox_python(code)
        if not ok:
            return {"ok": False, "returncode": -1, "stdout": "", "stderr": "", "issues": issues, "error": "AST_REJECTED"}

    def _limits() -> None:
        ram_bytes = int(max_ram_mb) * 1024 * 1024
        try:
            soft, hard = resource.getrlimit(resource.RLIMIT_AS)
            cap = ram_bytes if hard == resource.RLIM_INFINITY else min(ram_bytes, hard)
            resource.setrlimit(resource.RLIMIT_AS, (cap, hard))
        except (ValueError, OSError):
            pass
        try:
            soft, hard = resource.getrlimit(resource.RLIMIT_CPU)
            cap = int(max_cpu_s) if hard == resource.RLIM_INFINITY else min(int(max_cpu_s), hard)
            resource.setrlimit(resource.RLIMIT_CPU, (cap, hard))
        except (ValueError, OSError):
            pass

    cmd = [sys.executable, "-c", code, *args]
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            env=scrubbed_env(),
            capture_output=True,
            text=True,
            timeout=max(1.0, float(timeout_s)),
            preexec_fn=_limits if os.name == "posix" else None,
        )
        return {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "stdout": proc.stdout[-4000:],
            "stderr": proc.stderr[-4000:],
            "issues": [],
            "error": None if proc.returncode == 0 else "NONZERO_EXIT",
        }
    except subprocess.TimeoutExpired:
        return {"ok": False, "returncode": -9, "stdout": "", "stderr": "", "issues": [], "error": "TIMEOUT"}
