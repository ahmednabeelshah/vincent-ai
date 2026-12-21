"""Sanitized, structured execution evidence; never retain raw model output or argv."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import time


class CodingError(RuntimeError):
    pass


class DiagnosticJournal(list):
    """Atomically retain sanitized process-stage evidence independently of final result."""
    def __init__(self, path=None):
        super().__init__()
        self.path = Path(path) if path else None
        self.flush()

    def flush(self):
        if self.path is not None:
            temporary = self.path.with_suffix(".tmp")
            temporary.write_text(json.dumps(list(self), indent=2) + "\n", encoding="utf-8")
            os.replace(temporary, self.path)

    def append(self, item):
        super().append(item)
        self.flush()


def _process_diagnostic(stage: str, cycle: int, elapsed: float, *, status: str,
                        stdout=None, stderr=None, returncode=None, timeout=None) -> dict:
    """Record process evidence without retaining argv, prompts, or model transcripts."""
    def decode(value):
        if isinstance(value, bytes):
            return value.decode("utf-8", errors="replace")
        return value or ""
    out, err = decode(stdout), decode(stderr)
    combined = (out + "\n" + err).lower()
    patterns = {
        "context_limit": ("context window", "context length", "context size", "too many tokens"),
        "connection": ("connection refused", "connection error", "failed to connect"),
        "memory": ("out of memory", "cannot allocate memory"),
        "edit_format": ("search/replace", "did not match", "malformed"),
        "model_error": ("litellm", "ollama error", "api error"),
        "test_failure": ("failed", "assertionerror", "traceback"),
    }
    signatures = []
    for line in (out + "\\n" + err).splitlines():
        # Keep only a pytest test function and exception class; discard assertion
        # values, paths, transcripts, and arbitrary process output.
        failed = re.search(r"\\bFAILED\\s+[^\\s:]+(?:::[^\\s:]+)*::(test_[A-Za-z0-9_]+)\\s+-\\s+([A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception))", line)
        exception = re.search(r"^\\s*(?:E\\s+)?([A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception))(?::|$)", line)
        if failed:
            signatures.append({"test": failed.group(1), "exception": failed.group(2).rsplit(".",1)[-1]})
        elif exception:
            signatures.append({"exception": exception.group(1).rsplit(".",1)[-1]})
    result = {
        "stage": stage, "cycle": cycle, "status": status,
        "elapsed_seconds": round(elapsed, 3), "returncode": returncode,
        "timeout_seconds": timeout, "stdout_bytes": len(out.encode("utf-8")),
        "stderr_bytes": len(err.encode("utf-8")),
        "signals": [name for name, words in patterns.items() if any(word in combined for word in words)],
        "failure_signatures": list(dict.fromkeys(tuple(sorted(x.items())) for x in signatures))[:20],
        "token_reports": [{"sent": a, "received": b} for a, b in re.findall(
            r"tokens:\\s*([0-9.,]+k?) sent,\\s*([0-9.,]+k?) received", combined)][:20],
    }
    if status == "timeout": result["failure_category"] = "deadline_exceeded"
    elif status not in {"passed", "started"} and stage in {"tests", "independent_tests"}:
        result["failure_category"] = "independent_test_failure"
    elif status not in {"passed", "started"} and stage == "diff_check":
        result["failure_category"] = "whitespace_or_patch_integrity_failure"
    elif status not in {"passed", "started"}:
        result["failure_category"] = stage + "_process_failure"
    return result


def observed_run(runner, args, cwd, timeout, env, diagnostics, stage, cycle):
    started = time.monotonic()
    diagnostics.append({"stage": stage, "cycle": cycle, "status": "started", "timeout_seconds": timeout})
    try:
        p = runner(args, cwd, timeout, env)
    except subprocess.TimeoutExpired as exc:
        diagnostics.append(_process_diagnostic(stage, cycle, time.monotonic() - started,
                           status="timeout", stdout=exc.stdout, stderr=exc.stderr, timeout=timeout))
        raise CodingError(f"{stage} timed out after {timeout} seconds") from None
    except OSError as exc:
        diagnostics.append(_process_diagnostic(stage, cycle, time.monotonic() - started,
                           status=type(exc).__name__))
        raise CodingError(f"{stage} could not start ({type(exc).__name__})") from None
    diagnostics.append(_process_diagnostic(stage, cycle, time.monotonic() - started,
                       status="passed" if p.returncode == 0 else "failed",
                       stdout=p.stdout, stderr=p.stderr, returncode=p.returncode, timeout=timeout))
    return p


