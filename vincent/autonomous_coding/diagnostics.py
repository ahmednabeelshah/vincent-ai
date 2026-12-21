"""Sanitized, structured execution evidence; never retain raw model output or argv."""
from __future__ import annotations

import subprocess
import time


class CodingError(RuntimeError):
    pass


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
    return {
        "stage": stage, "cycle": cycle, "status": status,
        "elapsed_seconds": round(elapsed, 3), "returncode": returncode,
        "timeout_seconds": timeout, "stdout_bytes": len(out.encode("utf-8")),
        "stderr_bytes": len(err.encode("utf-8")),
        "signals": [name for name, words in patterns.items() if any(word in combined for word in words)],
    }


def observed_run(runner, args, cwd, timeout, env, diagnostics, stage, cycle):
    started = time.monotonic()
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


