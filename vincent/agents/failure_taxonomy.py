"""Reliable failure taxonomy for sandbox / debugging diagnostics.

Maps the trusted, already-sanitised outputs of ``code_checks.check_source`` (``Check.diagnostic``), package
hidden-test checks (``package_checks``), the debugging loop's ``structured_feedback`` and the experience store's
``sanitize_failure`` dicts onto ONE closed set of classes:

    passed          the trusted check passed
    syntax          the candidate does not parse (or raised SyntaxError/IndentationError at import)
    wrong_result    ran to completion, result differs from the independent expected value / hidden test
    exception       raised a (non-resource) exception; ``exception_type`` carries the validated type name
    timeout         wall-clock limit or execution budget exhausted
    resource        killed by a signal (rlimit CPU / file size / OOM kill / segfault) or MemoryError/RecursionError
    invalid_output  produced no / non-JSON result, missing hidden-test results, or an invalid module set / path
    forged          the candidate wrote a fake sandbox diagnostic (exit code reserved for the worker)
    unsupported     the check could not run: no contract, isolation unavailable, size limits, capacity
    unknown         anything else (a crash with no recognised cause)

The classifier only looks at structured fields and the fixed ``Check.detail`` strings produced by Vincent's own
checkers; it never needs (and never sees) hidden inputs or expected values. Unknown field values never escape
into the result: ``exception_type`` is kept only if it is a valid identifier of at most 64 characters.
"""
from __future__ import annotations

import re
import signal
from dataclasses import asdict, dataclass
from typing import Any, Optional

CLASSES = ("passed", "syntax", "wrong_result", "exception", "timeout", "resource", "invalid_output", "forged",
           "unsupported", "unknown")
RESOURCE_EXCEPTIONS = frozenset({"MemoryError", "RecursionError", "OverflowError"})
SYNTAX_EXCEPTIONS = frozenset({"SyntaxError", "IndentationError", "TabError"})
RESOURCE_SIGNALS = frozenset(int(getattr(signal, n)) for n in ("SIGKILL", "SIGXCPU", "SIGXFSZ", "SIGSEGV", "SIGBUS")
                             if hasattr(signal, n))
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}")
_UNSUPPORTED = ("isolation unavailable", "no independent test contract", "exceeds the size limit", "exceeds limits",
                "capacity exhausted", "expected one python implementation", "source exceeds")
_INVALID = ("invalid isolated module set", "invalid snapshot path", "did not return a json result")


@dataclass(frozen=True)
class FailureClass:
    cls: str
    exception_type: str = ""
    detail: str = ""

    def to_json(self) -> dict:
        return {k: v for k, v in asdict(self).items() if v}


def _exc(name: Any) -> str:
    return name if isinstance(name, str) and _IDENT.fullmatch(name) else ""


def _from_exception(name: str) -> FailureClass:
    if name in SYNTAX_EXCEPTIONS:
        return FailureClass("syntax", name)
    if name in RESOURCE_EXCEPTIONS:
        return FailureClass("resource", name)
    if name in ("AssertionError",):
        return FailureClass("wrong_result", name)
    return FailureClass("exception", name)


def classify(status: Optional[str] = None, detail: str = "", diagnostic: Optional[dict] = None) -> FailureClass:
    """Classify one trusted check outcome (see module docstring)."""
    d = diagnostic if isinstance(diagnostic, dict) else {}
    low = (detail or "").lower()
    if status == "passed":
        return FailureClass("passed")
    if status == "skipped":
        if "budget" in low:
            return FailureClass("timeout", detail="execution budget exhausted")
        return FailureClass("unsupported", detail=next((u for u in _UNSUPPORTED if u in low), "skipped"))
    if "syntax" in low:
        return FailureClass("syntax", "SyntaxError")
    if any(s in low for s in _INVALID) and not d:
        return FailureClass("invalid_output", detail=next(s for s in _INVALID if s in low))
    if "timed out" in low and not d:
        return FailureClass("timeout")
    failure = d.get("failure")
    if failure == "forged_diagnostic":
        return FailureClass("forged", detail="candidate wrote a fake sandbox diagnostic")
    if failure == "timeout":
        return FailureClass("timeout")
    if failure == "wrong_result":
        return FailureClass("wrong_result")
    if failure == "invalid_result":
        return FailureClass("invalid_output", _exc(d.get("exception")), "result not JSON-serialisable")
    if failure == "exception":
        return _from_exception(_exc(d.get("exception") or d.get("exception_type")))
    if failure == "crash":
        sig = d.get("signal")
        if isinstance(sig, int) and not isinstance(sig, bool) and sig in RESOURCE_SIGNALS:
            return FailureClass("resource", detail=f"signal {sig}")
        if isinstance(sig, int) and not isinstance(sig, bool):
            return FailureClass("unknown", detail=f"signal {sig}")
        return FailureClass("unknown", detail="abnormal exit")
    if "failed" in d and "exceptions" in d:                      # package hidden tests
        kinds = [k for k in d.get("exceptions") or [] if isinstance(k, str)]
        if "Missing" in kinds:
            return FailureClass("invalid_output", detail="hidden-test results missing")
        real = [k for k in kinds if k not in ("WrongResult", "AssertionError")]
        if not real:
            return FailureClass("wrong_result")
        ranked = sorted((_from_exception(_exc(k) or "Error") for k in real),
                        key=lambda c: ("syntax", "resource", "exception").index(c.cls) if c.cls in
                        ("syntax", "resource", "exception") else 3)
        return ranked[0]
    # structured_feedback / sanitize_failure shapes
    if d.get("exception_type"):
        return _from_exception(_exc(d["exception_type"]))
    if d.get("stop_reason") in ("budget",):
        return FailureClass("timeout", detail="debug budget exhausted")
    if status == "failed":
        return FailureClass("unknown")
    return FailureClass("unknown")


def classify_check(check) -> FailureClass:
    return classify(getattr(check, "status", None), getattr(check, "detail", "") or "", getattr(check, "diagnostic", None))


def classify_failure_dict(failure: Optional[dict]) -> FailureClass:
    """Classify a ``structured_feedback`` / ``sanitize_failure`` dict (keys failure, exception_type, ...)."""
    f = dict(failure or {})
    status = f.get("status") if f.get("status") in ("passed", "failed", "skipped") else "failed"
    diag = {"failure": f.get("failure"), "exception": f.get("exception_type"),
            "exception_type": f.get("exception_type"), "stop_reason": f.get("stop_reason"),
            "signal": f.get("signal")}
    if "failed_tests" in f:
        diag.update(failed=f["failed_tests"], exceptions=f.get("exception_types") or [])
    return classify(status, str(f.get("summary") or ""), {k: v for k, v in diag.items() if v is not None})
