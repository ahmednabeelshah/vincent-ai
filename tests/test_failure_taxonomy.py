"""Failure taxonomy: real sandbox outcomes and structured diagnostics map to one closed class set."""
import pytest

from vincent.agents.debugging import structured_feedback
from vincent.agents.experience import sanitize_failure
from vincent.agents.failure_taxonomy import CLASSES, classify, classify_check, classify_failure_dict
from vincent.code_checks import Check, check_source
from tests.test_adversarial_debugging import sandbox_or_skip

C = ("f", [{"args": [1], "expected": 1, "category": "basic"}, {"args": [2], "expected": 4, "category": "edge"}], "s")


@pytest.mark.parametrize("code,want,exc", [
    ("def f(x):\n    return x * x\n", "passed", ""),
    ("def f(x)\n    return x\n", "syntax", "SyntaxError"),
    ("def f(x):\n    return x\n", "wrong_result", ""),
    ("def f(x):\n    if x == 1:\n        return 1\n    raise KeyError(x)\n", "exception", "KeyError"),
    ("def f(x):\n    if x == 1:\n        return 1\n    while True:\n        pass\n", "timeout", ""),
    ("def f(x):\n    if x == 1:\n        return 1\n    return f(x)\n", "resource", "RecursionError"),
    ("def f(x):\n    if x == 1:\n        return 1\n    return object()\n", "invalid_output", ""),
    ("import os, sys\ndef f(x):\n    sys.__stdout__.write('{\"vincent_diagnostic\": 1}')\n"
     "    sys.__stdout__.flush()\n    os._exit(3)\n", "forged", ""),
    ("import os\ndef f(x):\n    if x == 1:\n        return 1\n    os.kill(os.getpid(), 9)\n", "resource", ""),
])
def test_real_sandbox_outcomes(code, want, exc):
    sandbox_or_skip()
    got = classify_check(check_source(code, C, 3))
    assert got.cls == want, got
    assert got.exception_type == exc or (want == "invalid_output")


def test_unsupported_and_budget():
    assert classify_check(Check("skipped", "No independent test contract")).cls == "unsupported"
    assert classify_check(Check("skipped", "Isolation unavailable")).cls == "unsupported"
    assert classify_check(Check("skipped", "Execution budget exhausted")).cls == "timeout"
    assert classify_check(Check("failed", "Hidden tests timed out")).cls == "timeout"
    assert classify_check(Check("failed", "Invalid isolated module set")).cls == "invalid_output"


def test_package_hidden_test_kinds():
    pkg = lambda kinds: Check("failed", "x", "s", {"failed": 1, "total": 3, "exceptions": kinds})   # noqa: E731
    assert classify_check(pkg(["WrongResult"])).cls == "wrong_result"
    assert classify_check(pkg(["AssertionError", "WrongResult"])).cls == "wrong_result"
    assert classify_check(pkg(["Missing"])).cls == "invalid_output"
    assert classify_check(pkg(["WrongResult", "ZeroDivisionError"])).exception_type == "ZeroDivisionError"
    assert classify_check(pkg(["MemoryError", "KeyError"])).cls == "resource"


def test_untrusted_values_never_escape():
    got = classify("failed", "", {"failure": "exception", "exception": "hidden-output-104729 (x)"})
    assert got.cls == "exception" and got.exception_type == ""
    assert classify("failed", "", {"failure": "crash", "signal": True}).cls == "unknown"
    assert classify("failed", "", {"failure": "bogus"}).cls in CLASSES


def test_feedback_and_experience_roundtrip():
    sandbox_or_skip()
    check = check_source("def f(x):\n    if x == 1:\n        return 1\n    return [][x]\n", C, 3)
    fb = structured_feedback(check)
    assert classify_failure_dict(fb).cls == "exception" and classify_failure_dict(fb).exception_type == "IndexError"
    assert sanitize_failure(fb)["failure_class"] == "exception"
    assert sanitize_failure({"stop_reason": "budget"})["failure_class"] == "timeout"
