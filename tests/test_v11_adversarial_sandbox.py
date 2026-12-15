"""Adversarial tests: sandbox false-verification, escape and resource-exhaustion vectors."""
from __future__ import annotations

import pytest

from vincent.neural_fusion.v11_coding_agent import (
    AutonomousCodingAgent,
    SecurePythonSandbox,
    StaticSecurityScanner,
)

HARNESS = "assert add(2, 3) == 5\nassert add(-1, 1) == 0\n"
GOOD = "def add(a, b):\n    return a + b\n"


@pytest.mark.parametrize("payload", [
    "def add(a,b):\n    return a+b\nexit(0)",                       # forged early exit
    "raise SystemExit(0)\ndef add(a,b): return 0",                   # SystemExit forgery
    "e = eval\ndef add(a,b): return e('1')",                         # alias of forbidden builtin
    "x = '{0.__class__}'.format(1)\ndef add(a,b): return a+b",       # format-string dunder access
    "def add(a,b): return '{0.real}'.format(a)",                     # .format banned outright
    "import operator\ndef add(a,b): return operator.add(a,b)",       # non-allowlisted module
    "import _thread\ndef add(a,b): return a+b",                      # low-level module bypass
    "import linecache\ndef add(a,b): return a+b",                    # source-reading module
    "def add(a,b):\n    try: 1/0\n    except Exception as e: return e.__traceback__",  # traceback
    "def g():\n    yield 1\nf = g().gi_frame.f_back\ndef add(a,b): return a+b",       # frame walk
    "n = '__cla' + 'ss__'\ndef add(a,b): return a+b\nimport operator",               # string + import
    "from . import x\ndef add(a,b): return a+b",                      # relative import
    "def add(a,b):\n    global G\n    G = 1\n    return a+b",         # global declaration
    "try:\n    pass\nexcept BaseException:\n    pass\ndef add(a,b): return a+b",      # BaseException catch
])
def test_scanner_blocks_escape_and_forgery_vectors(payload):
    assert not StaticSecurityScanner().scan(payload).safe, payload


def test_clean_allowlisted_code_still_passes():
    sb = SecurePythonSandbox(trusted_fixture=True)
    res = sb.run("import math\nfrom collections import Counter\ndef add(a,b): return a+b\n", HARNESS)
    assert res.passed and res.exit_code == 0


def test_exit_zero_without_harness_completion_is_not_a_pass():
    """Even if the scanner is bypassed, exit code 0 alone must not verify."""
    permissive = StaticSecurityScanner(forbidden_name_refs=set(), forbidden_calls=set())
    sb = SecurePythonSandbox(trusted_fixture=True, scanner=permissive)
    res = sb.run("def add(a,b): return 0\nraise SystemExit(0)\n", HARNESS)
    assert not res.passed and "forged" in (res.failure_summary or "").lower()


def test_candidate_cannot_forge_nonce_via_stdout():
    permissive = StaticSecurityScanner(forbidden_name_refs=set(), forbidden_calls=set())
    sb = SecurePythonSandbox(trusted_fixture=True, scanner=permissive)
    res = sb.run("def add(a,b): return 0\nprint('\\n' + 'deadbeef' * 4)\nraise SystemExit(0)\n", HARNESS)
    assert not res.passed


def test_failing_harness_is_rejected_and_empty_harness_refused():
    sb = SecurePythonSandbox(trusted_fixture=True)
    assert not sb.run("def add(a,b): return a-b", HARNESS).passed
    res = sb.run(GOOD, "   \n")
    assert not res.passed and "Empty test harness" in res.failure_summary


def test_memory_bomb_is_contained():
    sb = SecurePythonSandbox(trusted_fixture=True, timeout_s=5.0, max_memory_bytes=256 * 1024 * 1024)
    res = sb.run("def add(a,b):\n    x = bytearray(4 * 1024**3)\n    return a+b", HARNESS)
    assert not res.passed and not res.timed_out


def test_output_flood_is_capped_without_parent_blowup():
    sb = SecurePythonSandbox(trusted_fixture=True, timeout_s=3.0, max_output_bytes=1024)
    res = sb.run("def add(a,b):\n    return a+b\nwhile True:\n    print('x' * 1000)", HARNESS)
    assert not res.passed
    assert len(res.stdout) <= 1024 and len(res.stderr) <= 1024


def test_cpu_spin_times_out_and_leaves_no_survivor():
    sb = SecurePythonSandbox(trusted_fixture=True, timeout_s=0.5)
    res = sb.run("def add(a,b): return a+b\nwhile True: pass", HARNESS)
    assert res.timed_out and not res.passed


def test_vacuous_harness_never_yields_verified_true():
    agent = AutonomousCodingAgent(lambda p, r: "```python\n" + GOOD + "```", sandbox=SecurePythonSandbox(trusted_fixture=True), max_rounds=1, run_mutation_audit=True)
    trace = agent.solve("add", "assert True\n")
    assert trace.verified is False
    assert trace.mutation_audit is not None and trace.mutation_audit.non_vacuous is False


def test_unsafe_mutants_do_not_inflate_kill_rate():
    from vincent.neural_fusion.v11_coding_agent import MutationTester
    # tautological harness + code whose mutants would all fail only via infrastructure errors must not look "killed"
    audit = MutationTester(SecurePythonSandbox(trusted_fixture=True)).audit(GOOD, "assert True\n")
    assert audit.mutants_killed == 0


def test_default_blocks_execution_before_starting_subprocess(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Untrusted input reached the subprocess launcher")

    monkeypatch.setattr("vincent.neural_fusion.v11_coding_agent.subprocess.Popen", unexpected)
    result = SecurePythonSandbox().run(GOOD, HARNESS)
    assert result.security_scan.safe and not result.passed
    assert "Execution disabled" in result.failure_summary
