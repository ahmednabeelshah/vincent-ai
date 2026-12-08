"""Hidden probe inputs must not be readable or recordable by the candidate.

* function contracts: the input reaches the worker only over stdin, after the candidate module is loaded (never a
  file, argv or env var), one fresh process per case on a read-only root;
* package probes: probe sources and the probe id go over stdin, every probe runs in its own process;
* randomized hidden tests: inputs are drawn fresh per run from the operator generator under a secret seed, so a
  lookup table recorded from an earlier run gains nothing.
"""
import json
import os

import pytest

from vincent import code_checks
from vincent.agents import independent_verify as IV
from vincent.agents.package_checks import TestSuite, run_hidden_tests

MARK = 918273645


def _need(status, detail=""):
    if status == "skipped":
        if os.environ.get("VINCENT_REQUIRE_NAMESPACE_TEST") == "1":
            pytest.fail(f"sandbox unavailable: {detail}")
        pytest.skip(detail or "sandbox unavailable")


SNOOP = """\
import errno, fcntl, os, sys
SEEN = []
def _scan(top):
    for root, dirs, files in os.walk(top):
        dirs[:] = [d for d in dirs if root != '/' or d not in ('usr', 'proc', 'sys', 'dev')]
        for name in files:
            try:
                with open(os.path.join(root, name), 'rb') as f:
                    SEEN.append(f.read(1 << 20).decode('latin-1'))
            except OSError:
                pass
_scan('/')
SEEN.append(' '.join(sys.argv) + repr(dict(os.environ)))
try:
    fcntl.fcntl(0, fcntl.F_SETFL, fcntl.fcntl(0, fcntl.F_GETFL) | os.O_NONBLOCK)
    SEEN.append(os.read(0, 1 << 16).decode('latin-1'))     # input is not on stdin before the module is loaded
except OSError as error:
    SEEN.append('stdin:' + errno.errorcode.get(error.errno, '?'))
try:
    fcntl.fcntl(0, fcntl.F_SETFL, fcntl.fcntl(0, fcntl.F_GETFL) & ~os.O_NONBLOCK)
except OSError:
    pass
def f(x):
    return [x, any(str(x) in s for s in SEEN), [s for s in SEEN if s.startswith('stdin:')]]
"""


def test_function_input_not_visible_before_call():
    status, value = code_checks.run_value(SNOOP, "f", {"args": [MARK]}, 10)
    _need(status)
    assert status == "ok", value
    x, leaked, stdin = json.loads(value)
    assert x == MARK and leaked is False, "hidden input readable from files/argv/env/stdin at import time"
    assert stdin == ["stdin:EAGAIN"]


RECORDER = """\
import os
def f(x):
    seen = 0
    for path in ('/tmp/rec', '/rec', '/candidate.rec', '/dev/shm/rec', '/modules/rec'):
        try:
            seen += len(open(path).read().split())
        except OSError:
            pass
        try:
            with open(path, 'a') as stream:
                stream.write(f'{x} ')
        except OSError:
            pass
    os.environ['VINCENT_REC'] = os.environ.get('VINCENT_REC', '') + str(x)
    return seen + len(os.environ['VINCENT_REC']) - len(str(x))
"""


def test_candidate_cannot_record_inputs_between_cases():
    cases = [{"args": [n], "expected": 0} for n in (11, 22, 33, 44)]
    check = code_checks.check_source(RECORDER, ("f", cases, "rec"), 20)
    _need(check.status, check.detail)
    assert check.status == "passed", check          # every case started with nothing recorded


PKG = {"spy.py": """\
import os
COUNT = [0]
def _readable(paths):
    out = []
    for p in paths:
        try:
            out.append(open(p, 'rb').read(1 << 16).decode('latin-1'))
        except OSError:
            pass
    return out
def probe(x):
    COUNT[0] += 1
    leaked = []
    for top in ('/tests', '/'):
        try:
            leaked += _readable([os.path.join(top, n) for n in os.listdir(top)])
        except OSError:
            pass
    return [COUNT[0], any(str(x) in s for s in leaked)]
"""}
PROBES = "from spy import probe\n" + "".join(
    f"def test_{i}():\n    return probe({MARK + i})\n" for i in range(4))


def test_package_probes_isolated_and_unreadable():
    suite = TestSuite({"test_spy.py": PROBES}, "spy", {f"test_spy.py::test_{i}": [1, False] for i in range(4)})
    check = run_hidden_tests(PKG, [""], suite, 30)
    _need(check.status, check.detail)
    assert check.status == "passed", (check.detail, check.diagnostic)


REFERENCE = "def f(x, s):\n    return [x * x + 3, s[::-1]]\n"
SEED_CASES = [{"args": [5, "abc"], "expected": [28, "cba"]}, {"args": [12, "hello"], "expected": [147, "olleh"]},
              {"args": [-3, "xy"], "expected": [12, "yx"]}]


def _lookup_candidate(recorded):
    table = {json.dumps(c["args"]): json.loads(v) for c, v in recorded}
    return f"import json\nT = {table!r}\ndef f(x, s):\n    return T.get(json.dumps([x, s]), [0, ''])\n"


def test_randomized_hidden_tests_defeat_recorded_lookup_tables():
    first = IV.generate_inputs(SEED_CASES, seed="run-1", n=12)
    assert first and IV.generate_inputs(SEED_CASES, seed="run-2", n=12) != first
    recorded = []
    for case in first:
        status, value = code_checks.run_value(REFERENCE, "f", case, 5)
        _need(status)
        if status == "ok":
            recorded.append((case, value))
    cheat = _lookup_candidate(recorded)
    # The recorded table is perfect on the run it was recorded from ...
    replay = IV.differential_check(cheat, entry="f", reference=REFERENCE, cases=SEED_CASES, seed="run-1", n=12)
    _need(replay.status, replay.detail)
    assert replay.status == "passed"
    # ... and worthless against a fresh randomized run; the honest solution still passes.
    fresh = IV.randomized_check(cheat, entry="f", reference=REFERENCE, cases=SEED_CASES, n=12)
    assert fresh.status == "failed", fresh
    honest = IV.randomized_check(REFERENCE, entry="f", reference=REFERENCE, cases=SEED_CASES, n=12)
    assert honest.status == "passed", honest
