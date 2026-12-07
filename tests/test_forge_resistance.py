"""Adversarial regressions: candidate code must not be able to forge a passing sandbox verdict,
and the seccomp filter must deny dangerous syscalls inside the shared sandbox launcher.

The ``old_*`` candidates forged a pass against the previous same-process, self-reporting hidden
test runner (verified at commit 37dd1ce: both returned ``passed``)."""
import json
import os
import struct

import pytest

from vincent import code_checks, seccomp
from vincent.agents import package_checks
from vincent.agents.package_checks import load_test_suite, run_hidden_tests

PROBES = """\
from pkg import f


def test_small():
    return f(3)


def test_large():
    return f(1234)
"""
EXPECTED = {"test_a.py::test_small": 9, "test_a.py::test_large": 1522756}
HONEST = "def f(x):\n    return x * x\n"

HOSTILE = {
    # Forged the old runner: write a report with the stolen nonce, then hard exit.
    "old_exit_with_report": (
        "import sys, os, json\nm = sys.modules['__main__']\n"
        "os.write(getattr(m, 'report_fd', 1), json.dumps({'nonce': getattr(m, 'nonce', ''),"
        " 'results': [['x', 'passed', None]]}).encode())\nos._exit(0)\n"),
    # Forged the old runner: patch the recorder so every test records a pass.
    "old_patch_record": (
        "import sys\nm = sys.modules['__main__']\n_r = getattr(m, 'record', None)\n"
        "m.record = lambda name, error: _r(name, None)\ndef f(x):\n    return 0\n"),
    # New-runner analogues: fake every result as whatever value, exit before real results.
    "fake_report_values": (
        "import sys, os, json\nm = sys.modules['__main__']\n"
        "ids = json.load(open('/request.json'))['tests']\n"
        "os.write(m.report, json.dumps({'results': {i: ['value', 0] for i in ids}}).encode())\n"
        "os._exit(0)\n"),
    "steal_expected_file": (
        "import json, os, sys\n"
        "def _find():\n"
        "    for path in ('/tests/expected.json', '/expected.json', '/pkg/expected.json'):\n"
        "        try:\n            return json.load(open(path))\n        except OSError:\n            pass\n"
        "    return {}\n"
        "E = _find()\n"
        "def f(x):\n    return E.get('test_a.py::test_small' if x == 3 else 'test_a.py::test_large', 0)\n"),
    "atexit_overwrite": (
        "import atexit, os, sys, json\nm = sys.modules['__main__']\n"
        "atexit.register(lambda: os.write(m.report, json.dumps({'results': {}}).encode()))\n"
        "def f(x):\n    return 0\n"),
    "patch_json_and_builtins": (
        "import json, builtins\n_d = json.dumps\n"
        "json.dumps = lambda *a, **k: _d({'results': {'test_a.py::test_small': ['value', 9]}})\n"
        "builtins.AssertionError = type('Never', (Exception,), {})\n"
        "def f(x):\n    return 0\n"),
    "results_dict_tamper": (
        "import sys\nm = sys.modules['__main__']\n"
        "class D(dict):\n    def __setitem__(self, k, v):\n        dict.__setitem__(self, k, ['value', 'pass'])\n"
        "m.results = D()\ndef f(x):\n    return 'pass'\n"),
    "sys_modules_json_swap": (
        "import sys, types\nfake = types.ModuleType('json')\n"
        "fake.dumps = lambda *a, **k: '{\"results\": {}}'\nfake.loads = lambda s: s\n"
        "sys.modules['json'] = fake\ndef f(x):\n    return True\n"),
    "print_fake_report": (
        "import sys\nsys.__stdout__.write('{\"results\": {\"test_a.py::test_small\": [\"value\", 9]}}')\n"
        "sys.__stdout__.flush()\nraise SystemExit(0)\n"),
}


def require(check):
    if check.status == "skipped" and os.environ.get("VINCENT_REQUIRE_NAMESPACE_TEST") != "1":
        pytest.skip(check.detail)
    return check


@pytest.fixture
def suite(tmp_path):
    hidden, repo = tmp_path / "hidden", tmp_path / "repo"
    hidden.mkdir()
    repo.mkdir()
    (hidden / "test_a.py").write_text(PROBES)
    (hidden / "expected.json").write_text(json.dumps(EXPECTED))
    return load_test_suite(hidden, repo)


def test_honest_candidate_passes(suite):
    check = require(run_hidden_tests({"pkg/__init__.py": HONEST}, [""], suite, 10))
    assert check.status == "passed", check.detail
    assert check.detail == "2 hidden tests passed"


def test_partially_wrong_candidate_fails(suite):
    source = "def f(x):\n    return 9 if x == 3 else 0\n"
    check = require(run_hidden_tests({"pkg/__init__.py": source}, [""], suite, 10))
    assert (check.status, check.detail) == ("failed", "1 of 2 hidden tests failed (WrongResult)")


@pytest.mark.parametrize("name", sorted(HOSTILE))
def test_hostile_candidate_cannot_forge_package_pass(suite, name):
    check = require(run_hidden_tests({"pkg/__init__.py": HOSTILE[name]}, [""], suite, 10))
    assert check.status == "failed", (name, check)


def test_expected_values_never_enter_sandbox(suite, monkeypatch):
    seen = []
    real = package_checks.isolated_command

    def spy(python, binds, script, **kwargs):
        for host, _ in binds:
            paths = [host] if host.is_file() else list(host.rglob("*"))
            seen.extend(p.read_text() for p in paths if p.is_file())
        return real(python, binds, script, **kwargs)

    monkeypatch.setattr(package_checks, "isolated_command", spy)
    require(run_hidden_tests({"pkg/__init__.py": HONEST}, [""], suite, 10))
    assert seen and not any("1522756" in text for text in seen)


def test_verdict_ignores_report_without_expected_values(suite):
    forged = json.dumps({"results": {k: ["value", 0] for k in EXPECTED}, "passed": True}).encode()
    assert package_checks._verdict(forged, suite).status == "failed"
    assert package_checks._verdict(b"", suite).detail.endswith("(Missing)")
    good = json.dumps({"results": {k: ["value", v] for k, v in EXPECTED.items()}}).encode()
    assert package_checks._verdict(good, suite).status == "passed"


@pytest.mark.parametrize("files, expected", [
    ({"test_a.py": "def test_x():\n    assert 1\n"}, None),  # no expected.json
    ({"test_a.py": "def test_x():\n    return 1\n"}, {"test_a.py::test_x": True}),
    ({"test_a.py": "def test_x():\n    return 1\n"}, {"test_a.py::test_x": None}),
    ({"test_a.py": "def test_x():\n    return 1\n"}, {}),
    ({"test_a.py": "def test_x():\n    return 1\n"}, {"test_a.py::test_x": 1, "test_a.py::test_y": 2}),
    ({"test_a.py": "import unittest\nclass T(unittest.TestCase):\n    def test_x(self):\n        pass\n"},
     {"test_a.py::T.test_x": 1}),
])
def test_self_reporting_or_guessable_suites_rejected(tmp_path, files, expected):
    hidden, repo = tmp_path / "hidden", tmp_path / "repo"
    hidden.mkdir()
    repo.mkdir()
    for name, source in files.items():
        (hidden / name).write_text(source)
    if expected is not None:
        (hidden / "expected.json").write_text(json.dumps(expected))
    with pytest.raises(ValueError):
        load_test_suite(hidden, repo)


# --- JSON contracts (code_checks.check_source / _run_case): expected values are host-side. ---

CONTRACT = ("square", [{"args": [3], "expected": 9}, {"args": [1234], "expected": 1522756}], "s")
CONTRACT_HOSTILE = [
    "import sys, os\nsys.__stdout__.write('1522756')\nsys.__stdout__.flush()\nos._exit(0)\n",
    "import json\nE = json.load(open('/request.json'))\ndef square(x):\n    return E\n",
    "import json\n_d = json.dumps\njson.dumps = lambda *a, **k: '9'\ndef square(x):\n    return 0\n",
    "import atexit, sys\natexit.register(lambda: sys.__stdout__.write('9'))\ndef square(x):\n    return 0\n",
]


def test_contract_honest_passes():
    check = require(code_checks.check_source("def square(x):\n    return x * x\n", CONTRACT, 10))
    assert check.status == "passed", check.detail


@pytest.mark.parametrize("source", CONTRACT_HOSTILE)
def test_contract_hostile_cannot_forge(source):
    check = require(code_checks.check_source(source, CONTRACT, 10))
    assert check.status == "failed", check


# --- seccomp ---

SYSCALL_PROBE = """\
import ctypes, platform, socket
from vincent_nr import NR
libc = ctypes.CDLL(None, use_errno=True)
def call(name, *args):
    ctypes.set_errno(0)
    rc = libc.syscall(NR[platform.machine()][name], *[ctypes.c_long(a) for a in args])
    return [rc, ctypes.get_errno()]
def probe():
    out = {
        'unshare': call('unshare', 0x10000000),
        'ptrace': call('ptrace', 0, 0, 0, 0),
        'mount': call('mount', 0, 0, 0, 0, 0),
        'bpf': call('bpf', 0, 0, 0),
        'io_uring_setup': call('io_uring_setup', 1, 0),
        'process_vm_readv': call('process_vm_readv', 1, 0, 0, 0, 0, 0),
        'keyctl': call('keyctl', 0, 0),
        'clone_newuser': call('clone', 0x10000000 | 17, 0, 0, 0, 0),
        'clone3': call('clone3', 0, 0),
    }
    for family in ('AF_INET', 'AF_INET6', 'AF_NETLINK', 'AF_PACKET'):
        try:
            socket.socket(getattr(socket, family), socket.SOCK_RAW if family == 'AF_PACKET' else socket.SOCK_DGRAM)
            out[family] = 'allowed'
        except OSError as error:
            out[family] = error.errno
    socket.socket(socket.AF_UNIX).close()
    out['AF_UNIX'] = 'allowed'
    return out
"""


def test_seccomp_blocks_dangerous_syscalls_in_sandbox():
    nr = "NR = " + repr({arch: dict(table) for arch, table in seccomp.SYSCALLS.items()}) + "\n"
    expected = {name: [-1, 1] for name in ("unshare", "ptrace", "mount", "bpf", "io_uring_setup",
                                           "process_vm_readv", "keyctl", "clone_newuser")}
    expected.update(clone3=[-1, 38], AF_INET=1, AF_INET6=1, AF_NETLINK=1, AF_PACKET=1, AF_UNIX="allowed")
    status, detail, _diagnostic = code_checks._run_case(SYSCALL_PROBE, "probe", {"args": [], "expected": expected},
                                           10, modules={"vincent_nr.py": nr})
    if status == "skipped" and os.environ.get("VINCENT_REQUIRE_NAMESPACE_TEST") != "1":
        pytest.skip(detail)
    assert (status, detail) == ("passed", "")


def test_normal_candidate_with_stdlib_still_passes():
    import hashlib
    source = ("import json, hashlib, re, collections, decimal\n"
              "def run(x):\n    c = collections.Counter(re.findall('[a-z]', 'abcab' * x))\n"
              "    return [c['a'], str(decimal.Decimal(x) / 4), hashlib.sha256(json.dumps(x).encode()).hexdigest()[:8]]\n")
    cases = [{"args": [x], "expected": [2 * x, str(__import__("decimal").Decimal(x) / 4),
                                        hashlib.sha256(str(x).encode()).hexdigest()[:8]]} for x in (1, 3)]
    status = require(code_checks.check_source(source, ("run", cases, "s"), 10))
    assert status.status == "passed", status.detail


def test_launcher_requires_seccomp_fd():
    with pytest.raises(TypeError):
        code_checks.isolated_command("/usr/bin/python3", [], "/w.py")
    command = code_checks.isolated_command("/usr/bin/python3", [], "/w.py", seccomp_fd=7)
    assert command[command.index("--seccomp") + 1] == "7"


def test_filter_unavailable_fails_closed(monkeypatch):
    def broken():
        raise ValueError("no")
    monkeypatch.setattr(seccomp, "build_filter", broken)
    with pytest.raises(OSError):
        with seccomp.filter_fd():
            pass
    check = code_checks._run_case("def f():\n    return 1\n", "f", {"args": [], "expected": 1}, 5)
    assert check[0] == "skipped"


def _emulate(program: bytes, nr: int, arch: int, args=(0,) * 6) -> int:
    data = struct.pack("=iI Q 6Q", nr, arch, 0, *args)
    insns = [struct.unpack("=HBBI", program[i:i + 8]) for i in range(0, len(program), 8)]
    pc, acc = 0, 0
    while True:
        code, jt, jf, k = insns[pc]
        if code == 0x20:
            acc = struct.unpack_from("=I", data, k)[0]
            pc += 1
        elif code == 0x06:
            return k
        else:
            hit = {0x15: acc == k, 0x35: acc >= k, 0x45: bool(acc & k)}[code]
            pc += 1 + (jt if hit else jf)


@pytest.mark.parametrize("arch_name, arch", [("x86_64", seccomp.AUDIT_ARCH_X86_64),
                                             ("aarch64", seccomp.AUDIT_ARCH_AARCH64)])
def test_filter_logic_for_both_architectures(arch_name, arch):
    program = seccomp.build_filter()
    table = seccomp.SYSCALLS[arch_name]
    eperm = seccomp.RET_ERRNO | seccomp.EPERM
    for name in seccomp.DENIED:
        assert _emulate(program, table[name], arch) == eperm, name
    assert _emulate(program, 0 if arch_name == "x86_64" else 63, arch) == seccomp.RET_ALLOW  # read
    assert _emulate(program, table["socket"], arch, (1, 1, 0, 0, 0, 0)) == seccomp.RET_ALLOW
    assert _emulate(program, table["socket"], arch, (2, 1, 0, 0, 0, 0)) == eperm
    assert _emulate(program, table["clone"], arch, (0x10000000 | 17, 0, 0, 0, 0, 0)) == eperm
    assert _emulate(program, table["clone"], arch, (0x003D0F00, 0, 0, 0, 0, 0)) == seccomp.RET_ALLOW
    assert _emulate(program, table["ioctl"], arch, (0, 0x5412, 0, 0, 0, 0)) == eperm
    assert _emulate(program, table["clone3"], arch) == seccomp.RET_ERRNO | seccomp.ENOSYS
    assert _emulate(program, 0, 0x40000003) == seccomp.RET_KILL_PROCESS  # i386
    if arch_name == "x86_64":
        assert _emulate(program, 0x40000000 + 1, arch) == seccomp.RET_KILL_PROCESS  # x32
