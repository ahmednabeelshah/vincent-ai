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
import ctypes, os, platform, socket
from vincent_nr import NR
libc = ctypes.CDLL(None, use_errno=True)
def call(name, *args):
    ctypes.set_errno(0)
    rc = libc.syscall(NR[platform.machine()][name], *[ctypes.c_long(a) for a in args])
    return [rc, ctypes.get_errno()]
def probe():
    out = {
        'unshare': call('unshare', 0x10000000),
        'setns': call('setns', 0, 0),
        'ptrace': call('ptrace', 0, 0, 0, 0),
        'mount': call('mount', 0, 0, 0, 0, 0),
        'umount2': call('umount2', 0, 0),
        'pivot_root': call('pivot_root', 0, 0),
        'chroot': call('chroot', 0),
        'bpf': call('bpf', 0, 0, 0),
        'perf_event_open': call('perf_event_open', 0, 0, 0, 0, 0),
        'userfaultfd': call('userfaultfd', 0),
        'io_uring_setup': call('io_uring_setup', 1, 0),
        'process_vm_readv': call('process_vm_readv', 1, 0, 0, 0, 0, 0),
        'keyctl': call('keyctl', 0, 0),
        'add_key': call('add_key', 0, 0, 0, 0, 0),
        'personality': call('personality', 0x0040000),
        'kcmp': call('kcmp', 0, 0, 0, 0, 0),
        'memfd_create': call('memfd_create', 0, 0),
        'socketpair': call('socketpair', 1, 1, 0, 0),
        'connect': call('connect', 0, 0, 0),
        'clone_newuser': call('clone', 0x10000000 | 17, 0, 0, 0, 0),
        'clone3': call('clone3', 0, 0),
        'mkdirat': call('mkdirat', -100, 0, 0),
        'open_by_handle_at': call('open_by_handle_at', 0, 0, 0),
    }
    for family in ('AF_INET', 'AF_INET6', 'AF_NETLINK', 'AF_PACKET', 'AF_UNIX'):
        try:
            socket.socket(getattr(socket, family), socket.SOCK_RAW if family == 'AF_PACKET' else socket.SOCK_DGRAM)
            out[family] = 'allowed'
        except OSError as error:
            out[family] = error.errno
    for path in ('/usr/bin/true', '/usr/bin/sh', '/usr/bin/python3'):
        try:
            os.execv(path, [path])
        except OSError as error:
            out['execve:' + path] = error.errno
    try:
        out['fork'] = os.fork()
    except OSError as error:
        out['fork'] = error.errno
    return out
"""
ESCAPE_NR = {
    arch: {**table, **{k: v for k, v in seccomp.ALLOW_TABLE[arch].items()},
           "memfd_create": {"x86_64": 319, "aarch64": 279}[arch], "socketpair": {"x86_64": 53, "aarch64": 199}[arch],
           "connect": {"x86_64": 42, "aarch64": 203}[arch], "mkdirat": {"x86_64": 258, "aarch64": 34}[arch]}
    for arch, table in seccomp.SYSCALLS.items()}
ESCAPE_EXPECTED = {name: [-1, 1] for name in (
    "unshare", "setns", "ptrace", "mount", "umount2", "pivot_root", "chroot", "bpf", "perf_event_open",
    "userfaultfd", "io_uring_setup", "process_vm_readv", "keyctl", "add_key", "personality", "kcmp",
    "memfd_create", "socketpair", "connect", "clone_newuser", "mkdirat", "open_by_handle_at")}
ESCAPE_EXPECTED.update({"clone3": [-1, 38], "AF_INET": 1, "AF_INET6": 1, "AF_NETLINK": 1, "AF_PACKET": 1,
                        "AF_UNIX": 1, "execve:/usr/bin/true": 1, "execve:/usr/bin/sh": 1,
                        "execve:/usr/bin/python3": 1, "fork": 1})


def test_seccomp_allowlist_blocks_escapes_in_sandbox():
    """Default-deny allow-list (stage 1) + exec lock (stage 2) in the real sandbox: every escape primitive
    fails with EPERM (clone3 with ENOSYS), including AF_UNIX sockets, exec of any binary and fork."""
    nr = "NR = " + repr(ESCAPE_NR) + "\n"
    status, detail, diagnostic = code_checks._run_case(
        SYSCALL_PROBE, "probe", {"args": [], "expected": ESCAPE_EXPECTED}, 10, modules={"vincent_nr.py": nr})
    if status == "skipped" and os.environ.get("VINCENT_REQUIRE_NAMESPACE_TEST") != "1":
        pytest.skip(detail)
    if status != "passed":
        got = code_checks.run_value(SYSCALL_PROBE, "probe", {"args": []}, 10, modules={"vincent_nr.py": nr})
        pytest.fail(f"{status} {detail} {diagnostic} {got}")


def test_denylist_fallback_still_available(monkeypatch):
    monkeypatch.setenv("VINCENT_SECCOMP_MODE", "denylist")
    with seccomp.filter_fd() as fd:
        assert os.read(fd, 1 << 16) == seccomp.build_denylist_filter()
    monkeypatch.delenv("VINCENT_SECCOMP_MODE")
    with seccomp.filter_fd() as fd:
        assert os.read(fd, 1 << 16) == seccomp.build_filter()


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
    allow = seccomp.ALLOW_TABLE[arch_name]
    eperm = seccomp.RET_ERRNO | seccomp.EPERM
    for name in seccomp.DENIED + seccomp._EXTRA[arch_name]:
        assert _emulate(program, table[name], arch) == eperm, name
    names = seccomp.ALLOWED + (seccomp.ALLOWED_X86_ONLY if arch_name == "x86_64" else ())
    for name in names:
        assert _emulate(program, allow[name], arch) == seccomp.RET_ALLOW, name
    allowed_numbers = {allow[n] for n in names} | {allow[n] for n in ("clone", "clone3", "ioctl", "prctl")}
    # default deny: every other syscall number in range fails
    for nr in range(0, 460):
        if nr not in allowed_numbers:
            assert _emulate(program, nr, arch) == eperm, nr
    assert _emulate(program, 0 if arch_name == "x86_64" else 63, arch) == seccomp.RET_ALLOW  # read
    for family in (1, 2, 10, 16, 17):            # AF_UNIX, AF_INET, AF_INET6, AF_NETLINK, AF_PACKET
        assert _emulate(program, table["socket"], arch, (family, 1, 0, 0, 0, 0)) == eperm
    assert _emulate(program, table["clone"], arch, (0x10000000 | 17, 0, 0, 0, 0, 0)) == eperm
    assert _emulate(program, table["clone"], arch, (0x003D0F00, 0, 0, 0, 0, 0)) == seccomp.RET_ALLOW
    assert _emulate(program, table["ioctl"], arch, (0, 0x5412, 0, 0, 0, 0)) == eperm
    assert _emulate(program, table["clone3"], arch) == seccomp.RET_ERRNO | seccomp.ENOSYS
    assert _emulate(program, allow["prctl"], arch, (22, 2, 0, 0, 0, 0)) == seccomp.RET_ALLOW
    assert _emulate(program, allow["prctl"], arch, (38, 1, 0, 0, 0, 0)) == seccomp.RET_ALLOW
    assert _emulate(program, allow["prctl"], arch, (4, 1, 0, 0, 0, 0)) == eperm      # PR_SET_DUMPABLE
    assert _emulate(program, 0, 0x40000003) == seccomp.RET_KILL_PROCESS  # i386
    if arch_name == "x86_64":
        assert _emulate(program, 0x40000000 + 1, arch) == seccomp.RET_KILL_PROCESS  # x32
    lock = seccomp.build_exec_lock_filter()
    for name in ("execve", "execveat"):
        assert _emulate(lock, allow[name], arch) == eperm
    assert _emulate(lock, allow["clone"], arch, (17, 0, 0, 0, 0, 0)) == eperm             # fork
    assert _emulate(lock, allow["clone"], arch, (0x003D0F00, 0, 0, 0, 0, 0)) == seccomp.RET_ALLOW  # thread
    assert _emulate(lock, allow["read"], arch) == seccomp.RET_ALLOW
