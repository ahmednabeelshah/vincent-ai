"""Adversarial regressions from the independent security audit."""
import subprocess

import pytest

from vincent.agents import repository_batch as batch
from vincent.code_checks import check_source

BASE = {"a_mod.py": "def f():\n    return 1\n", "b_mod.py": "X = 1\n"}


def git(root, *args, data=None):
    return subprocess.run(["git", "-C", str(root), *args], input=data, capture_output=True, check=True)


@pytest.mark.parametrize("separator", ["\x0c", " ", "\x1c", "\x85"])
def test_patch_lines_match_git_for_non_lf_separators(tmp_path, separator):
    # str.splitlines() treats these as line breaks but Git does not; a verified
    # candidate (or a baseline with a form feed) must yield an applicable patch
    # that stages exactly the verified bytes.
    git(tmp_path, "init", "-q")
    original = dict(BASE, **{"b_mod.py": "X = 1  #" + separator + "page\n"})
    for name, source in original.items():
        (tmp_path / name).write_text(source, encoding="utf-8", newline="")
    git(tmp_path, "add", ".")
    candidate = {"a_mod.py": "def f():\n    return 2  # " + separator + "zz\n",
                 "b_mod.py": original["b_mod.py"]}
    patch = batch._patch(original, candidate)
    git(tmp_path, "apply", "--index", "-", data=patch.encode())
    assert (tmp_path / "a_mod.py").read_bytes() == candidate["a_mod.py"].encode()


CONTRACT = ("f", [{"args": [], "expected": "blocked"}, {"args": [1], "expected": "blocked"}], "suite")


def test_sandbox_fork_is_blocked():
    # Under host root the kernel exempts RLIMIT_NPROC, enabling fork bombs.
    code = ("import os\n"
            "def f(*a):\n"
            "    try:\n"
            "        pid = os.fork()\n"
            "    except OSError:\n"
            "        return 'blocked'\n"
            "    if pid == 0:\n"
            "        os._exit(0)\n"
            "    return 'forked'\n")
    assert check_source(code, CONTRACT, 10).status == "passed"


def test_sandbox_hides_host_state():
    code = ("import os\n"
            "def f(*a):\n"
            "    seen = [p for p in ('/proc', '/dev', '/etc', '/tmp', '/home', '/root') if os.path.exists(p)]\n"
            "    env = set(os.environ) - {'PWD', 'LC_CTYPE'}\n"
            "    import socket\n"
            "    try:\n"
            "        socket.create_connection(('1.1.1.1', 80), 0.2); net = True\n"
            "    except OSError:\n"
            "        net = False\n"
            "    try:\n"
            "        open('/x', 'w'); wrote = True\n"
            "    except OSError:\n"
            "        wrote = False\n"
            "    return 'blocked' if not (seen or env or net or wrote) else repr((seen, env, net, wrote))\n")
    assert check_source(code, CONTRACT, 10).status == "passed"


def test_forged_early_output_and_huge_output_fail():
    early = "import sys, os\ndef f(*a):\n    sys.__stdout__.write('\"blocked\"'); sys.__stdout__.flush(); os._exit(3)\n"
    assert check_source(early, CONTRACT, 10).status == "failed"
    huge = "import sys\ndef f(*a):\n    sys.__stdout__.write('\"' + 'x' * 10**6)\n    return 'blocked'\n"
    assert check_source(huge, CONTRACT, 10).status == "failed"
