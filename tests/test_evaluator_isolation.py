"""Code-evaluator hardening: frame-walk / format-string escapes are refused by the AST layer, and untrusted replies
run in a forked child with wall-clock, CPU, memory and file-write limits (no hangs, no evaluator crashes)."""
import time

import pytest

from vincent.evalsuite import comprehensive as C
from vincent.evalsuite import frontier as F

FRAME_WALK = '''
def solve(x):
    def gen():
        yield g.gi_frame.f_back.f_back.f_builtins
    g = gen()
    for b in g:
        break
    return "open" in b
'''


def run(code, fn="solve", cases=({"args": [0], "expected": True},), **kw):
    return C.run_pure_function_isolated(code, fn, list(cases), **kw)


@pytest.mark.parametrize("code", [
    FRAME_WALK,
    "def solve(x):\n    return '{0.__class__}'.format(x) != ''\n",
    "def solve(x):\n    return '{a}'.format_map({'a': 1}) == '1'\n",
    "def solve(x):\n    f = lambda: 0\n    return f.__code__ is not None\n",
    "def solve(x):\n    c = (lambda: 0)\n    return c._x\n",
    "def solve(x):\n    class A:\n        pass\n    return True\n",
    "async def solve(x):\n    return True\n",
    "def solve(x):\n    return (y for y in []).gi_code is not None\n",
])
def test_introspection_escapes_are_refused_in_and_out_of_process(code):
    ok, detail = C._safe_eval_pure_function(code, "solve", [{"args": [0], "expected": True}])
    assert not ok and "disallowed" in detail
    assert not run(code)[0]


def test_frame_walk_reached_real_builtins_before_the_fix():
    """Documents the defect: with only the old dunder rule, the same code is accepted by the AST check."""
    import ast
    tree = ast.parse(FRAME_WALK)
    assert not any(isinstance(n, ast.Attribute) and n.attr.startswith("__") for n in ast.walk(tree))
    assert C._ast_violation(tree) is not None


@pytest.mark.parametrize("code,expect", [
    ("def solve(x):\n    while True:\n        pass\n", "timeout"),
    ("def solve(x):\n    return len([0] * (10 ** 10))\n", "memory"),
    ("def solve(x):\n    s = 'a'\n    while True:\n        s = s + s\n", ""),
])
def test_hostile_replies_fail_within_limits(code, expect):
    t = time.monotonic()
    ok, detail = run(code, timeout=2.0, memory_mb=256)
    assert not ok and expect in detail.lower()
    assert time.monotonic() - t < 10


def test_correct_solutions_still_pass_isolated():
    assert run("def fact(n):\n    return 1 if n < 2 else n * fact(n - 1)\n", "fact",
               [{"args": [10], "expected": 3628800}])[0]
    assert run("def g(xs):\n    out = []\n    for x in sorted(xs):\n        out.append(x * 2)\n    return out\n", "g",
               [{"args": [[3, 1]], "expected": [2, 6]}])[0]
    assert run("def g(n):\n    def gen():\n        yield from range(n)\n    return sum(gen())\n", "g",
               [{"args": [4], "expected": 6}])[0]


def test_bool_cannot_stand_in_for_int():
    assert not run("def solve(x):\n    return True\n", cases=[{"args": [0], "expected": 1}])[0]
    assert run("def solve(x):\n    return 1\n", cases=[{"args": [0], "expected": 1}])[0]


def test_comprehensive_score_item_no_longer_hangs_on_infinite_loops():
    suite = C.build_comprehensive_suite(seed=7, per_domain=3)
    item = next(i for i in suite["items"] if i["verifier"]["kind"] == "pure_python")
    loop = f"```python\ndef {item['verifier']['fn']}(*a):\n    while True:\n        pass\n```"
    t = time.monotonic()
    ok, detail = C.score_item(loop, item)
    assert not ok and "timeout" in detail and time.monotonic() - t < 15


def test_frontier_runner_delegates_to_the_isolated_runner():
    insts = F.build(11, 1)
    code = next(i for i in insts if i.family == "code.spec")
    assert F.score(code, f"```python\n{FRAME_WALK.replace('solve', code.payload['fn'])}```").ok is False
