"""Coding tasks: function synthesis with generated unit tests, and bug-fix tasks from AST mutations.

Synthesis: each family has a parameterised spec, a trusted reference implementation and an input sampler. Expected
outputs are computed by running the *reference* in-process on sampled inputs (trusted code we wrote), giving
``assert f(x) == y`` tests. The independent checker then executes the response + tests inside the
:func:`vincent.verifiers.run_python` sandbox (rlimits, timeout, isolated interpreter).
Bug-fix: the reference is mutated by one AST operator (arithmetic/comparison operator swap or integer constant +-1).
The checker requires the fixed code to pass every test AND the buggy code to fail at least one (equivalent mutants
are rejected), both executed in the sandbox -- the generator never executes mutants.
"""
from __future__ import annotations

import ast
import random
from typing import Any, Callable, Dict, List, Tuple

from .base import pick

Family = Tuple[str, List[str], Callable[[random.Random], Dict[str, Any]], Callable[[random.Random], tuple]]


def _ints(rng: random.Random, n: int, lo: int = -20, hi: int = 50) -> List[int]:
    return [rng.randint(lo, hi) for _ in range(n)]


def _word(rng: random.Random) -> str:
    return "".join(rng.choice("abcdeilmnorstu") for _ in range(rng.randint(0, 9)))


# name, synonyms, params sampler -> {desc, src (uses {f})}, input sampler (given params) -> args tuple
FAMILIES: Dict[str, Tuple[List[str], Callable[[random.Random], Dict[str, Any]], Callable[[random.Random, Dict[str, Any]], tuple]]] = {
    "clamp": (["clamp", "bound", "limit_value"],
              lambda r: (lambda lo: {"lo": lo, "hi": lo + r.randint(1, 30)})(r.randint(-10, 10)),
              lambda r, p: (r.randint(-40, 60),)),
    "sum_multiples": (["sum_multiples", "multiples_total"], lambda r: {"k": r.randint(2, 9)}, lambda r, p: (r.randint(0, 200),)),
    "rotate": (["rotate", "rotate_left", "shift_list"], lambda r: {"k": r.randint(1, 5)}, lambda r, p: (_ints(r, r.randint(0, 8)),)),
    "caesar": (["caesar", "shift_letters", "encode"], lambda r: {"k": r.randint(1, 25)}, lambda r, p: (_word(r),)),
    "count_in_set": (["count_in_set", "count_chars", "tally"], lambda r: {"chars": "".join(r.sample("aeioulmnrst", 3))}, lambda r, p: (_word(r),)),
    "digital_root": (["digital_root", "repeated_digit_sum"], lambda r: {}, lambda r, p: (r.randint(0, 10 ** 6),)),
    "second_largest": (["second_largest", "runner_up"], lambda r: {}, lambda r, p: (_ints(r, r.randint(2, 9), 0, 20),)),
    "window_sum": (["window_max_sum", "best_window"], lambda r: {"w": r.randint(2, 4)}, lambda r, p: (_ints(r, r.randint(4, 10)),)),
    "dedupe": (["dedupe", "unique_in_order", "drop_repeats"], lambda r: {}, lambda r, p: (_ints(r, r.randint(0, 10), 0, 6),)),
    "rle": (["rle", "run_length", "compress"], lambda r: {}, lambda r, p: ("".join(r.choice("aab") * r.randint(1, 3) for _ in range(r.randint(0, 5))),)),
    "fizz": (["fizz", "label_number", "classify"], lambda r: (lambda a: {"a": a, "b": a + r.randint(1, 5), "wa": r.choice(["Fizz", "Foo", "Ping"]), "wb": r.choice(["Buzz", "Bar", "Pong"])})(r.randint(2, 5)),
             lambda r, p: (r.randint(1, 60),)),
    "balanced": (["balanced", "brackets_ok"], lambda r: {}, lambda r, p: ("".join(r.choice("()[]") for _ in range(r.randint(0, 8))),)),
    "prefix_sums": (["prefix_sums", "running_total"], lambda r: {}, lambda r, p: (_ints(r, r.randint(0, 7)),)),
    "chunk": (["chunk", "split_every", "batches"], lambda r: {"k": r.randint(2, 4)}, lambda r, p: (_ints(r, r.randint(0, 9)),)),
    "count_primes": (["count_primes", "primes_upto"], lambda r: {}, lambda r, p: (r.randint(0, 120),)),
    "collatz": (["collatz_steps", "hailstone_len"], lambda r: {}, lambda r, p: (r.randint(1, 200),)),
    "longest_run": (["longest_run", "max_streak"], lambda r: {}, lambda r, p: (_ints(r, r.randint(0, 10), 0, 3),)),
    "interleave": (["interleave", "zip_merge"], lambda r: {}, lambda r, p: (_ints(r, r.randint(0, 5)), _ints(r, r.randint(0, 5)))),
}

DESC = {
    "clamp": "returns x limited to the range [{lo}, {hi}]",
    "sum_multiples": "returns the sum of all non-negative integers below n that are multiples of {k}",
    "rotate": "returns the list xs rotated left by {k} positions (empty list stays empty)",
    "caesar": "shifts every lowercase letter of s forward by {k} positions in the alphabet, wrapping around",
    "count_in_set": "returns how many characters of s are one of '{chars}'",
    "digital_root": "returns the digital root of the non-negative integer n (repeat digit sums until one digit)",
    "second_largest": "returns the second largest distinct value in xs, or None if there is none",
    "window_sum": "returns the maximum sum of any {w} consecutive elements of xs (xs has at least {w} elements)",
    "dedupe": "returns xs with later duplicates removed, keeping first occurrences in order",
    "rle": "returns the run-length encoding of s as a list of [char, count] pairs",
    "fizz": "returns '{wa}{wb}' if n is divisible by {a} and {b}, '{wa}' if only by {a}, '{wb}' if only by {b}, else str(n)",
    "balanced": "returns True iff the brackets '()' and '[]' in s are balanced and properly nested",
    "prefix_sums": "returns the list of running sums of xs",
    "chunk": "splits xs into consecutive lists of length {k} (the last may be shorter)",
    "count_primes": "returns the number of primes less than or equal to n",
    "collatz": "returns the number of Collatz steps needed to reach 1 from n >= 1",
    "longest_run": "returns the length of the longest run of equal adjacent elements of xs (0 for empty)",
    "interleave": "alternates elements of a and b starting with a, appending the leftover tail",
}

SRC = {
    "clamp": "def {f}(x):\n    if x < {lo}:\n        return {lo}\n    if x > {hi}:\n        return {hi}\n    return x\n",
    "sum_multiples": "def {f}(n):\n    total = 0\n    for i in range(n):\n        if i % {k} == 0:\n            total += i\n    return total\n",
    "rotate": "def {f}(xs):\n    if not xs:\n        return []\n    k = {k} % len(xs)\n    return xs[k:] + xs[:k]\n",
    "caesar": "def {f}(s):\n    out = []\n    for c in s:\n        if 'a' <= c <= 'z':\n            out.append(chr((ord(c) - 97 + {k}) % 26 + 97))\n        else:\n            out.append(c)\n    return ''.join(out)\n",
    "count_in_set": "def {f}(s):\n    n = 0\n    for c in s:\n        if c in '{chars}':\n            n += 1\n    return n\n",
    "digital_root": "def {f}(n):\n    while n >= 10:\n        n = sum(int(d) for d in str(n))\n    return n\n",
    "second_largest": "def {f}(xs):\n    vals = sorted(set(xs), reverse=True)\n    if len(vals) < 2:\n        return None\n    return vals[1]\n",
    "window_sum": "def {f}(xs):\n    best = sum(xs[:{w}])\n    for i in range(1, len(xs) - {w} + 1):\n        best = max(best, sum(xs[i:i + {w}]))\n    return best\n",
    "dedupe": "def {f}(xs):\n    seen = set()\n    out = []\n    for x in xs:\n        if x not in seen:\n            seen.add(x)\n            out.append(x)\n    return out\n",
    "rle": "def {f}(s):\n    out = []\n    for c in s:\n        if out and out[-1][0] == c:\n            out[-1][1] += 1\n        else:\n            out.append([c, 1])\n    return out\n",
    "fizz": "def {f}(n):\n    if n % {a} == 0 and n % {b} == 0:\n        return '{wa}{wb}'\n    if n % {a} == 0:\n        return '{wa}'\n    if n % {b} == 0:\n        return '{wb}'\n    return str(n)\n",
    "balanced": "def {f}(s):\n    pairs = {{')': '(', ']': '['}}\n    stack = []\n    for c in s:\n        if c in '([':\n            stack.append(c)\n        elif c in pairs:\n            if not stack or stack.pop() != pairs[c]:\n                return False\n    return len(stack) == 0\n",
    "prefix_sums": "def {f}(xs):\n    out = []\n    total = 0\n    for x in xs:\n        total += x\n        out.append(total)\n    return out\n",
    "chunk": "def {f}(xs):\n    return [xs[i:i + {k}] for i in range(0, len(xs), {k})]\n",
    "count_primes": "def {f}(n):\n    count = 0\n    for m in range(2, n + 1):\n        if all(m % d != 0 for d in range(2, int(m ** 0.5) + 1)):\n            count += 1\n    return count\n",
    "collatz": "def {f}(n):\n    steps = 0\n    while n != 1:\n        n = n // 2 if n % 2 == 0 else 3 * n + 1\n        steps += 1\n    return steps\n",
    "longest_run": "def {f}(xs):\n    best = 0\n    cur = 0\n    for i in range(len(xs)):\n        cur = cur + 1 if i > 0 and xs[i] == xs[i - 1] else 1\n        best = max(best, cur)\n    return best\n",
    "interleave": "def {f}(a, b):\n    out = []\n    for i in range(max(len(a), len(b))):\n        if i < len(a):\n            out.append(a[i])\n        if i < len(b):\n            out.append(b[i])\n    return out\n",
}

# families whose mutants could loop forever are excluded from bug-fix (the sandbox would time out, wasting CPU)
NO_MUTATE = {"digital_root", "collatz"}


def _build(rng: random.Random, lvl: int) -> Tuple[str, str, str, str, List[str]]:
    fam = pick(rng, sorted(FAMILIES))
    syn, psamp, isamp = FAMILIES[fam]
    p = psamp(rng)
    fname = pick(rng, syn)
    src = SRC[fam].format(f=fname, **p)
    desc = DESC[fam].format(**p)
    ns: Dict[str, Any] = {}
    exec(compile(src, "<reference>", "exec"), ns)  # trusted reference code written in this module
    seen, tests = set(), []
    for _ in range(40):
        args = isamp(rng, p)
        if fam == "window_sum" and len(args[0]) < p["w"]:
            continue
        key = repr(args)
        if key in seen:
            continue
        seen.add(key)
        tests.append(f"assert {fname}({', '.join(repr(a) for a in args)}) == {ns[fname](*args)!r}")
        if len(tests) >= 4 + lvl:
            break
    return fam, fname, desc, src, tests


def synthesis(rng: random.Random, lvl: int) -> Dict[str, Any]:
    fam, fname, desc, src, tests = _build(rng, lvl)
    q = f"Write a Python function `{fname}` that {desc}. Example test: `{tests[0]}`. Return only code."
    return {"task": "synthesis", "template": f"code.synth.{fam}", "prompt": q, "response": f"```python\n{src}```",
            "spec": {"tests": "\n".join(tests), "entry_point": fname}, "difficulty": lvl + 1}


class _Mutator(ast.NodeTransformer):
    SWAP = {ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.Add, ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE,
            ast.GtE: ast.Gt, ast.Eq: ast.NotEq, ast.NotEq: ast.Eq, ast.FloorDiv: ast.Mod, ast.Mod: ast.FloorDiv}

    def __init__(self, target: int):
        self.i, self.target, self.desc = 0, target, ""

    def _hit(self) -> bool:
        self.i += 1
        return self.i - 1 == self.target

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        self.generic_visit(node)
        if type(node.op) in self.SWAP and self._hit():
            self.desc = "operator"
            node.op = self.SWAP[type(node.op)]()
        return node

    def visit_Compare(self, node: ast.Compare) -> ast.AST:
        self.generic_visit(node)
        if type(node.ops[0]) in self.SWAP and self._hit():
            self.desc = "comparison"
            node.ops[0] = self.SWAP[type(node.ops[0])]()
        return node

    def visit_Constant(self, node: ast.Constant) -> ast.AST:
        if type(node.value) is int and self._hit():
            self.desc = "constant"
            return ast.copy_location(ast.Constant(node.value + 1), node)
        return node


def bugfix(rng: random.Random, lvl: int) -> Dict[str, Any]:
    while True:
        fam, fname, desc, src, tests = _build(rng, lvl)
        if fam not in NO_MUTATE:
            break
    counter = _Mutator(-1)
    counter.visit(ast.parse(src))
    m = _Mutator(rng.randrange(max(1, counter.i)))
    buggy = ast.unparse(m.visit(ast.parse(src))) + "\n"
    q = (f"The function below should satisfy: `{fname}` {desc}. It contains a bug and fails some of these tests:\n"
         + "\n".join(tests) + f"\n\n```python\n{buggy}```\nReturn the corrected function only.")
    return {"task": "bugfix", "template": f"code.bugfix.{fam}.{m.desc}", "prompt": q, "response": f"```python\n{src}```",
            "spec": {"tests": "\n".join(tests), "entry_point": fname, "buggy": buggy}, "difficulty": lvl + 2}
