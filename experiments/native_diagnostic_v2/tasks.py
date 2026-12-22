"""Deterministic Python-trace multiple-choice tasks whose answers are computed by executing the snippet.

Every task is a short program that prints one integer. The reference answer is the real output of running the
snippet (never a hand-typed value and never model output). Distractors are plausible mis-readings (off by one,
wrong slice, wrong operator) plus fixed offsets, so a model has to trace the code to pick the right option.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import random
from typing import Dict, List

NL = chr(10)
LETTERS = "ABCD"
FAMILIES = ("list_index", "dict_get", "loop_even", "while_count", "slice_sum", "string_count", "factorial_mod", "cond_chain")


def run_snippet(src: str) -> str:
    """Run a generated snippet in an empty namespace and return what it printed (integers and literals only)."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(compile(src, "<task>", "exec"), {"__builtins__": {"print": print, "len": len, "range": range, "sum": sum}}, {})
    return out.getvalue().strip()


def _family(name: str, rng: random.Random):
    """Return (source, plausible_wrong_answers) for one family."""
    if name == "list_index":
        xs = [rng.randint(1, 9) for _ in range(rng.randint(3, 5))]
        i = rng.randint(1, len(xs))
        src = f"x={xs}{NL}print(x[-{i}]+len(x))"
        return src, [xs[i - 1 if i < len(xs) else 0] + len(xs), xs[-i] + len(xs) - 1, xs[-i]]
    if name == "dict_get":
        a, d = rng.randint(1, 9), rng.randint(2, 9)
        src = f"d={{'a':{a}}}{NL}print(d.get('b',{d})-d['a'])"
        return src, [d + a, a - d, d]
    if name == "loop_even":
        xs = [rng.randint(1, 12) for _ in range(rng.randint(3, 5))]
        src = f"s=0{NL}for n in {xs}:{NL} if n%2==0: s+=n{NL}print(s)"
        return src, [sum(xs), sum(n for n in xs if n % 2), sum(xs) - sum(n for n in xs if n % 2 == 0) + 1]
    if name == "while_count":
        k, m = rng.randint(2, 5), rng.randint(10, 30)
        src = f"i=0{NL}while i*{k}<{m}:{NL} i+=1{NL}print(i)"
        return src, [m // k, m // k + 1, m // k - 1]
    if name == "slice_sum":
        xs = [rng.randint(1, 9) for _ in range(5)]
        a = rng.randint(0, 2)
        b = a + rng.randint(2, 3)
        src = f"x={xs}{NL}print(sum(x[{a}:{b}]))"
        return src, [sum(xs[a:b + 1]), sum(xs[a + 1:b]), sum(xs[a:b - 1])]
    if name == "string_count":
        s = "".join(rng.choice("abc") for _ in range(rng.randint(5, 9)))
        c = rng.choice("abc")
        src = f"s='{s}'{NL}print(len(s)+s.count('{c}'))"
        return src, [len(s), s.count(c), len(s) + s.count(c) - 1]
    if name == "factorial_mod":
        n, m = rng.randint(3, 6), rng.randint(5, 11)
        src = f"def f(n):{NL} r=1{NL} for i in range(1,n+1):{NL}  r*=i{NL} return r{NL}print(f({n})%{m})"
        fact = 1
        for i in range(1, n + 1):
            fact *= i
        return src, [fact, (fact // n) % m, (fact + 1) % m]
    if name == "cond_chain":
        a, b = rng.randint(1, 20), rng.randint(1, 20)
        src = f"a={a}{NL}b={b}{NL}if a>b:{NL} r=a-b{NL}elif a<b:{NL} r=b-a{NL}else:{NL} r=0{NL}print(r)"
        return src, [a + b, abs(a - b) + 1, max(a, b)]
    raise ValueError(name)


def generate_tasks(n: int = 64, seed: int = 20261221) -> List[Dict]:
    """n tasks, balanced over the 8 families, deterministic for a given seed. Option order is shuffled per task."""
    if n <= 0 or n % len(FAMILIES):
        raise ValueError("n must be a positive multiple of %d" % len(FAMILIES))
    rng = random.Random(seed)
    tasks, seen = [], set()
    while len(tasks) < n:
        fam = FAMILIES[len(tasks) % len(FAMILIES)]
        src, wrong = _family(fam, rng)
        if src in seen:
            continue
        ans = int(run_snippet(src))
        pool = []
        for w in wrong + [ans + 1, ans - 1, ans + 2, ans - 2, ans * 2, ans + 3]:
            if w != ans and w >= 0 and w not in pool:
                pool.append(w)
        if len(pool) < 3:
            continue
        distractors = pool[:3]
        opts = [ans] + distractors
        rng.shuffle(opts)
        seen.add(src)
        tasks.append({"id": f"{fam}-{len(tasks):03d}", "family": fam, "source": src,
                      "options": [str(o) for o in opts], "answer_index": opts.index(ans)})
    return tasks


def render_prompt(task: Dict, options: List[str]) -> str:
    """The user message. Ends with the same 'Letter only.' instruction as the first diagnostic for comparability."""
    return ("What does this Python code print?" + NL + task["source"] + NL
            + NL.join(f"{k}:{v}" for k, v in zip(LETTERS, options)) + NL + "Letter only.")


def rotated(task: Dict, r: int):
    """Cyclic rotation r of the options; returns (options, answer_index). Over r=0..3 the answer visits all 4 letters."""
    o = task["options"]
    r %= 4
    opts = o[r:] + o[:r]
    return opts, (task["answer_index"] - r) % 4


def task_set_sha256(tasks: List[Dict]) -> str:
    return hashlib.sha256(json.dumps(tasks, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
