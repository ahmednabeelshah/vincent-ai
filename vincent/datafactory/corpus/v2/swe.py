"""Software-engineering tasks on small multi-function modules: bug fixing from a failing test report, and behaviour-
preserving refactoring into named helpers.

* ``bugfix``   -- a module with one injected mutation in a helper; the prompt shows the module and ONE failing test
                  (actual vs expected, computed by running the buggy module); the reply must return the whole fixed
                  module. Hidden cases (fresh random inputs) and the requirement that every helper still exists
                  (``must_define``) are checked in the sandbox; the buggy module must fail the hidden cases.
* ``refactor`` -- a correct but monolithic entry function; the reply must split it into the named helpers (checked by
                  AST) while every visible + hidden case still passes; a mutated modular version must fail.

Expected values come from executing the correct module (repo code). ``oracle``: the correct module and an
independently written spec function (:mod:`.oracles` ``swe_spec``) must agree on every case.
"""
from __future__ import annotations

import json
import random
from typing import Any, Callable, Dict, List

from .common import pick

M: Dict[str, Dict[str, Any]] = {}


def module(name, entry, helpers, src, monolith, mutations, sampler):
    for old, _new in mutations:
        assert src.count(old) == 1, (name, old)
    M[name] = {"entry": entry, "helpers": helpers, "src": src, "mono": monolith, "mut": mutations, "sampler": sampler}


module("inventory", "report", ["parse_line", "line_total"], '''def parse_line(line):
    name, qty, cents = line.split(",")
    return [name.strip(), int(qty), int(cents)]


def line_total(item):
    return item[1] * item[2]


def report(lines, min_total):
    items = [parse_line(l) for l in lines if l.strip()]
    big = [it[0] for it in items if line_total(it) >= min_total]
    return [sorted(big), sum(line_total(it) for it in items)]
''', '''def report(lines, min_total):
    big = []
    total = 0
    for l in lines:
        if not l.strip():
            continue
        name, qty, cents = l.split(",")
        t = int(qty) * int(cents)
        total += t
        if t >= min_total:
            big.append(name.strip())
    return [sorted(big), total]
''', [(">= min_total", "> min_total"), ("if l.strip()]", "]"), ("item[1] * item[2]", "item[1] + item[2]"),
      ("[sorted(big),", "[big,")],
    lambda rng: ([("" if rng.random() < 0.15 else f"{pick(rng, ['nut', 'bolt', 'gear', 'pin', 'cog', 'axle'])}{rng.randint(1, 9)}, {rng.randint(0, 9)}, {rng.randint(1, 50)}")
                  for _ in range(rng.randint(1, 6))], rng.randint(0, 120)))

module("textstats", "top_words", ["tokenize", "counts"], '''def tokenize(text):
    return [w.strip(".,!?").lower() for w in text.split() if w.strip(".,!?")]


def counts(words):
    c = {}
    for w in words:
        c[w] = c.get(w, 0) + 1
    return c


def top_words(text, k):
    c = counts(tokenize(text))
    return [w for w, _ in sorted(c.items(), key=lambda p: (-p[1], p[0]))[:k]]
''', '''def top_words(text, k):
    c = {}
    for w in text.split():
        w = w.strip(".,!?").lower()
        if w:
            c[w] = c.get(w, 0) + 1
    return [w for w, _ in sorted(c.items(), key=lambda p: (-p[1], p[0]))[:k]]
''', [(".lower() for", " for"), ("(-p[1], p[0])", "(p[1], p[0])"), ("[:k]]", "[:k - 1]]"), ("c.get(w, 0) + 1", "1")],
    lambda rng: (" ".join(pick(rng, ["The", "the", "cat", "Cat!", "dog,", "a", "A", "sun.", "sun", "?", "run", "Run"]) for _ in range(rng.randint(0, 12))),
                 rng.randint(1, 4)))

module("ledger", "summary", ["apply", "overdrafts"], '''def apply(balance, tx):
    kind, amount = tx
    if kind == "dep":
        return balance + amount
    if kind == "wd":
        return balance - amount
    return balance


def overdrafts(txs, start):
    bal, n = start, 0
    for tx in txs:
        bal = apply(bal, tx)
        if bal < 0:
            n += 1
    return n


def summary(txs, start):
    bal = start
    for tx in txs:
        bal = apply(bal, tx)
    return [bal, overdrafts(txs, start)]
''', '''def summary(txs, start):
    bal, n = start, 0
    for kind, amount in txs:
        if kind == "dep":
            bal += amount
        elif kind == "wd":
            bal -= amount
        if bal < 0:
            n += 1
    return [bal, n]
''', [("if bal < 0:", "if bal <= 0:"), ("return balance - amount", "return balance + amount"),
      ("    return balance\n\n\ndef overdrafts", "    return 0\n\n\ndef overdrafts"), ("bal, n = start, 0", "bal, n = 0, 0")],
    lambda rng: ([[pick(rng, ["dep", "wd", "wd", "fee?"]), rng.randint(1, 40)] for _ in range(rng.randint(0, 7))], rng.randint(-10, 40)))

module("gridstats", "stats", ["transpose", "row_sums"], '''def transpose(m):
    return [list(r) for r in zip(*m)]


def row_sums(m):
    return [sum(r) for r in m]


def stats(m):
    return [max(row_sums(m)), max(row_sums(transpose(m)))]
''', '''def stats(m):
    rows = [sum(r) for r in m]
    cols = [sum(m[i][j] for i in range(len(m))) for j in range(len(m[0]))]
    return [max(rows), max(cols)]
''', [("[sum(r) for r in m]", "[sum(r[1:]) for r in m]"), ("[list(r) for r in zip(*m)]", "m"),
      ("max(row_sums(transpose(m)))", "min(row_sums(transpose(m)))")],
    lambda rng: (lambda h, w: ([[rng.randint(-5, 9) for _ in range(w)] for _ in range(h)],))(rng.randint(1, 4), rng.randint(1, 4)))

module("merge", "summarize", ["normalize", "merge", "covered"], '''def normalize(iv):
    return [min(iv), max(iv)]


def merge(ivs):
    out = []
    for s, e in sorted(normalize(i) for i in ivs):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def covered(ivs):
    return sum(e - s for s, e in merge(ivs))


def summarize(ivs):
    return [merge(ivs), covered(ivs)]
''', '''def summarize(ivs):
    out = []
    for s, e in sorted([min(i), max(i)] for i in ivs):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [out, sum(e - s for s, e in out)]
''', [("s <= out[-1][1]", "s < out[-1][1]"), ("max(out[-1][1], e)", "e"), ("return [min(iv), max(iv)]", "return list(iv)"),
      ("sum(e - s for", "sum(e - s + 1 for")],
    lambda rng: ([[rng.randint(0, 15), rng.randint(0, 15)] for _ in range(rng.randint(0, 6))],))

module("grades", "report", ["letter", "average"], '''def letter(score):
    if score >= 90:
        return "A"
    if score >= 80:
        return "B"
    if score >= 70:
        return "C"
    return "F"


def average(scores):
    return sum(scores) // len(scores) if scores else 0


def report(students):
    return {name: letter(average(s)) for name, s in sorted(students.items())}
''', '''def report(students):
    out = {}
    for name in sorted(students):
        s = students[name]
        avg = sum(s) // len(s) if s else 0
        out[name] = "A" if avg >= 90 else "B" if avg >= 80 else "C" if avg >= 70 else "F"
    return out
''', [("score >= 80", "score > 80"), ("// len(scores) if scores else 0", "// max(1, len(scores) - 1) if scores else 0"),
      ('    return "C"\n    return "F"', '    return "F"\n    return "C"'), ("score >= 90", "score >= 95")],
    lambda rng: ({pick(rng, ["ana", "ben", "cy", "dee", "eli", "fay"]) + str(i): [rng.choice([70, 79, 80, 81, 89, 90, 95, rng.randint(50, 100)])
                  for _ in range(rng.randint(0, 4))] for i in range(rng.randint(1, 4))},))

module("roman", "roundtrip", ["to_roman", "from_roman"], '''PAIRS = [(1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"), (90, "XC"), (50, "L"), (40, "XL"),
         (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")]


def to_roman(n):
    out = []
    for v, s in PAIRS:
        while n >= v:
            out.append(s)
            n -= v
    return "".join(out)


def from_roman(s):
    val = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
    total = 0
    for i, ch in enumerate(s):
        if i + 1 < len(s) and val[ch] < val[s[i + 1]]:
            total -= val[ch]
        else:
            total += val[ch]
    return total


def roundtrip(nums):
    return [to_roman(sum(nums)), sum(from_roman(to_roman(n)) for n in nums)]
''', '''def roundtrip(nums):
    pairs = [(1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"), (90, "XC"), (50, "L"), (40, "XL"),
             (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")]
    n = sum(nums)
    out = []
    for v, s in pairs:
        while n >= v:
            out.append(s)
            n -= v
    return ["".join(out), sum(nums)]
''', [('(900, "CM"), ', ""), ("val[ch] < val[s[i + 1]]", "val[ch] <= val[s[i + 1]]"), ("while n >= v:", "if n >= v:")],
    lambda rng: ([rng.choice([rng.randint(1, 60), rng.randint(1, 1200), 4, 9, 14, 40, 90, 400, 900, 1994])
                  for _ in range(rng.randint(1, 4))],))


def _run(src: str, entry: str, args):
    ns: Dict[str, Any] = {}
    exec(compile(src, "<module>", "exec"), ns)          # trusted module text from this file (or a mutation of it)
    try:
        return True, json.loads(json.dumps(ns[entry](*json.loads(json.dumps(args)))))
    except Exception as exc:  # noqa: BLE001
        return False, type(exc).__name__


def _call(entry, args):
    return f"{entry}({', '.join(json.dumps(a) for a in args)})"


def swe(rng: random.Random, lvl: int, variant: str) -> Dict[str, Any]:
    name = pick(rng, sorted(M))
    m = M[name]
    task = "refactor" if rng.random() < 0.25 else "bugfix"
    mi = rng.randrange(len(m["mut"]))
    old, new = m["mut"][mi]
    buggy = m["src"].replace(old, new, 1)
    cases, seen = [], set()
    for _ in range(80):
        args = list(m["sampler"](rng))
        key = json.dumps(args)
        if key in seen:
            continue
        seen.add(key)
        ok, exp = _run(m["src"], m["entry"], args)
        if ok:
            cases.append({"args": json.loads(key), "expected": exp})
        if len(cases) >= 12:
            break
    diff = [c for c in cases if _run(buggy, m["entry"], c["args"]) != (True, c["expected"])]
    if not diff:
        return swe(rng, lvl, variant)
    entry = m["entry"]
    if task == "bugfix":
        vis = diff[0]
        rest = [c for c in cases if c is not vis]
        ok, got = _run(buggy, entry, vis["args"])
        shown = f"returned {json.dumps(got)}" if ok else f"raised {got}"
        tid = rng.randrange(2)
        prompt = ([f"The module below is supposed to make `{entry}` work as its code intends, but a test fails:\n"
                   f"  {_call(entry, vis['args'])} {shown}; expected {json.dumps(vis['expected'])}.\n"
                   f"```python\n{buggy}```\nFind and fix the bug. Return the complete corrected module (keep every function: "
                   f"{', '.join(m['helpers'] + [entry])}).",
                   f"Bug report for module `{name}`: calling {_call(entry, vis['args'])} {shown}, but the expected result is "
                   f"{json.dumps(vis['expected'])}.\n```python\n{buggy}```\nFix the defect with a minimal change and reply with the whole module."][tid]
                  + " Reply with exactly one ```python``` block.")
        ref = f"The failing case traces to `{old.strip()}`, which should not be `{new.strip() or '(removed)'}`.\n```python\n{m['src']}```"
        visible, hidden, structure = [vis], rest, f"{name}:bugfix:m{mi}"
        wrong = buggy
    else:
        tid = rng.randrange(2)
        visible, hidden, structure = cases[:2], cases[2:], f"{name}:refactor"
        prompt = ([f"Refactor this function into smaller helpers. Define top-level functions {', '.join(m['helpers'])} and keep "
                   f"`{entry}` with the same signature and exactly the same behaviour (it must use the helpers).\n```python\n{m['mono']}```\n"
                   + "\n".join(f"{_call(entry, c['args'])} == {json.dumps(c['expected'])}" for c in visible),
                   f"Split `{entry}` below into the helper functions {', '.join(m['helpers'])} (all at module top level) without "
                   f"changing any observable result.\n```python\n{m['mono']}```\nExamples that must keep working:\n"
                   + "\n".join(f"{_call(entry, c['args'])} -> {json.dumps(c['expected'])}" for c in visible)][tid]
                  + " Reply with exactly one ```python``` block.")
        ref = f"Extract {', '.join(m['helpers'])} and compose them in `{entry}`.\n```python\n{m['src']}```"
        wrong = buggy
    for c in visible:
        c["category"] = "visible"
    for c in hidden:
        c["category"] = "hidden"
    allc = visible + hidden
    tests = [f"assert {entry}(*{c['args']!r}) == {c['expected']!r}" for c in allc]
    return {"template": f"swe.{task}.t{tid}", "structure": structure, "prompt": prompt, "reference": ref,
            "verifier": {"kind": "code_cases", "entry_point": entry, "cases": allc, "n_hidden": len(hidden),
                         "must_define": m["helpers"] + [entry]},
            "sandbox": {"tests": "\n".join(tests), "buggy": wrong},
            "cost": len(m["src"].splitlines()) + 5 * (task == "refactor"), "cost_measure": "module lines",
            "oracle": {"fn": "swe_spec_all", "args": [name, [[c["args"], c["expected"]] for c in allc]]}}
