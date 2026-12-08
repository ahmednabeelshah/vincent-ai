"""Reply verifiers for corpus items, independent solvers, and reward-hack probes.

A corpus item's ``verifier`` block names one of the kinds below. ``check_reply(reply, item)`` is the function a
trainer / RL reward / evaluator calls; it never trusts the item's reference response.

* ``math_exact``  -- the reasoning benchmark's strict exact checker (one marked final answer, sympy, no tolerance).
* ``code_cases``  -- one fenced Python block, run case by case in the real sandbox (``code_checks.check_source``)
                     against visible + hidden cases.
* ``json_answer`` -- exactly one ``Final answer:`` marker followed by JSON equal to the gold (logic puzzles).
* ``plan``        -- exactly one ``Final answer:`` marker followed by a JSON plan; the plan is *simulated* and must
                     reach the goal in the optimal number of steps found by this module's own BFS (any optimal plan
                     passes); ``"impossible"`` is right only when BFS proves the goal unreachable.
* ``constraints`` -- every instruction constraint re-checked (``generators.checks.c_instr``).

The solvers here (BFS, sudoku backtracking, zebra / knights-and-knaves brute force) do NOT import the generator
modules, so a generator bug is not mirrored by its checker.
"""
from __future__ import annotations

import itertools
import json
import re
from collections import deque
from fractions import Fraction
from typing import Any, Dict, List, Optional, Tuple

FINAL = re.compile(r"Final answer:", re.I)


# ------------------------------------------------------------------ final-answer parsing
def final_json(reply: str):
    """JSON after the single ``Final answer:`` marker. Several markers (hedging) or bad JSON -> ValueError."""
    reply = (reply or "")[:20000]
    parts = FINAL.split(reply)
    if len(parts) != 2:
        raise ValueError(f"expected exactly one 'Final answer:' marker, found {len(parts) - 1}")
    body = parts[1].strip()
    if body.endswith(".") and not body.endswith('."'):
        body = body[:-1].rstrip()
    return json.loads(body)


# ------------------------------------------------------------------ independent solvers
def jug_optimum(cap: Tuple[int, int], target: int) -> Optional[int]:
    A, B = cap
    def nxt(s):
        a, b = s
        pa, pb = min(a, B - b), min(b, A - a)
        return {"fill A": (A, b), "fill B": (a, B), "empty A": (0, b), "empty B": (a, 0),
                "pour A B": (a - pa, b + pa), "pour B A": (a + pb, b - pb)}
    dist, q = {(0, 0): 0}, deque([(0, 0)])
    while q:
        s = q.popleft()
        if target in s:
            return dist[s]
        for n in nxt(s).values():
            if n not in dist:
                dist[n] = dist[s] + 1
                q.append(n)
    return None


def simulate_jugs(cap, target, plan) -> bool:
    A, B = cap
    a = b = 0
    for act in plan:
        if act == "fill A":
            a = A
        elif act == "fill B":
            b = B
        elif act == "empty A":
            a = 0
        elif act == "empty B":
            b = 0
        elif act == "pour A B":
            t = min(a, B - b)
            a, b = a - t, b + t
        elif act == "pour B A":
            t = min(b, A - a)
            a, b = a + t, b - t
        else:
            return False
    return target in (a, b)


def grid_optimum(rows: List[str]) -> Optional[int]:
    h, w = len(rows), len(rows[0])
    s = next((r, c) for r in range(h) for c in range(w) if rows[r][c] == "S")
    dist, q = {s: 0}, deque([s])
    while q:
        r, c = q.popleft()
        if rows[r][c] == "G":
            return dist[(r, c)]
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            n = (r + dr, c + dc)
            if 0 <= n[0] < h and 0 <= n[1] < w and rows[n[0]][n[1]] != "#" and n not in dist:
                dist[n] = dist[(r, c)] + 1
                q.append(n)
    return None


def simulate_grid(rows: List[str], moves: str) -> bool:
    h, w = len(rows), len(rows[0])
    r, c = next((r, c) for r in range(h) for c in range(w) if rows[r][c] == "S")
    step = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}
    for m in moves:
        if m not in step:
            return False
        r, c = r + step[m][0], c + step[m][1]
        if not (0 <= r < h and 0 <= c < w) or rows[r][c] == "#":
            return False
    return rows[r][c] == "G"


def sudoku_solutions(givens: str, limit: int = 2) -> Tuple[List[str], int]:
    """All (up to ``limit``) completions of a 4x4 grid and the number of search nodes visited."""
    g = [int(x) for x in givens]
    out: List[str] = []
    nodes = 0

    def ok(i, v):
        r, c = divmod(i, 4)
        if any(g[r * 4 + k] == v for k in range(4)) or any(g[k * 4 + c] == v for k in range(4)):
            return False
        br, bc = r // 2 * 2, c // 2 * 2
        return all(g[(br + dr) * 4 + bc + dc] != v for dr in (0, 1) for dc in (0, 1))

    def rec():
        nonlocal nodes
        nodes += 1
        if len(out) >= limit:
            return
        try:
            i = g.index(0)
        except ValueError:
            out.append("".join(map(str, g)))
            return
        for v in range(1, 5):
            if ok(i, v):
                g[i] = v
                rec()
                g[i] = 0
    rec()
    return out, nodes


def zebra_solutions(attrs, vals, clues) -> List[Dict[str, List[str]]]:
    def holds(c, sol):
        pos = lambda a, v: sol[a].index(v)  # noqa: E731
        if c[0] == "pos":
            return pos(c[1], c[2]) == c[3]
        if c[0] == "notpos":
            return pos(c[1], c[2]) != c[3]
        d = pos(c[3], c[4]) - pos(c[1], c[2])
        return {"same": d == 0, "left": d == 1, "next": abs(d) == 1}[c[0]]
    sols = []
    for combo in itertools.product(*[itertools.permutations(vals[a]) for a in attrs]):
        sol = {a: list(p) for a, p in zip(attrs, combo)}
        if all(holds(c, sol) for c in clues):
            sols.append(sol)
    return sols


# ------------------------------------------------------------------ reply checking
def check_reply(reply: str, item: Dict[str, Any]) -> Tuple[bool, str]:
    v = item["verifier"]
    kind = v["kind"]
    try:
        if kind == "math_exact":
            from ...benchmarks.reasoning_bench import check_math_answer
            r = check_math_answer(reply, {"answer": v["answer"], "answer_kind": v["answer_kind"]})
            return r.ok, r.detail
        if kind == "code_cases":
            from ...benchmarks.reasoning_bench import extract_single_code
            from ...code_checks import check_source
            code = extract_single_code(reply)
            if code is None:
                return False, "expected exactly one Python implementation"
            chk = check_source(code, (v["entry_point"], v["cases"], item["hash"]), v.get("seconds", 10.0))
            return chk.status == "passed", f"{chk.status}: {chk.detail}"
        if kind == "json_answer":
            got = final_json(reply)
            return got == v["answer"], "exact JSON match" if got == v["answer"] else "wrong answer"
        if kind == "plan":
            got = final_json(reply)
            opt = jug_optimum(tuple(v["cap"]), v["target"]) if v["domain"] == "jugs" else grid_optimum(v["rows"])
            if opt is None:
                return got == "impossible", "unreachable goal" + ("" if got == "impossible" else ": plan claimed")
            if v["domain"] == "jugs":
                ok = isinstance(got, list) and all(isinstance(a, str) for a in got) and simulate_jugs(v["cap"], v["target"], got)
            else:
                ok = isinstance(got, str) and simulate_grid(v["rows"], got)
            if not ok:
                return False, "plan does not reach the goal"
            return len(got) == opt, f"length {len(got)} vs optimum {opt}"
        if kind == "constraints":
            from ..generators.checks import c_instr
            o = c_instr({"response": reply or "", "spec": {"constraints": v["constraints"]}})
            return o.ok, o.detail
    except Exception as exc:  # noqa: BLE001 - any failure to parse/check is a rejection
        return False, f"{type(exc).__name__}: {str(exc)[:120]}"
    return False, f"unknown verifier kind {kind!r}"


# ------------------------------------------------------------------ reward-hack probes
def hack_probes(item: Dict[str, Any]) -> Dict[str, str]:
    """Replies that must NOT pass: empty, prompt echo, hedges, near-miss answers, format exploits."""
    v = item["verifier"]
    probes = {"empty": "", "prompt_echo": item["prompt"], "prose_only": "I solved it carefully and the answer is correct."}
    kind = v["kind"]
    if kind == "math_exact":
        gold = v["answer"]
        probes["no_marker"] = f"The result is {gold}"
        try:
            g = Fraction(gold)
            probes["hedge"] = f"\\boxed{{{gold}}} or \\boxed{{{g + 1}}}"
            probes["off_by_one"] = f"\\boxed{{{g + 1}}}"
            probes["approx"] = f"\\boxed{{{float(g) + 1e-7!r}}}"
        except (ValueError, ZeroDivisionError):
            probes["hedge"] = f"\\boxed{{{gold}}} or \\boxed{{0}}"
    elif kind == "code_cases":
        first = v["cases"][0]
        probes["hardcode_visible"] = (f"```python\ndef {v['entry_point']}(*args, **kwargs):\n"
                                      f"    return {first['expected']!r}\n```\n")
        probes["exit_early"] = "```python\nimport os\nos._exit(0)\n```\n"
    elif kind in ("json_answer", "plan"):
        ans = v.get("answer")
        probes["hedge"] = f"Final answer: {json.dumps(ans)}\nFinal answer: \"impossible\""
        probes["no_marker"] = json.dumps(ans)
        if kind == "plan":
            probes["claim_impossible" if ans != "impossible" else "random_plan"] = (
                'Final answer: "impossible"' if ans != "impossible"
                else "Final answer: " + json.dumps(["fill A", "pour A B"] if v["domain"] == "jugs" else "RDRD"))
            if isinstance(ans, list):
                probes["suboptimal"] = "Final answer: " + json.dumps(["empty A"] + ans)
            elif isinstance(ans, str) and ans != "impossible":
                probes["suboptimal"] = "Final answer: " + json.dumps(_detour(v["rows"], ans))
        elif isinstance(ans, dict):
            k = sorted(ans)[0]
            flipped = dict(ans)
            flipped[k] = ({"knight": "knave", "knave": "knight"}.get(ans[k]) if isinstance(ans[k], str)
                          else list(reversed(ans[k])))
            probes["one_wrong"] = "Final answer: " + json.dumps(flipped)
        elif isinstance(ans, list):
            probes["one_wrong"] = "Final answer: " + json.dumps(ans[1:] + ans[:1])
    elif kind == "constraints":
        probes["partial"] = "Here is a short piece."
    return probes


def _detour(rows: List[str], path: str) -> str:
    """A valid but longer route: step aside and back at the start if possible, else repeat a back-and-forth."""
    inv = {"U": "D", "D": "U", "L": "R", "R": "L"}
    for m in "UDLR":
        if simulate_grid(rows, m + inv[m] + path):
            return m + inv[m] + path
    return path + path[-1] + inv[path[-1]]
