"""Planning generators (state-space search): water jugs and grid navigation.

Each generator returns a draft in the :mod:`vincent.datafactory.generators.base` shape plus the BFS search size
(``spec["search_states"]``) used to calibrate difficulty. Answers are optimal plans found by BFS here; the
independent checker in :mod:`.verify` re-runs its own BFS and simulates the plan, so a generator bug cannot be
mirrored. Edge variants include *unreachable* goals whose correct answer is the literal string ``"impossible"``.
"""
from __future__ import annotations

import json
import random
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

JUG_ACTIONS = ("fill A", "fill B", "empty A", "empty B", "pour A B", "pour B A")
MOVES = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}


def jug_step(state: Tuple[int, int], action: str, cap: Tuple[int, int]) -> Tuple[int, int]:
    a, b = state
    A, B = cap
    if action == "fill A":
        return A, b
    if action == "fill B":
        return a, B
    if action == "empty A":
        return 0, b
    if action == "empty B":
        return a, 0
    if action == "pour A B":
        t = min(a, B - b)
        return a - t, b + t
    if action == "pour B A":
        t = min(b, A - a)
        return a + t, b - t
    raise ValueError(f"unknown action {action!r}")


def _jug_bfs(cap: Tuple[int, int], target: int) -> Tuple[Optional[List[str]], int]:
    start = (0, 0)
    prev: Dict[Tuple[int, int], Tuple[Tuple[int, int], str]] = {}
    seen, q = {start}, deque([start])
    while q:
        s = q.popleft()
        if target in s:
            plan = []
            while s != start:
                s, act = prev[s][0], prev[s][1]
                plan.append(act)
            return plan[::-1], len(seen)
        for act in JUG_ACTIONS:
            n = jug_step(s, act, cap)
            if n not in seen:
                seen.add(n)
                prev[n] = (s, act)
                q.append(n)
    return None, len(seen)


JUG_TEMPLATES = (
    "You have an empty jug A holding {A} liters and an empty jug B holding {B} liters, and unlimited water. "
    "Allowed actions: \"fill A\", \"fill B\", \"empty A\", \"empty B\", \"pour A B\" (pour A into B until A is empty or B is full), "
    "\"pour B A\". Find a shortest action sequence after which one jug contains exactly {t} liters.",
    "Two unmarked containers: A (capacity {A} L) and B (capacity {B} L), both start empty; a tap gives unlimited water. "
    "Using only the moves \"fill A\", \"fill B\", \"empty A\", \"empty B\", \"pour A B\", \"pour B A\" (a pour stops when the source "
    "is empty or the target is full), reach a state where either container holds exactly {t} L in as few moves as possible.",
)
PLAN_FORMAT = (" Answer with a JSON list of the actions in order, e.g. [\"fill A\", \"pour A B\"], or the JSON string "
               "\"impossible\" if no sequence exists.")


def water_jugs(rng: random.Random, lvl: int, *, edge: bool = False) -> Dict[str, Any]:
    hi = 5 + 4 * lvl
    while True:
        A, B = rng.randint(2, hi), rng.randint(2, hi)
        if A == B:
            continue
        if edge:
            g = __import__("math").gcd(A, B)
            if g == 1:
                continue
            t = rng.choice([x for x in range(1, max(A, B)) if x % g])
        else:
            t = rng.randint(1, max(A, B))
        plan, states = _jug_bfs((A, B), t)
        if edge == (plan is None) and (plan is None or len(plan) >= 2):
            break
    tid = rng.randrange(len(JUG_TEMPLATES))
    prompt = JUG_TEMPLATES[tid].format(A=A, B=B, t=t) + PLAN_FORMAT
    answer = "impossible" if plan is None else plan
    if plan is None:
        why = f"Every reachable amount is a multiple of gcd({A}, {B}) = {__import__('math').gcd(A, B)}, and {t} is not."
    else:
        trace, s = [], (0, 0)
        for act in plan:
            s = jug_step(s, act, (A, B))
            trace.append(f"{act} -> (A={s[0]}, B={s[1]})")
        why = f"Breadth-first search over jug states finds a shortest plan of {len(plan)} moves: " + "; ".join(trace) + "."
    return {"task": "water_jugs", "template": f"plan.jugs.t{tid}", "prompt": prompt,
            "response": why + "\nFinal answer: " + json.dumps(answer),
            "spec": {"kind": "jugs", "cap": [A, B], "target": t, "answer": answer, "search_states": states},
            "difficulty": lvl + 1}


GRID_TEMPLATES = (
    "A robot is on a grid map ('#' wall, '.' free, 'S' start, 'G' goal). It moves one cell per step: U, D, L or R, "
    "never into a wall or off the map.\n{grid}\nGive a shortest route from S to G.",
    "Find a minimum-length path on this maze from S to G. Cells marked '#' are blocked; moves are U (up), D (down), "
    "L (left), R (right).\n{grid}\nWhat is the shortest move sequence?",
)
GRID_FORMAT = " Answer with a JSON string of moves such as \"RRDL\", or \"impossible\" if G cannot be reached."


def grid_bfs(rows: List[str]) -> Tuple[Optional[str], int]:
    h, w = len(rows), len(rows[0])
    find = lambda ch: next((r, c) for r in range(h) for c in range(w) if rows[r][c] == ch)  # noqa: E731
    s, g = find("S"), find("G")
    prev: Dict[Tuple[int, int], Tuple[Tuple[int, int], str]] = {}
    seen, q = {s}, deque([s])
    while q:
        cur = q.popleft()
        if cur == g:
            path = []
            while cur != s:
                cur, m = prev[cur]
                path.append(m)
            return "".join(path[::-1]), len(seen)
        for m, (dr, dc) in MOVES.items():
            n = (cur[0] + dr, cur[1] + dc)
            if 0 <= n[0] < h and 0 <= n[1] < w and rows[n[0]][n[1]] != "#" and n not in seen:
                seen.add(n)
                prev[n] = (cur, m)
                q.append(n)
    return None, len(seen)


def grid_path(rng: random.Random, lvl: int, *, edge: bool = False) -> Dict[str, Any]:
    size = 4 + 2 * lvl
    while True:
        cells = [["#" if rng.random() < 0.28 else "." for _ in range(size)] for _ in range(size)]
        free = [(r, c) for r in range(size) for c in range(size) if cells[r][c] == "."]
        if len(free) < 2:
            continue
        (sr, sc), (gr, gc) = rng.sample(free, 2)
        cells[sr][sc], cells[gr][gc] = "S", "G"
        rows = ["".join(r) for r in cells]
        path, states = grid_bfs(rows)
        if (path is None) == edge and (path is None or len(path) >= size // 2):
            break
    tid = rng.randrange(len(GRID_TEMPLATES))
    prompt = GRID_TEMPLATES[tid].format(grid="\n".join(rows)) + GRID_FORMAT
    answer = "impossible" if path is None else path
    why = ("Breadth-first search from S exhausts every reachable cell without meeting G." if path is None else
           f"Breadth-first search from S reaches G after {len(path)} moves; the route is {path}.")
    return {"task": "grid_path", "template": f"plan.grid.t{tid}", "prompt": prompt,
            "response": why + "\nFinal answer: " + json.dumps(answer),
            "spec": {"kind": "grid", "rows": rows, "answer": answer, "search_states": states}, "difficulty": lvl + 1}
