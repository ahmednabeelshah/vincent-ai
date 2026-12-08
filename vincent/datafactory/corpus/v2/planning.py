"""Planning with optimal plans: sliding-tile puzzles, Lights Out, Tower of Hanoi from arbitrary states.

The generator finds an optimal plan by BFS (sliding, Hanoi) or GF(2) elimination (Lights Out). The reply verifier
(``plan2`` in :mod:`.oracles`) simulates the submitted plan and compares its length with an optimum it computes itself
(its own BFS / exhaustive subset search), so any optimal plan passes and a generator bug is not mirrored. The
adversarial ``unreachable`` variant (sliding tiles with odd permutation parity) has the single answer ``"impossible"``.
"""
from __future__ import annotations

import random
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

from .common import FINAL_JSON, final, pick

DIRS = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}


def _slide(state: Tuple[int, ...], w: int, m: str) -> Optional[Tuple[int, ...]]:
    """Move the BLANK (0) in direction m."""
    i = state.index(0)
    r, c = divmod(i, w)
    dr, dc = DIRS[m]
    nr, nc = r + dr, c + dc
    h = len(state) // w
    if not (0 <= nr < h and 0 <= nc < w):
        return None
    j = nr * w + nc
    s = list(state)
    s[i], s[j] = s[j], s[i]
    return tuple(s)


def _bfs_slide(start, goal, w):
    prev = {start: None}
    q = deque([start])
    while q:
        s = q.popleft()
        if s == goal:
            path = []
            while prev[s] is not None:
                s, m = prev[s]
                path.append(m)
            return "".join(reversed(path)), len(prev)
        for m in "UDLR":
            n = _slide(s, w, m)
            if n is not None and n not in prev:
                prev[n] = (s, m)
                q.append(n)
    return None, len(prev)


def _board(state, w):
    return "\n".join(" ".join(str(x) if x else "_" for x in state[r * w:(r + 1) * w]) for r in range(len(state) // w))


def sliding(rng: random.Random, lvl: int, variant: str) -> Dict[str, Any]:
    h, w = pick(rng, [(2, 3), (2, 3), (3, 3)] if lvl >= 2 else [(2, 2), (2, 3)])
    goal = tuple(list(range(1, h * w)) + [0])
    if variant == "unreachable":
        h, w = 2, 3
        goal = tuple(list(range(1, 6)) + [0])
        s = list(goal)
        s[0], s[1] = s[1], s[0]
        start = tuple(s)
        for _ in range(rng.randint(5, 30)):
            n = _slide(start, w, pick(rng, "UDLR"))
            start = n or start
        plan, states = _bfs_slide(start, goal, w)
        assert plan is None
    else:
        while True:
            start = goal
            for _ in range(rng.randint(4, 8 + 6 * lvl)):
                n = _slide(start, w, pick(rng, "UDLR"))
                start = n or start
            plan, states = _bfs_slide(start, goal, w)
            if plan and len(plan) >= 2 + lvl:
                break
    tid = rng.randrange(2)
    prompt = ([f"A {h}×{w} sliding puzzle ('_' is the blank):\n{_board(start, w)}\nGoal:\n{_board(goal, w)}\n"
               f"A move slides the BLANK one cell Up, Down, Left or Right (swapping it with that tile). Find a shortest move sequence.",
               f"Solve this {h}×{w} tile puzzle in the fewest moves. Current:\n{_board(start, w)}\nTarget:\n{_board(goal, w)}\n"
               f"Each move is a letter U/D/L/R giving the direction the empty cell '_' moves."][tid]
              + FINAL_JSON + ' Use a string of moves like "ULDR", or "impossible" if the target cannot be reached.')
    if plan is None:
        steps = ["The two configurations differ by an odd permutation of the tiles (blank on the same parity), and a breadth-first search "
                 f"over all {states} reachable states never meets the goal."]
        ans: Any = "impossible"
    else:
        steps = [f"Breadth-first search over board states ({states} visited) gives an optimal {len(plan)}-move solution: {plan}."]
        ans = plan
    return {"template": f"plan.slide.t{tid}", "structure": f"slide:{h}x{w}:{'impossible' if plan is None else 'L' + str(min(len(plan) // 3, 6))}",
            "prompt": prompt, "reference": final(steps, ans),
            "verifier": {"kind": "plan2", "domain": "slide", "w": w, "start": list(start), "goal": list(goal), "answer": ans},
            "cost": states, "cost_measure": "BFS states", "oracle": None}


def _press(board: int, n: int, k: int) -> int:
    r, c = divmod(k, n)
    for dr, dc in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
        rr, cc = r + dr, c + dc
        if 0 <= rr < n and 0 <= cc < n:
            board ^= 1 << (rr * n + cc)
    return board


def _lights_min(board: int, n: int) -> Optional[List[int]]:
    """Minimum press set via GF(2) elimination + enumeration of the null space."""
    N = n * n
    rows = []
    for cell in range(N):
        mask = 0
        for k in range(N):
            if _press(0, n, k) >> cell & 1:
                mask |= 1 << k
        rows.append([mask, board >> cell & 1])
    piv_cols, r = [], 0
    for col in range(N):
        p = next((i for i in range(r, N) if rows[i][0] >> col & 1), None)
        if p is None:
            continue
        rows[r], rows[p] = rows[p], rows[r]
        for i in range(N):
            if i != r and rows[i][0] >> col & 1:
                rows[i][0] ^= rows[r][0]
                rows[i][1] ^= rows[r][1]
        piv_cols.append(col)
        r += 1
    if any(rows[i][1] for i in range(r, N)):
        return None
    free = [c for c in range(N) if c not in piv_cols]
    best = None
    for fm in range(1 << len(free)):
        x = 0
        for i, c in enumerate(free):
            if fm >> i & 1:
                x |= 1 << c
        for i, col in enumerate(piv_cols):
            bit = rows[i][1]
            for c in free:
                if rows[i][0] >> c & 1 and x >> c & 1:
                    bit ^= 1
            if bit:
                x |= 1 << col
        if best is None or bin(x).count("1") < bin(best).count("1"):
            best = x
    return [k for k in range(N) if best >> k & 1]


def lights(rng: random.Random, lvl: int, variant: str) -> Dict[str, Any]:
    n = 3 if lvl < 3 else pick(rng, [3, 4])
    while True:
        board = 0
        for k in rng.sample(range(n * n), rng.randint(2, 3 + lvl)):
            board = _press(board, n, k)
        sol = _lights_min(board, n)
        if sol and len(sol) >= 2:
            break
    grid = "\n".join("".join("#" if board >> (r * n + c) & 1 else "." for c in range(n)) for r in range(n))
    tid = rng.randrange(2)
    prompt = ([f"Lights Out on a {n}×{n} board ('#' = on, '.' = off):\n{grid}\nPressing a cell toggles it and its up/down/left/right neighbours. "
               f"Cells are numbered 0..{n * n - 1} row by row. Find a set of presses of minimum size that turns every light off.",
               f"{n}×{n} toggle grid:\n{grid}\nA press at cell k (k = row·{n} + column, from 0) flips that cell and its orthogonal neighbours. "
               f"Which cells should be pressed (fewest presses) so all cells end up '.'?"][tid]
              + FINAL_JSON + " Use a sorted list of cell numbers, e.g. [0, 4, 8].")
    steps = [f"Over GF(2) each press is a vector; elimination plus a search over the null space gives a minimum press set {sol} "
             f"({len(sol)} presses)."]
    return {"template": f"plan.lights.t{tid}", "structure": f"lights:{n}:k{len(sol)}", "prompt": prompt, "reference": final(steps, sol),
            "verifier": {"kind": "plan2", "domain": "lights", "n": n, "board": board, "answer": sol},
            "cost": len(sol) * n * n, "cost_measure": "presses x cells", "oracle": None}


def _hanoi_bfs(start: Tuple[int, ...], goal: Tuple[int, ...]):
    """State: peg of each disk (disk 0 smallest). Moves 'XY' = top disk of peg X to peg Y."""
    def moves(s):
        tops = {}
        for d in range(len(s) - 1, -1, -1):
            tops[s[d]] = d
        for a in range(3):
            if a not in tops:
                continue
            for b in range(3):
                if a != b and (b not in tops or tops[b] > tops[a]):
                    t = list(s)
                    t[tops[a]] = b
                    yield "ABC"[a] + "ABC"[b], tuple(t)
    prev = {start: None}
    q = deque([start])
    while q:
        s = q.popleft()
        if s == goal:
            out = []
            while prev[s] is not None:
                s, m = prev[s]
                out.append(m)
            return out[::-1], len(prev)
        for m, t in moves(s):
            if t not in prev:
                prev[t] = (s, m)
                q.append(t)
    return None, len(prev)


def hanoi(rng: random.Random, lvl: int, variant: str) -> Dict[str, Any]:
    n = 3 + min(2, lvl // 2)
    while True:
        start = tuple(rng.randrange(3) for _ in range(n))
        goal = tuple([rng.randrange(3)] * n) if rng.random() < 0.6 else tuple(rng.randrange(3) for _ in range(n))
        plan, states = _hanoi_bfs(start, goal)
        if plan and len(plan) >= 3:
            break
    def show(s):
        return "; ".join(f"peg {'ABC'[p]}: " + (", ".join(str(d + 1) for d in range(n - 1, -1, -1) if s[d] == p) or "empty") for p in range(3))
    tid = rng.randrange(2)
    prompt = ([f"Tower of Hanoi with {n} disks (1 = smallest), listed bottom to top. Start: {show(start)}. Goal: {show(goal)}. "
               f"A move takes the top disk of one peg to another peg, never onto a smaller disk. Find a shortest sequence of moves.",
               f"Disks 1..{n} (1 smallest) sit on pegs A, B, C (bottom to top): {show(start)}. Reach {show(goal)} in the minimum number of legal moves "
               f"(one top disk at a time, never larger on smaller)."][tid]
              + FINAL_JSON + ' Use a list of two-letter moves like ["AC", "AB"] (from-peg then to-peg).')
    steps = [f"BFS over the 3^{n} = {3 ** n} disk-to-peg states finds an optimal {len(plan)}-move plan: {' '.join(plan)}."]
    return {"template": f"plan.hanoi.t{tid}", "structure": f"hanoi:n{n}:{'tower' if len(set(goal)) == 1 else 'mixed'}:L{min(len(plan) // 4, 5)}",
            "prompt": prompt, "reference": final(steps, plan),
            "verifier": {"kind": "plan2", "domain": "hanoi", "n": n, "start": list(start), "goal": list(goal), "answer": plan},
            "cost": len(plan), "cost_measure": "optimal plan length", "oracle": None}
