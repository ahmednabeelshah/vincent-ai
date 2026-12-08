"""Logical deduction: CNF-SAT with a unique model (or UNSAT) and seating CSPs with a unique solution.

The generator uses a DPLL model counter / backtracking with pruning; the oracle in :mod:`.oracles` enumerates the full
assignment / permutation space. Uniqueness is required (an item with 0 or >= 2 solutions is redrawn), except for the
adversarial ``unsat`` variant whose only correct answer is the string ``"UNSAT"``.
"""
from __future__ import annotations

import random
from typing import Any, Dict, List, Optional

from .common import FINAL_JSON, final, pick

VARS = "pqrstuvwxyz"


def _dpll_count(clauses: List[List[int]], n: int, limit: int = 2) -> List[Dict[int, bool]]:
    sols: List[Dict[int, bool]] = []

    def simplify(cls, lit):
        out = []
        for c in cls:
            if lit in c:
                continue
            nc = [x for x in c if x != -lit]
            if not nc:
                return None
            out.append(nc)
        return out

    def rec(cls, assign):
        if len(sols) >= limit:
            return
        # unit propagation
        while True:
            unit = next((c[0] for c in cls if len(c) == 1), None)
            if unit is None:
                break
            assign = {**assign, abs(unit): unit > 0}
            cls = simplify(cls, unit)
            if cls is None:
                return
        free = [v for v in range(1, n + 1) if v not in assign]
        if not cls:
            # every completion of the free variables is a model
            for mask in range(1 << len(free)):
                if len(sols) >= limit:
                    return
                sols.append({**assign, **{v: bool(mask >> i & 1) for i, v in enumerate(free)}})
            return
        v = free[0] if free else abs(cls[0][0])
        for val in (True, False):
            nc = simplify(cls, v if val else -v)
            if nc is not None:
                rec(nc, {**assign, v: val})
    rec([list(c) for c in clauses], {})
    return sols


def _lit(l: int) -> str:
    return ("¬" if l < 0 else "") + VARS[abs(l) - 1]


def sat(rng: random.Random, lvl: int, variant: str) -> Dict[str, Any]:
    n = 4 + lvl + rng.randint(0, 1)
    width = 3 if n >= 5 else 2
    hidden = {v: rng.random() < 0.5 for v in range(1, n + 1)}
    clauses: List[List[int]] = []
    unsat = variant == "unsat"
    for _ in range(400):
        vs = rng.sample(range(1, n + 1), width)
        c = sorted({v if rng.random() < 0.5 else -v for v in vs}, key=abs)
        if not unsat and not any((l > 0) == hidden[abs(l)] for l in c):
            continue
        clauses.append(c)
        sols = _dpll_count(clauses, n)
        if unsat and not sols:
            break
        if not unsat and len(sols) == 1:
            break
    sols = _dpll_count(clauses, n)
    if (unsat and sols) or (not unsat and len(sols) != 1):
        return sat(rng, lvl, variant)
    tid = rng.randrange(2)
    cnf = " ∧ ".join("(" + " ∨ ".join(_lit(l) for l in c) + ")" for c in clauses)
    names = ", ".join(VARS[:n])
    q = ([f"Find the truth assignment to {names} that satisfies the formula {cnf}. It has exactly one satisfying assignment, or none.",
          f"Boolean variables {names}. Every one of these clauses must be true: " + "; ".join(" or ".join(_lit(l) for l in c) for c in clauses)
          + ". Determine the unique satisfying assignment, if any exists."][tid])
    fmt = FINAL_JSON + ' Use an object mapping each variable to true/false, e.g. {"p": true, ...}, or the string "UNSAT" if no assignment works.'
    if unsat:
        gold: Any = "UNSAT"
        steps = [f"DPLL with unit propagation exhausts every branch over {n} variables without finding a model, so the formula is unsatisfiable."]
    else:
        gold = {VARS[v - 1]: sols[0][v] for v in range(1, n + 1)}
        steps = [f"Unit propagation and case splitting (DPLL) leave exactly one model: "
                 + ", ".join(f"{k}={'T' if b else 'F'}" for k, b in gold.items()) + "."]
    return {"template": f"logic.sat.t{tid}", "structure": f"sat:{'unsat' if unsat else 'sat'}:n{n}:w{width}:c{min(len(clauses) // 4, 6)}",
            "prompt": q + fmt, "reference": final(steps, gold), "verifier": {"kind": "json_answer", "answer": gold},
            "cost": 2 ** n * len(clauses), "cost_measure": "assignments x clauses",
            "oracle": {"fn": "sat_brute", "args": [n, clauses]}}


# ------------------------------------------------------------------ seating CSP
CLUE_KINDS = ("pos", "notpos", "left_of", "before", "adjacent", "not_adjacent", "distance", "end")


def _holds(c, order):
    p = {x: i for i, x in enumerate(order)}
    k = c[0]
    if k == "pos":
        return p[c[1]] == c[2]
    if k == "notpos":
        return p[c[1]] != c[2]
    if k == "left_of":
        return p[c[2]] - p[c[1]] == 1
    if k == "before":
        return p[c[1]] < p[c[2]]
    if k == "adjacent":
        return abs(p[c[1]] - p[c[2]]) == 1
    if k == "not_adjacent":
        return abs(p[c[1]] - p[c[2]]) != 1
    if k == "distance":
        return abs(p[c[1]] - p[c[2]]) == c[3]
    if k == "end":
        return p[c[1]] in (0, len(order) - 1)
    raise KeyError(k)


def _text(c, n):
    k = c[0]
    return {"pos": lambda: f"{c[1]} sits in seat {c[2] + 1}.", "notpos": lambda: f"{c[1]} does not sit in seat {c[2] + 1}.",
            "left_of": lambda: f"{c[1]} sits immediately to the left of {c[2]}.",
            "before": lambda: f"{c[1]} sits somewhere to the left of {c[2]}.",
            "adjacent": lambda: f"{c[1]} and {c[2]} sit next to each other.",
            "not_adjacent": lambda: f"{c[1]} and {c[2]} do not sit next to each other.",
            "distance": lambda: f"There are exactly {c[3] - 1} people between {c[1]} and {c[2]}.",
            "end": lambda: f"{c[1]} sits at one of the two ends."}[k]()


def _count(people, clauses, limit=2):
    """Backtracking seat-by-seat with partial checks on fully placed clauses."""
    n, sols = len(people), []

    def placed_ok(order):
        s = set(order)
        for c in clauses:
            names = [x for x in c[1:] if isinstance(x, str)]
            if all(x in s for x in names):
                # positions are known; evaluate with a padded order
                full = order + [None] * (n - len(order))
                p = {x: i for i, x in enumerate(full) if x is not None}
                k = c[0]
                ok = {"pos": lambda: p[c[1]] == c[2], "notpos": lambda: p[c[1]] != c[2],
                      "left_of": lambda: p[c[2]] - p[c[1]] == 1, "before": lambda: p[c[1]] < p[c[2]],
                      "adjacent": lambda: abs(p[c[1]] - p[c[2]]) == 1, "not_adjacent": lambda: abs(p[c[1]] - p[c[2]]) != 1,
                      "distance": lambda: abs(p[c[1]] - p[c[2]]) == c[3], "end": lambda: p[c[1]] in (0, n - 1)}[k]()
                if not ok:
                    return False
        return True

    def rec(order, rest):
        if len(sols) >= limit:
            return
        if not rest:
            sols.append(list(order))
            return
        for x in sorted(rest):
            order.append(x)
            if placed_ok(order):
                rec(order, rest - {x})
            order.pop()
    rec([], set(people))
    return sols


def seating(rng: random.Random, lvl: int, variant: str) -> Dict[str, Any]:
    from ...generators.base import NAMES
    n = 4 + min(3, lvl // 2 + rng.randint(0, 1))
    people = rng.sample(NAMES, n)
    order = list(people)
    rng.shuffle(order)
    clauses: List[list] = []
    for _ in range(300):
        k = pick(rng, CLUE_KINDS)
        a, b = rng.sample(people, 2)
        c = {"pos": ["pos", a, order.index(a)], "notpos": ["notpos", a, rng.randrange(n)], "left_of": ["left_of", a, b],
             "before": ["before", a, b], "adjacent": ["adjacent", a, b], "not_adjacent": ["not_adjacent", a, b],
             "distance": ["distance", a, b, abs(order.index(a) - order.index(b))], "end": ["end", a]}[k]
        if c[0] == "pos" and sum(x[0] == "pos" for x in clauses) >= n // 2:
            continue
        if not _holds(c, order) or c in clauses:
            continue
        clauses.append(c)
        if len(_count(people, clauses)) == 1:
            break
    sols = _count(people, clauses)
    if len(sols) != 1:
        return seating(rng, lvl, variant)
    if variant == "shuffled":
        rng.shuffle(clauses)
    tid = rng.randrange(2)
    head = [f"{n} people ({', '.join(sorted(people))}) sit in a row of seats numbered 1 to {n} from left to right.",
            f"Seats 1..{n} stand in a line (seat 1 is the leftmost). {', '.join(sorted(people))} each take one seat."][tid]
    body = "\n".join(f"{i + 1}. {_text(c, n)}" for i, c in enumerate(clauses))
    prompt = head + "\n" + body + "\nWho sits in each seat?" + FINAL_JSON + " Use a list of names in seat order, seat 1 first."
    steps = [f"Backtracking seat by seat while checking each clue as soon as its people are placed leaves a single arrangement."]
    kinds = sorted({c[0] for c in clauses})
    return {"template": f"logic.seating.t{tid}", "structure": f"seating:n{n}:" + "+".join(kinds),
            "prompt": prompt, "reference": final(steps, sols[0]), "verifier": {"kind": "json_answer", "answer": sols[0]},
            "cost": len(clauses) * n, "cost_measure": "clues x seats", "oracle": {"fn": "seating_brute", "args": [people, clauses]}}
