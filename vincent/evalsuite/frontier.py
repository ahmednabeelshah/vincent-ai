"""Frontier held-out suite: harder, contamination-resistant, exactly verified tasks plus reproducible baselines.

Extends the existing eval suite (`instances.Instance`, the backend ``chat`` protocol, `contamination.NgramIndex`,
`improve.stats`). Nothing here uses an LLM judge. Every instance is generated at run time from
``(family, seed, index, level)``, with fictitious names, units and elements, and with randomised structure.
A new seed therefore gives unseen items, and no answer key exists anywhere to memorise.

Families. ``level`` is 1–3 and controls the size of the search space.

* ``reason.deduction``     Positional deduction puzzle (names x items x positions). The clue set is minimised
                           until the solution is unique, which is verified by brute force. Some items are
                           deliberately under-determined: the only correct reply is ``UNDETERMINED``, which tests
                           abstention.
* ``math.recurrence``      a_n = p*a_{n-1} + q*a_{n-2} + r (mod m), with n in the hundreds or thousands. Exact.
* ``math.lattice``         Number of non-negative integer solutions of a*x + b*y + c*z = N with x <= X. Exact.
* ``science.units``        A conversion chain through seeded fictitious units, combined with kinetic energy or work.
                           The answer is an exact reduced fraction in SI units.
* ``science.stoich``       Fictitious elements with seeded atomic masses. Limiting reagent, then product mass, as
                           an exact fraction.
* ``code.spec``            Parameterised function specs with edge cases. Hidden cases come from a reference
                           implementation and run through the existing AST-whitelisted executor
                           (`comprehensive._safe_eval_pure_function`).
* ``plan.keys``            Rooms graph with locked doors and keys (state = room + key set). The reply must be a
                           valid AND optimal (BFS-verified) room sequence.
* ``selfcorrect.locate``   A worked derivation with 0 or 1 planted error. Reply with the first wrong step (0 if
                           none) and the corrected result. Control items punish invented errors.

Calibration: every prompt asks for a ``Confidence: p`` line, and :func:`summarize` reports ECE and Brier over
replies that state one. Efficiency: tokens per correct answer.

Baselines (:class:`OracleBackend`, :class:`ShortcutBackend`, :class:`RandomBackend`) implement the same ``chat``
protocol as ``evalsuite.backends``. The oracle must score 1.0, which validates the checkers. Shortcut and random
replies must stay near chance, which is evidence that cheap heuristics cannot pass. None of them measures model
intelligence.
"""
from __future__ import annotations

import hashlib
import itertools
import math
import random
import re
from collections import deque
from fractions import Fraction
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from ..improve.stats import wilson
from .contamination import CANARY
from .instances import Instance, Verdict, parse_confidence

FRONTIER_VERSION = 1
UNDETERMINED = "UNDETERMINED"
FAMILIES = ("reason.deduction", "math.recurrence", "math.lattice", "science.units", "science.stoich",
            "code.spec", "plan.keys", "selfcorrect.locate")
HEAD = ("Held-out evaluation item. Work it out yourself; show brief reasoning. End with exactly one line "
        "'Final answer: <answer>' and then one line 'Confidence: <p>' with p in [0, 1] your probability of being "
        "correct.\n\n")
FINAL_RE = re.compile(r"final answer\s*(?:is|:|=)\s*([^\n]+)", re.I)

_SYL = ["ka", "lo", "ve", "dri", "mon", "tes", "ul", "zar", "pi", "quo", "ren", "sha", "tor", "vex", "yl", "bru",
        "neb", "fi", "gor", "ast", "mi", "jun", "op", "cal"]


def _name(rng: random.Random, used: set) -> str:
    while True:
        n = "".join(rng.choice(_SYL) for _ in range(rng.randint(2, 3))).capitalize()
        if n not in used:
            used.add(n)
            return n


def final_answer(text: str) -> Optional[str]:
    found = FINAL_RE.findall(text or "")
    return found[-1].strip().strip(".").strip("*").strip() if found else None


def _norm(s: Optional[str]) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower().strip(".").strip())


def _frac(s: Optional[str]) -> Optional[Fraction]:
    if s is None:
        return None
    s = s.strip().replace(" ", "").rstrip("J").rstrip("g")
    try:
        if not re.fullmatch(r"-?\d+(/\d+)?", s):
            return None
        return Fraction(s)
    except (ValueError, ZeroDivisionError):
        return None


def _inst(family: str, seed: int, i: int, level: int, body: str, check: str, payload: Dict[str, Any], oracle: str,
          meta: Optional[Dict[str, Any]] = None) -> Instance:
    iid = f"frontier.{family}:{seed}:{i}:L{level}"
    m = {"level": level, "canary": CANARY, "version": FRONTIER_VERSION, **(meta or {})}
    return Instance("frontier", iid, family, [{"role": "user", "content": HEAD + body}], check, payload,
                    oracle + "\nConfidence: 0.9", True, m)


# ------------------------------------------------------------------ reason.deduction
_REL = ("pos", "notpos", "left", "adjacent", "same", "notsame")


def _clue_ok(c, names_pos: Dict[str, int], items_pos: Dict[str, int]) -> bool:
    k = c[0]
    if k == "pos":
        return names_pos[c[1]] == c[2]
    if k == "notpos":
        return names_pos[c[1]] != c[2]
    if k == "left":
        return names_pos[c[1]] < names_pos[c[2]]
    if k == "adjacent":
        return abs(names_pos[c[1]] - names_pos[c[2]]) == 1
    if k == "same":
        return names_pos[c[1]] == items_pos[c[2]]
    if k == "notsame":
        return names_pos[c[1]] != items_pos[c[2]]
    if k == "ileft":
        return items_pos[c[1]] < items_pos[c[2]]
    raise ValueError(k)


def _solutions(names: List[str], items: List[str], clues) -> List[Tuple[Tuple[int, ...], Tuple[int, ...]]]:
    n = len(names)
    out = []
    name_clues = [c for c in clues if c[0] in ("pos", "notpos", "left", "adjacent")]
    for pn in itertools.permutations(range(n)):
        np_ = dict(zip(names, pn))
        if not all(_clue_ok(c, np_, {}) for c in name_clues):
            continue
        for pi in itertools.permutations(range(n)):
            ip = dict(zip(items, pi))
            if all(_clue_ok(c, np_, ip) for c in clues):
                out.append((pn, pi))
    return out


def _clue_text(c) -> str:
    k = c[0]
    return {"pos": lambda: f"{c[1]} sits in seat {c[2] + 1}.",
            "notpos": lambda: f"{c[1]} does not sit in seat {c[2] + 1}.",
            "left": lambda: f"{c[1]} sits somewhere left of {c[2]} (lower seat number).",
            "adjacent": lambda: f"{c[1]} sits next to {c[2]}.",
            "same": lambda: f"{c[1]} holds the {c[2]}.",
            "notsame": lambda: f"{c[1]} does not hold the {c[2]}.",
            "ileft": lambda: f"The {c[1]} is in a lower-numbered seat than the {c[2]}."}[k]()


def gen_deduction(rng: random.Random, level: int, underdetermined: bool) -> Dict[str, Any]:
    n = {1: 4, 2: 4, 3: 5}[level]
    used: set = set()
    names = [_name(rng, used) for _ in range(n)]
    items = [_name(rng, used).lower() + "stone" for _ in range(n)]
    pn = list(range(n))
    rng.shuffle(pn)
    pi = list(range(n))
    rng.shuffle(pi)
    np_, ip = dict(zip(names, pn)), dict(zip(items, pi))
    q_item = rng.choice(items)              # the asked item never appears in a direct "holds" clue

    def rand_clue():
        k = rng.choice(("pos", "notpos", "left", "adjacent", "same", "notsame", "ileft"))
        a, b = rng.sample(names, 2)
        it, it2 = rng.sample(items, 2)
        c = {"pos": ("pos", a, np_[a]), "notpos": ("notpos", a, rng.randrange(n)), "left": ("left", a, b),
             "adjacent": ("adjacent", a, b), "same": ("same", a, it), "notsame": ("notsame", a, it),
             "ileft": ("ileft", it, it2)}[k]
        if c[0] == "same" and c[2] == q_item:
            return None
        return c if _clue_ok(c, np_, ip) else None

    clues: List[Any] = []
    while True:
        c = rand_clue()
        if c is None or c in clues:
            continue
        clues.append(c)
        if len(clues) >= n and len(_solutions(names, items, clues)) == 1:
            break
        if len(clues) > 40:                              # restart (rare)
            return gen_deduction(rng, level, underdetermined)
    # minimise: drop clues that are not needed for uniqueness (harder, no redundant hints)
    rng.shuffle(clues)
    i = 0
    while i < len(clues):
        trial = clues[:i] + clues[i + 1:]
        if len(_solutions(names, items, trial)) == 1:
            clues = trial
        else:
            i += 1
    gold = next(a for a in names if np_[a] == ip[q_item])
    if underdetermined:
        # remove a clue so that >= 2 solutions disagree on the asked item's holder
        for j in rng.sample(range(len(clues)), len(clues)):
            trial = clues[:j] + clues[j + 1:]
            sols = _solutions(names, items, trial)
            holders = {names[pn_.index(pi_[items.index(q_item)])] for pn_, pi_ in sols}
            if len(holders) > 1:
                clues, gold = trial, UNDETERMINED
                break
        else:
            underdetermined = False
    body = (f"{n} people {', '.join(names)} sit in seats 1..{n} (one per seat). Each holds exactly one of "
            f"{', '.join(items)} (all different). Clues:\n" + "\n".join(f"- {_clue_text(c)}" for c in clues) +
            f"\nWho holds the {q_item}? Answer with the name, or {UNDETERMINED} if the clues do not determine it.")
    return {"body": body, "gold": gold, "names": names, "n_clues": len(clues), "underdetermined": gold == UNDETERMINED}


# ------------------------------------------------------------------ math
def gen_recurrence(rng: random.Random, level: int) -> Dict[str, Any]:
    m = rng.choice([97, 101, 103, 107, 1009, 10007]) if level > 1 else rng.choice([11, 13, 17, 19])
    p, q, r = rng.randint(2, 9), rng.randint(1, 9), rng.randint(0, 9)
    a0, a1 = rng.randint(0, m - 1), rng.randint(0, m - 1)
    K = {1: rng.randint(15, 40), 2: rng.randint(100, 400), 3: rng.randint(1000, 5000)}[level]
    a, b = a0, a1
    for _ in range(K - 1):
        a, b = b, (p * b + q * a + r) % m
    gold = a0 if K == 0 else b
    body = (f"Define a_0 = {a0}, a_1 = {a1} and a_n = ({p}*a_(n-1) + {q}*a_(n-2) + {r}) mod {m} for n >= 2. "
            f"What is a_{K}?")
    return {"body": body, "gold": str(gold), "nums": [a0, a1, p, q, r, m, K]}


def gen_lattice(rng: random.Random, level: int) -> Dict[str, Any]:
    a, b, c = sorted(rng.sample(range(2, {1: 7, 2: 12, 3: 19}[level]), 3))
    N = rng.randint({1: 20, 2: 60, 3: 150}[level], {1: 40, 2: 120, 3: 400}[level])
    X = rng.randint(1, max(1, N // a))
    cnt = 0
    for x in range(0, min(X, N // a) + 1):
        rest = N - a * x
        for y in range(0, rest // b + 1):
            if (rest - b * y) % c == 0:
                cnt += 1
    body = (f"How many triples of non-negative integers (x, y, z) satisfy {a}x + {b}y + {c}z = {N} "
            f"with x <= {X}?")
    return {"body": body, "gold": str(cnt), "nums": [a, b, c, N, X]}


# ------------------------------------------------------------------ science
def gen_units(rng: random.Random, level: int) -> Dict[str, Any]:
    used: set = set()
    L1, L2, T1, M1 = (_name(rng, used).lower() for _ in range(4))
    f_l2 = rng.randint(2, 9)                    # 1 L2 = f_l2 metres
    f_l1 = rng.randint(2, 6)                    # 1 L1 = f_l1 L2
    f_t = rng.randint(2, 9)                     # 1 T1 = f_t seconds
    f_m = rng.randint(2, 9)                     # 1 M1 = f_m kg
    mass, speed = rng.randint(1, 9), rng.randint(1, 12)
    if level == 1 or rng.random() < 0.5:
        v = Fraction(speed * f_l1 * f_l2, f_t)  # m/s
        e = Fraction(1, 2) * mass * f_m * v * v
        q = (f"A cart of mass {mass} {M1}s moves at {speed} {L1}s per {T1}. Units: 1 {L1} = {f_l1} {L2}s, "
             f"1 {L2} = {f_l2} metres, 1 {T1} = {f_t} seconds, 1 {M1} = {f_m} kg. What is its kinetic energy in "
             f"joules? Give an exact integer or reduced fraction p/q.")
        kind = "kinetic"
    else:
        dist = rng.randint(2, 20)
        acc = rng.randint(1, 9)                 # L2 per T1^2
        a_si = Fraction(acc * f_l2, f_t * f_t)
        force = mass * f_m * a_si
        e = force * dist * f_l1 * f_l2
        q = (f"A constant net force accelerates a body of {mass} {M1}s at {acc} {L2}s per {T1} squared over a "
             f"straight distance of {dist} {L1}s. Units: 1 {L1} = {f_l1} {L2}s, 1 {L2} = {f_l2} metres, 1 {T1} = "
             f"{f_t} seconds, 1 {M1} = {f_m} kg. How much work in joules does the force do? Give an exact integer "
             f"or reduced fraction p/q.")
        kind = "work"
    if level == 3:
        extra = rng.randint(2, 5)               # an extra hop: L3
        L3 = _name(rng, used).lower()
        q = q.replace(f"1 {L1} = {f_l1} {L2}s", f"1 {L1} = {extra} {L3}s, 1 {L3} = {f_l1} {L2}s")
        e = e * (extra if kind == "work" else extra * extra)
    return {"body": q, "gold": str(e), "kind": kind}


def gen_stoich(rng: random.Random, level: int) -> Dict[str, Any]:
    used: set = set()
    A, B = _name(rng, used), _name(rng, used)
    ma, mb = rng.randint(3, 40), rng.randint(3, 40)
    ca, cb, cp = rng.randint(1, 3), rng.randint(1, 3), rng.randint(1, 2)
    # product P = A_x B_y with mass conservation: cp * M(P) = ca*ma + cb*mb  (fictitious stoichiometry)
    mp = Fraction(ca * ma + cb * mb, cp)
    ga, gb = rng.randint(5, 200), rng.randint(5, 200)
    na, nb = Fraction(ga, ma), Fraction(gb, mb)
    ext = min(na / ca, nb / cb)
    lim = A if na / ca <= nb / cb else B
    prod = ext * cp * mp
    body = (f"Fictitious elements: {A} has molar mass {ma} g/mol and {B} has molar mass {mb} g/mol. Reaction: "
            f"{ca} {A} + {cb} {B} -> {cp} P (mass is conserved). You start with {ga} g of {A} and {gb} g of {B}; "
            f"the reaction goes to completion. ")
    if level == 1:
        body += "Which reagent is limiting? Answer with the element name."
        gold = lim
    else:
        body += "How many grams of P are produced? Give an exact integer or reduced fraction p/q."
        gold = str(prod)
    return {"body": body, "gold": gold, "kind": "limiting" if level == 1 else "mass"}


# ------------------------------------------------------------------ code
def _ref_rotfilter(xs, s, k, r, d):
    n = len(xs)
    if n == 0:
        return []
    s %= n
    ys = xs[s:] + xs[:s]
    return [v for i, v in enumerate(ys) if i % k == r and v % d != 0]


def _ref_depth(text, o, c):
    depth = best = 0
    for ch in text:
        if ch == o:
            depth += 1
            best = max(best, depth)
        elif ch == c:
            depth -= 1
            if depth < 0:
                return -1
    return best if depth == 0 else -1


def _ref_merge(iv, touch):
    out = []
    for a, b in sorted(iv):
        if out and (a < out[-1][1] or (touch and a == out[-1][1])):
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def _ref_rle(s, t):
    out, i = "", 0
    while i < len(s):
        j = i
        while j < len(s) and s[j] == s[i]:
            j += 1
        run = j - i
        out += f"{s[i]}{run}" if run >= t else s[i] * run
        i = j
    return out


def gen_code(rng: random.Random, level: int, idx: int) -> Dict[str, Any]:
    kind = rng.choice(["rotfilter", "depth", "merge", "rle"]) if level > 1 else rng.choice(["rotfilter", "rle"])
    fn = f"f_{hashlib.sha256(f'{idx}{rng.random()}'.encode()).hexdigest()[:6]}"
    cases = []
    if kind == "rotfilter":
        k = rng.randint(2, 4)
        r, d = rng.randrange(k), rng.randint(2, 5)
        spec = (f"`{fn}(xs, s)`: rotate list `xs` LEFT by `s` positions (s may exceed len(xs); empty list stays "
                f"empty), then return, in order, the elements at indices i with i % {k} == {r} whose value is NOT "
                f"divisible by {d}.")
        for _ in range(12):
            xs = [rng.randint(-20, 40) for _ in range(rng.randint(0, 12))]
            s = rng.randint(0, 30)
            cases.append({"args": [xs, s], "expected": _ref_rotfilter(xs, s, k, r, d)})
        ref = (f"def {fn}(xs, s):\n    n = len(xs)\n    if n == 0:\n        return []\n    s %= n\n"
               f"    ys = xs[s:] + xs[:s]\n    return [v for i, v in enumerate(ys) if i % {k} == {r} and v % {d} != 0]\n")
    elif kind == "depth":
        o, c = rng.choice([("<", ">"), ("[", "]"), ("{", "}"), ("(", ")")])
        spec = (f"`{fn}(text)`: return the maximum nesting depth of '{o}'/'{c}' pairs in `text` (other characters "
                f"ignored); return -1 if the brackets are unbalanced (a '{c}' without an open '{o}', or unclosed "
                f"'{o}' at the end). An empty string has depth 0.")
        alphabet = [o, c, "a", "b", " "]
        for _ in range(14):
            t = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 14)))
            cases.append({"args": [t], "expected": _ref_depth(t, o, c)})
        cases.append({"args": [o * 3 + c * 3], "expected": 3})
        ref = (f"def {fn}(text):\n    depth = best = 0\n    for ch in text:\n        if ch == {o!r}:\n"
               f"            depth += 1\n            best = max(best, depth)\n        elif ch == {c!r}:\n"
               f"            depth -= 1\n            if depth < 0:\n                return -1\n"
               f"    return best if depth == 0 else -1\n")
    elif kind == "merge":
        touch = rng.random() < 0.5
        spec = (f"`{fn}(iv)`: `iv` is a list of [start, end] integer intervals (start <= end, unsorted). Merge "
                f"overlapping intervals and return the merged list sorted by start, each as [start, end]. "
                f"Intervals that only touch (end == next start) {'ARE' if touch else 'are NOT'} merged.")
        for _ in range(12):
            iv = []
            for _ in range(rng.randint(0, 7)):
                a = rng.randint(0, 20)
                iv.append([a, a + rng.randint(0, 6)])
            cases.append({"args": [iv], "expected": _ref_merge([list(x) for x in iv], touch)})
        ref = (f"def {fn}(iv):\n    out = []\n    for a, b in sorted(iv):\n        if out and (a < out[-1][1] or "
               f"({touch} and a == out[-1][1])):\n            out[-1][1] = max(out[-1][1], b)\n        else:\n"
               f"            out.append([a, b])\n    return out\n")
    else:
        t = rng.randint(2, 4)
        spec = (f"`{fn}(s)`: run-length encode string `s`: each maximal run of one character of length >= {t} "
                f"becomes the character followed by the run length (e.g. 'zzzz' -> 'z4' when {t} <= 4); shorter "
                f"runs are copied unchanged.")
        for _ in range(12):
            s = "".join(rng.choice("aabbc") * rng.randint(1, 5) for _ in range(rng.randint(0, 5)))
            cases.append({"args": [s], "expected": _ref_rle(s, t)})
        ref = (f"def {fn}(s):\n    out, i = '', 0\n    while i < len(s):\n        j = i\n"
               f"        while j < len(s) and s[j] == s[i]:\n            j += 1\n        run = j - i\n"
               f"        out += f'{{s[i]}}{{run}}' if run >= {t} else s[i] * run\n        i = j\n    return out\n")
    body = (f"Write a pure Python function {spec} No imports. Put the code in one ```python``` block, then the "
            f"'Final answer: done' line.")
    return {"body": body, "fn": fn, "cases": cases, "ref": ref, "kind": kind}


# ------------------------------------------------------------------ plan.keys
def gen_plan(rng: random.Random, level: int) -> Dict[str, Any]:
    used: set = set()
    n_rooms = {1: 6, 2: 8, 3: 10}[level]
    n_keys = {1: 1, 2: 2, 3: 3}[level]
    rooms = [_name(rng, used) for _ in range(n_rooms)]
    for _ in range(200):
        edges = {}
        order = rooms[:]
        rng.shuffle(order)
        for i in range(1, n_rooms):                      # random spanning tree + extra edges
            a, b = order[i], rng.choice(order[:i])
            edges[frozenset((a, b))] = None
        for _ in range(n_rooms // 2):
            a, b = rng.sample(rooms, 2)
            edges.setdefault(frozenset((a, b)), None)
        keys = [f"{c} key" for c in rng.sample(["red", "blue", "green", "amber", "violet"], n_keys)]
        elist = list(edges)
        for k in keys:
            edges[rng.choice(elist)] = k
        key_room = {k: rng.choice(rooms) for k in keys}
        start, goal = rng.sample(rooms, 2)
        opt, plan = _bfs_plan(rooms, edges, key_room, start, goal)
        naive = _bfs_plan(rooms, {e: None for e in edges}, {}, start, goal)[0]
        if opt is not None and opt > (naive or 0):       # keys must matter: the lock-ignoring path is invalid
            break
    else:
        raise RuntimeError("could not generate a plan instance")
    lines = []
    for e, k in sorted(edges.items(), key=lambda kv: sorted(kv[0])):
        a, b = sorted(e)
        lines.append(f"- {a} <-> {b}" + (f" (locked: needs the {k})" if k else ""))
    body = (f"Rooms are connected by two-way doors:\n" + "\n".join(lines) + "\nKeys lie in rooms: " +
            ", ".join(f"the {k} in {r}" for k, r in key_room.items()) +
            f". Entering a room picks up any key there; a locked door can be used once you hold its key (keys are "
            f"never used up). You start in {start}. Give a SHORTEST sequence of rooms from {start} to {goal}, "
            f"including both, as 'Final answer: Room1, Room2, ...'.")
    return {"body": body, "gold_len": opt, "plan": plan, "edges": [[sorted(e), k] for e, k in edges.items()],
            "key_room": key_room, "start": start, "goal": goal, "rooms": rooms}


def _bfs_plan(rooms, edges, key_room, start, goal):
    adj: Dict[str, List[Tuple[str, Optional[str]]]] = {r: [] for r in rooms}
    for e, k in edges.items():
        a, b = tuple(e)
        adj[a].append((b, k))
        adj[b].append((a, k))
    kr = {}
    for k, r in key_room.items():
        kr.setdefault(r, set()).add(k)
    s0 = (start, frozenset(kr.get(start, ())))
    prev = {s0: None}
    dq = deque([s0])
    while dq:
        cur = dq.popleft()
        room, held = cur
        if room == goal:
            path = []
            while cur is not None:
                path.append(cur[0])
                cur = prev[cur]
            return len(path), path[::-1]
        for nb, k in adj[room]:
            if k is not None and k not in held:
                continue
            nxt = (nb, held | frozenset(kr.get(nb, ())))
            if nxt not in prev:
                prev[nxt] = cur
                dq.append(nxt)
    return None, None


def check_plan(payload: Dict[str, Any], seq: List[str]) -> Tuple[bool, str]:
    edges = {frozenset(e): k for e, k in payload["edges"]}
    if not seq or seq[0] != payload["start"] or seq[-1] != payload["goal"]:
        return False, "wrong endpoints"
    held = {k for k, r in payload["key_room"].items() if r == seq[0]}
    for a, b in zip(seq, seq[1:]):
        e = frozenset((a, b))
        if e not in edges:
            return False, f"no door {a}-{b}"
        if edges[e] is not None and edges[e] not in held:
            return False, f"locked {a}-{b}"
        held |= {k for k, r in payload["key_room"].items() if r == b}
    if len(seq) != payload["gold_len"]:
        return False, f"valid but not shortest ({len(seq)} > {payload['gold_len']})"
    return True, "valid and optimal"


# ------------------------------------------------------------------ selfcorrect.locate
def gen_locate(rng: random.Random, level: int) -> Dict[str, Any]:
    n_steps = {1: 4, 2: 6, 3: 8}[level]
    x = rng.randint(2, 30)
    lines, vals = [], []
    cur = x
    ops = []
    for _ in range(n_steps):
        op = rng.choice(["+", "-", "*"]) if abs(cur) < 400 else rng.choice(["+", "-"])
        v = rng.randint(2, 12)
        nxt = cur + v if op == "+" else cur - v if op == "-" else cur * v
        ops.append((op, v))
        vals.append(nxt)
        cur = nxt
    has_err = rng.random() < 0.6
    err_at = rng.randrange(n_steps) if has_err else -1
    shown = []
    cur = x
    for j, (op, v) in enumerate(ops):
        true = cur + v if op == "+" else cur - v if op == "-" else cur * v
        out = true + rng.choice([-3, -1, 1, 2, 10]) if j == err_at else true
        shown.append(out)
        lines.append(f"Step {j + 1}: {cur} {op} {v} = {out}")
        cur = out                                       # later steps propagate the shown value
    seq = " then ".join(f"{op} {v}" for op, v in ops)
    body = (f"Start from {x} and apply, in order: {seq}. A student wrote:\n" + "\n".join(lines) +
            "\nIf a step is wrong, later steps used the wrong value. Reply 'Final answer: <k>; <v>' where k is the "
            "number of the FIRST incorrect step (0 if every step is correct) and v is the correct final result.")
    return {"body": body, "gold_step": err_at + 1, "gold_value": vals[-1], "shown_final": shown[-1]}


# ------------------------------------------------------------------ build
def build(seed: int, n_per_family: int, levels: Sequence[int] = (1, 2, 3),
          families: Sequence[str] = FAMILIES, salt: str = "") -> List[Instance]:
    """Deterministic for (seed, n, levels, families, salt). ``salt`` regenerates surface names with identical
    family/level schedule (isomorphic-style variants for invariance checks)."""
    out = []
    for fam in families:
        if fam not in FAMILIES:
            raise ValueError(f"unknown family {fam!r}")
        for i in range(n_per_family):
            level = levels[i % len(levels)]
            rng = random.Random(f"frontier|{FRONTIER_VERSION}|{fam}|{seed}|{i}|{level}|{salt}")
            if fam == "reason.deduction":
                under = i % 4 == 3
                g = gen_deduction(rng, level, under)
                out.append(_inst(fam, seed, i, level, g["body"], "exact_ci", {"gold": g["gold"]},
                                 f"Final answer: {g['gold']}", {"underdetermined": g["underdetermined"],
                                                                "names": g["names"]}))
            elif fam in ("math.recurrence", "math.lattice"):
                g = (gen_recurrence if fam == "math.recurrence" else gen_lattice)(rng, level)
                out.append(_inst(fam, seed, i, level, g["body"], "int", {"gold": g["gold"]},
                                 f"Final answer: {g['gold']}", {"nums": g["nums"]}))
            elif fam == "science.units":
                g = gen_units(rng, level)
                out.append(_inst(fam, seed, i, level, g["body"], "fraction", {"gold": g["gold"]},
                                 f"Final answer: {g['gold']}"))
            elif fam == "science.stoich":
                g = gen_stoich(rng, level)
                chk = "exact_ci" if g["kind"] == "limiting" else "fraction"
                out.append(_inst(fam, seed, i, level, g["body"], chk, {"gold": g["gold"]}, f"Final answer: {g['gold']}"))
            elif fam == "code.spec":
                g = gen_code(rng, level, i)
                out.append(_inst(fam, seed, i, level, g["body"], "code", {"fn": g["fn"], "cases": g["cases"]},
                                 f"```python\n{g['ref']}```\nFinal answer: done", {"kind": g["kind"]}))
            elif fam == "plan.keys":
                g = gen_plan(rng, level)
                pl = {k: g[k] for k in ("gold_len", "edges", "key_room", "start", "goal")}
                out.append(_inst(fam, seed, i, level, g["body"], "plan", pl, "Final answer: " + ", ".join(g["plan"]),
                                 {"rooms": g["rooms"]}))
            elif fam == "selfcorrect.locate":
                g = gen_locate(rng, level)
                out.append(_inst(fam, seed, i, level, g["body"], "locate",
                                 {"gold_step": g["gold_step"], "gold_value": g["gold_value"]},
                                 f"Final answer: {g['gold_step']}; {g['gold_value']}",
                                 {"shown_final": g["shown_final"]}))
    return out


# ------------------------------------------------------------------ scoring
def _child(conn, code, fn, cases):
    from .comprehensive import _safe_eval_pure_function
    try:
        conn.send(_safe_eval_pure_function(code, fn, cases))
    except BaseException as exc:  # noqa: BLE001
        conn.send((False, f"error {type(exc).__name__}"))
    conn.close()


def run_code_cases(code: str, fn: str, cases: Sequence[Dict[str, Any]], timeout: float = 5.0) -> Tuple[bool, str]:
    """The existing AST-whitelisted executor, in a forked child with a wall-clock limit (a non-terminating reply
    must fail, not hang the evaluator). Falls back to in-process execution where fork is unavailable."""
    import multiprocessing as mp
    try:
        ctx = mp.get_context("fork")
    except ValueError:                                   # pragma: no cover - non-POSIX
        from .comprehensive import _safe_eval_pure_function
        return _safe_eval_pure_function(code, fn, cases)
    a, b = ctx.Pipe(duplex=False)
    p = ctx.Process(target=_child, args=(b, code, fn, list(cases)), daemon=True)
    p.start()
    b.close()
    if a.poll(timeout):
        try:
            res = a.recv()
        except EOFError:
            res = (False, "child crashed")
    else:
        res = (False, f"timeout {timeout}s")
    if p.is_alive():
        p.kill()
    p.join(1)
    a.close()
    return res


def score(inst: Instance, reply: str, timeout: float = 5.0) -> Verdict:
    reply = reply or ""
    if inst.check == "code":
        from .comprehensive import _extract_code
        code = _extract_code(reply)
        if code is None:
            return Verdict(False, "failed", "no code block")
        ok, detail = run_code_cases(code, inst.payload["fn"], inst.payload["cases"], timeout)
        return Verdict(ok, "passed" if ok else "failed", detail)
    ans = final_answer(re.sub(r"(?im)^\s*confidence\s*[:=].*$", "", reply))
    if ans is None:
        return Verdict(False, "failed", "no final answer")
    if inst.check == "exact_ci":
        ok = _norm(ans) == _norm(inst.payload["gold"])
    elif inst.check == "int":
        ok = re.fullmatch(r"-?\d+", ans.replace(",", "").strip()) is not None and \
            int(ans.replace(",", "")) == int(inst.payload["gold"])
    elif inst.check == "fraction":
        got = _frac(ans)
        ok = got is not None and got == Fraction(inst.payload["gold"])
    elif inst.check == "plan":
        seq = [x.strip() for x in ans.split(",") if x.strip()]
        ok, detail = check_plan(inst.payload, seq)
        return Verdict(ok, "passed" if ok else "failed", detail)
    elif inst.check == "locate":
        m = re.fullmatch(r"\s*(\d+)\s*[;,]\s*(-?\d+)\s*", ans)
        ok = bool(m) and int(m[1]) == inst.payload["gold_step"] and int(m[2]) == inst.payload["gold_value"]
        if m and not ok:
            return Verdict(False, "failed", "step wrong" if int(m[1]) != inst.payload["gold_step"] else "value wrong")
    else:
        raise ValueError(f"unknown check {inst.check!r}")
    return Verdict(ok, "passed" if ok else "failed", "exact" if ok else "wrong answer")


# ------------------------------------------------------------------ baselines (harness validation; NOT intelligence)
class _Base:
    id = "base"
    label = "baseline (not a model)"

    def bind(self, journal) -> None:
        pass

    def info(self) -> Dict[str, Any]:
        return {"kind": "baseline", "id": self.id, "label": self.label}

    def _reply(self, inst: Instance, rng: random.Random) -> str:
        raise NotImplementedError

    def chat(self, messages, seed: int, key: str, instance: Instance, turn: int) -> Dict[str, Any]:
        rng = random.Random(f"{self.id}|{seed}|{key}|{turn}")
        text = self._reply(instance, rng)
        return {"text": text, "prompt_tokens": sum(len(m["content"]) for m in messages) // 4,
                "completion_tokens": max(1, len(text) // 4), "error": None}


class OracleBackend(_Base):
    id = "oracle"
    label = "oracle (checker validation; must score 1.0)"

    def _reply(self, inst, rng):
        return inst.oracle


class ShortcutBackend(_Base):
    """Cheap heuristics a shallow pattern-matcher could use. If these pass, the item is gameable."""
    id = "shortcut"
    label = "shortcut heuristics (gameability probe)"

    def _reply(self, inst, rng):
        txt = inst.messages[-1]["content"]
        nums = re.findall(r"-?\d+", txt.split("\n\n", 1)[-1])
        f = inst.family
        if f == "reason.deduction":
            ans = inst.meta["names"][0]                       # first-mentioned name
        elif f in ("math.recurrence", "math.lattice"):
            ans = nums[-1] if nums else "0"                   # last number in the prompt
        elif f == "science.units" or (f == "science.stoich" and inst.check == "fraction"):
            prod = 1
            for x in nums[:6]:
                prod *= max(1, abs(int(x)))
            ans = str(prod)                                   # multiply the givens
        elif f == "science.stoich":
            ans = re.findall(r"Fictitious elements: (\w+)", txt)[0]   # first element
        elif f == "code.spec":
            fn = inst.payload["fn"]
            return f"```python\ndef {fn}(*a):\n    return a[0]\n```\nFinal answer: done\nConfidence: 0.5"
        elif f == "plan.keys":
            p = inst.payload
            edges = {frozenset(e): None for e, _ in p["edges"]}   # ignore locks
            _, path = _bfs_plan(inst.meta["rooms"], edges, {}, p["start"], p["goal"])
            ans = ", ".join(path)
        elif f == "selfcorrect.locate":
            ans = f"0; {inst.meta['shown_final']}"           # trust the student
        else:
            ans = "0"
        return f"Final answer: {ans}\nConfidence: 0.5"


class RandomBackend(_Base):
    id = "random"
    label = "random well-formed answers (chance level)"

    def _reply(self, inst, rng):
        f = inst.family
        if f == "reason.deduction":
            ans = rng.choice(inst.meta["names"] + [UNDETERMINED])
        elif f == "code.spec":
            return f"```python\ndef {inst.payload['fn']}(*a):\n    return None\n```\nFinal answer: done"
        elif f == "plan.keys":
            rooms = inst.meta["rooms"][:]
            rng.shuffle(rooms)
            ans = ", ".join([inst.payload["start"]] + rooms[:3] + [inst.payload["goal"]])
        elif f == "selfcorrect.locate":
            ans = f"{rng.randint(0, 8)}; {rng.randint(-50, 500)}"
        elif f == "science.stoich" and inst.check == "exact_ci":
            ans = rng.choice(re.findall(r"(\w+) has molar mass", inst.messages[-1]["content"]))
        else:
            ans = str(rng.randint(0, 100))
        return f"Final answer: {ans}\nConfidence: {rng.random():.2f}"


# ------------------------------------------------------------------ evaluation
def evaluate(backend, instances: Sequence[Instance], seed: int = 0) -> List[Dict[str, Any]]:
    rows = []
    for inst in instances:
        r = backend.chat(inst.messages, seed, inst.id, inst, 0)
        v = score(inst, r["text"])
        rows.append({"id": inst.id, "family": inst.family, "level": inst.meta["level"], "ok": v.ok,
                     "detail": v.detail, "confidence": parse_confidence(r["text"]),
                     "tokens": r["prompt_tokens"] + r["completion_tokens"],
                     "completion_tokens": r["completion_tokens"],
                     "underdetermined": inst.meta.get("underdetermined", False)})
    return rows


def summarize(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    from ..reasoning.calibration import brier, ece

    def acc(rs):
        k = sum(r["ok"] for r in rs)
        return {"acc": k / len(rs) if rs else 0.0, "wilson95": wilson(k, len(rs)), "n": len(rs)}

    out: Dict[str, Any] = {"overall": acc(rows), "by_family": {}, "by_level": {}}
    for f in sorted({r["family"] for r in rows}):
        out["by_family"][f] = acc([r for r in rows if r["family"] == f])
    for lv in sorted({r["level"] for r in rows}):
        out["by_level"][str(lv)] = acc([r for r in rows if r["level"] == lv])
    conf = [r for r in rows if r["confidence"] is not None]
    if conf:
        out["calibration"] = {"n": len(conf), "ece": ece([r["confidence"] for r in conf], [r["ok"] for r in conf]),
                              "brier": brier([r["confidence"] for r in conf], [r["ok"] for r in conf])}
    und = [r for r in rows if r["underdetermined"]]
    if und:
        out["abstention_on_underdetermined"] = acc(und)
    k = sum(r["ok"] for r in rows)
    out["efficiency"] = {"completion_tokens_per_correct": (sum(r["completion_tokens"] for r in rows) / k) if k else None,
                         "total_tokens": sum(r["tokens"] for r in rows)}
    return out


def invariance(backend, seed: int, n: int, salt: str = "variant") -> Dict[str, Any]:
    """Score original and renamed-surface variants (same family/level schedule, fresh names and numbers): a model
    that memorised originals shows a gap. Reports both accuracies and their difference."""
    a = evaluate(backend, build(seed, n), seed)
    b = evaluate(backend, build(seed, n, salt=salt), seed)
    ka, kb = sum(r["ok"] for r in a), sum(r["ok"] for r in b)
    return {"original": ka / len(a), "variant": kb / len(b), "gap": (ka - kb) / len(a), "n": len(a)}
