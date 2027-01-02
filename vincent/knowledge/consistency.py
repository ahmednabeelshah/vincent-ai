"""Contradiction detection and knowledge-consistency checking over a set of (templated) natural-language statements.

Statements are mapped to structured facts  (subject, attribute, value, polarity)  plus temporal order relations and
conditional rules.  Conflicts checked:
  * numeric:     same (subject, attribute), numeric values differing by more than a relative tolerance;
  * exclusive:   functional attributes (colour, located-in, capital, born/died year) with two different values;
  * negation:    (s, a, v, +) and (s, a, v, -);
  * temporal:    born-year > died-year for the same person; cycles in the 'before' relation (a strict partial order
                 must be acyclic; detected by DFS over the precedence graph);
  * logical:     every fact becomes a proposition p_{s,a,v}; functional attributes add at-most-one constraints
                 (~p_v1 | ~p_v2), rules 'If X is A then X is B' add p_A -> p_B; the set is consistent iff the
                 conjunction is SAT (DPLL, vincent.knowledge.logic).  A deletion-based minimal unsatisfiable core
                 localises the conflicting statements.
LIMITATION: template-based extraction; unparsed statements are ignored (reported in `unparsed`).
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

from .logic import Formula, Implies, Not, Or, Var, minimal_unsat_core, satisfiable, conj

FUNCTIONAL = {"color", "location", "capital", "born", "died", "population", "height"}
NUMERIC = {"population", "height"}


@dataclass(frozen=True)
class Fact:
    s: str
    a: str
    v: str
    pos: bool = True


@dataclass(frozen=True)
class Before:
    x: str
    y: str


@dataclass(frozen=True)
class RuleIf:
    s: str
    a1: str
    v1: str
    a2: str
    v2: str


_PATTERNS = [
    # dev phrasings
    (r"^(?:the )?population of (\w+) is ([\d,]+)$", lambda m: Fact(m[1], "population", m[2].replace(",", ""))),
    (r"^(\w+) has a population of ([\d,]+)$", lambda m: Fact(m[1], "population", m[2].replace(",", ""))),
    (r"^(\w+) is ([\d.]+) meters tall$", lambda m: Fact(m[1], "height", m[2])),
    (r"^if (\w+) is (\w+),? then (?:it|\1) is (\w+)$", lambda m: RuleIf(m[1], "color", m[2], "prop", m[3])),
    (r"^(\w+) is not (red|blue|green|yellow|black|white)$", lambda m: Fact(m[1], "color", m[2], False)),
    (r"^(\w+) is (red|blue|green|yellow|black|white)$", lambda m: Fact(m[1], "color", m[2])),
    (r"^(\w+) is located in (\w+)$", lambda m: Fact(m[1], "location", m[2])),
    (r"^(\w+) is not located in (\w+)$", lambda m: Fact(m[1], "location", m[2], False)),
    (r"^the capital of (\w+) is (\w+)$", lambda m: Fact(m[1], "capital", m[2])),
    (r"^(\w+) was born in (\d{4})$", lambda m: Fact(m[1], "born", m[2])),
    (r"^(\w+) died in (\d{4})$", lambda m: Fact(m[1], "died", m[2])),
    (r"^(?:the )?(\w+) happened before (?:the )?(\w+)$", lambda m: Before(m[1], m[2])),
    (r"^(?:the )?(\w+) happened after (?:the )?(\w+)$", lambda m: Before(m[2], m[1])),
    (r"^(\w+) is (\w+)$", lambda m: Fact(m[1], "prop", m[2])),
    (r"^(\w+) is not (\w+)$", lambda m: Fact(m[1], "prop", m[2], False)),
]


def extract(stmt: str):
    s = stmt.strip().rstrip(".").lower()
    # 'is not X' must be tried before 'is X' for generic properties
    for pat, fn in sorted(_PATTERNS, key=lambda p: 0 if " not " in p[0] else 1):
        m = re.match(pat, s)
        if m:
            return fn(m)
    return None


@dataclass
class Conflict:
    kind: str
    statements: Tuple[int, ...]
    detail: str


@dataclass
class ConsistencyReport:
    consistent: bool
    conflicts: List[Conflict] = field(default_factory=list)
    unparsed: List[int] = field(default_factory=list)


def _var(f: Fact) -> Var:
    return Var(f"p__{f.s}__{f.a}__{f.v}")


def check_consistency(statements: Sequence[str], rel_tol: float = 0.01) -> ConsistencyReport:
    items = [extract(s) for s in statements]
    unparsed = [i for i, x in enumerate(items) if x is None]
    facts = [(i, x) for i, x in enumerate(items) if isinstance(x, Fact)]
    conflicts: List[Conflict] = []
    for (i, f), (j, g) in ((a, b) for k, a in enumerate(facts) for b in facts[k + 1:]):
        if f.s != g.s or f.a != g.a:
            continue
        if f.v == g.v and f.pos != g.pos:
            conflicts.append(Conflict("negation", (i, j), f"{f.s} {f.a} {f.v}: asserted and denied"))
        elif f.v != g.v and f.pos and g.pos and f.a in FUNCTIONAL:
            if f.a in NUMERIC:
                a, b = float(f.v), float(g.v)
                if abs(a - b) > rel_tol * max(abs(a), abs(b)):
                    conflicts.append(Conflict("numeric", (i, j), f"{f.s} {f.a}: {f.v} vs {g.v}"))
            else:
                conflicts.append(Conflict("exclusive", (i, j), f"{f.s} {f.a}: {f.v} vs {g.v}"))
    born = {f.s: (i, int(f.v)) for i, f in facts if f.a == "born" and f.pos}
    for i, f in facts:
        if f.a == "died" and f.pos and f.s in born and int(f.v) < born[f.s][1]:
            conflicts.append(Conflict("temporal", (born[f.s][0], i), f"{f.s} died ({f.v}) before birth ({born[f.s][1]})"))
    # cycles in 'before'
    edges: Dict[str, List[Tuple[str, int]]] = {}
    for i, x in enumerate(items):
        if isinstance(x, Before):
            edges.setdefault(x.x, []).append((x.y, i))
    cyc = _find_cycle(edges)
    if cyc:
        conflicts.append(Conflict("temporal", tuple(sorted(cyc)), "cycle in 'before' relation"))
    # logical (SAT) check over facts + rules + functional at-most-one
    forms: List[Formula] = []
    owner: List[int] = []
    for i, x in enumerate(items):
        if isinstance(x, Fact):
            forms.append(_var(x) if x.pos else Not(_var(x)))
            owner.append(i)
        elif isinstance(x, RuleIf):
            forms.append(Implies(_var(Fact(x.s, x.a1, x.v1)), _var(Fact(x.s, x.a2, x.v2))))
            owner.append(i)
    background: List[Formula] = []
    keys: Dict[Tuple[str, str], Set[str]] = {}
    for i, x in enumerate(items):
        for f in ([x] if isinstance(x, Fact) else [Fact(x.s, x.a1, x.v1), Fact(x.s, x.a2, x.v2)] if isinstance(x, RuleIf) else []):
            keys.setdefault((f.s, f.a), set()).add(f.v)
    for (s, a), vs in keys.items():
        if a in FUNCTIONAL and a not in NUMERIC:
            vs_ = sorted(vs)
            background += [Or(Not(_var(Fact(s, a, u))), Not(_var(Fact(s, a, w)))) for k, u in enumerate(vs_) for w in vs_[k + 1:]]
    if satisfiable(background + forms) is None and not any(c.kind in ("negation", "exclusive") for c in conflicts):
        core = minimal_unsat_core(background + forms)
        idx = tuple(sorted({owner[k - len(background)] for k in core if k >= len(background)}))
        conflicts.append(Conflict("logical", idx, "propositions jointly unsatisfiable"))
    return ConsistencyReport(not conflicts, conflicts, unparsed)


def _find_cycle(edges: Dict[str, List[Tuple[str, int]]]) -> Optional[List[int]]:
    """DFS with grey/black colouring; returns the statement indices of the edges on the first cycle found."""
    color: Dict[str, int] = {}
    path: List[Tuple[str, int]] = []      # (node, index of the edge leaving it along the current DFS path)

    def dfs(u: str) -> Optional[List[int]]:
        color[u] = 1
        for v, i in edges.get(u, []):
            if color.get(v) == 1:          # back edge u->v closes a cycle v ... u -> v
                nodes = [n for n, _ in path] + [u]
                k = nodes.index(v)
                return [e for _, e in path[k:]] + [i]
            if color.get(v, 0) == 0:
                path.append((u, i))
                r = dfs(v)
                if r:
                    return r
                path.pop()
        color[u] = 2
        return None

    for u in list(edges):
        if color.get(u, 0) == 0:
            path.clear()
            r = dfs(u)
            if r:
                return r
    return None


def negation_baseline(statements: Sequence[str]) -> bool:
    """Lexical baseline: inconsistent iff some statement equals another with 'not' removed."""
    norm = [s.lower().rstrip(".").strip() for s in statements]
    pos = {s for s in norm if " not " not in s}
    return any(s.replace(" not ", " ") in pos for s in norm if " not " in s)


# ------------------------------------------------------------------ synthetic statement sets
CITIES = ["arvel", "brinmoor", "corvath", "dunmere", "elstow", "farrow", "galdin", "hollin"]
PEOPLE = ["ada", "boris", "cleo", "dmitri", "edna", "fritz", "gita", "hugo"]
COLORS = ["red", "blue", "green", "yellow", "black", "white"]
REGIONS = ["north", "south", "east", "west"]
EVENTS = ["flood", "fire", "treaty", "election", "festival", "census"]
TPL = {
    "dev": {"pop": "The population of {c} is {n}.", "loc": "{c} is located in {r}.", "color": "{x} is {col}.",
            "notcolor": "{x} is not {col}.", "born": "{p} was born in {y}.", "died": "{p} died in {y}.",
            "before": "The {e1} happened before the {e2}.", "rule": "If {x} is {col}, then {x} is {q}.",
            "notq": "{x} is not {q}."},
    "heldout": {"pop": "{c} has {n} residents.", "loc": "{c} lies in the {r}.", "color": "{x} is colored {col}.",
                "notcolor": "{x} is not colored {col}.", "born": "{p} was born in the year {y}.",
                "died": "{p} passed away in {y}.", "before": "The {e1} preceded the {e2}.",
                "rule": "Whenever {x} is {col}, {x} is {q}.", "notq": "{x} isn't {q}."},
}
CONFLICT_KINDS = ["numeric", "exclusive", "negation", "temporal_life", "temporal_order", "logical"]


@dataclass
class StatementSet:
    statements: List[str]
    inconsistent: bool
    kind: str
    planted: Tuple[int, ...] = ()


def make_statement_sets(n: int, seed: int, split: str = "dev") -> List[StatementSet]:
    rng = random.Random(seed)
    T = TPL[split]
    out = []
    for i in range(n):
        cs, ps, xs = rng.sample(CITIES, 3), rng.sample(PEOPLE, 2), rng.sample(CITIES, 2)
        e = rng.sample(EVENTS, 3)
        by = rng.randint(1800, 1950)
        base = [T["pop"].format(c=cs[0], n=rng.randint(1000, 900000)), T["loc"].format(c=cs[1], r=rng.choice(REGIONS)),
                T["color"].format(x=xs[0], col=rng.choice(COLORS)), T["born"].format(p=ps[0], y=by),
                T["died"].format(p=ps[0], y=by + rng.randint(20, 90)), T["before"].format(e1=e[0], e2=e[1]),
                T["before"].format(e1=e[1], e2=e[2])]
        incons = i % 2 == 1
        kind = CONFLICT_KINDS[(i // 2) % len(CONFLICT_KINDS)] if incons else "none"
        stm = list(base)
        if kind == "numeric":
            n0 = int(re.search(r"\d+", base[0]).group(0))
            stm.append(T["pop"].format(c=cs[0], n=n0 * 2 + 7))
            planted = (0, len(stm) - 1)
        elif kind == "exclusive":
            col = re.search(rf"({'|'.join(COLORS)})", base[2]).group(1)
            stm.append(T["color"].format(x=xs[0], col=rng.choice([c for c in COLORS if c != col])))
            planted = (2, len(stm) - 1)
        elif kind == "negation":
            col = re.search(rf"({'|'.join(COLORS)})", base[2]).group(1)
            stm.append(T["notcolor"].format(x=xs[0], col=col))
            planted = (2, len(stm) - 1)
        elif kind == "temporal_life":
            stm[4] = T["died"].format(p=ps[0], y=by - rng.randint(1, 30))
            planted = (3, 4)
        elif kind == "temporal_order":
            stm.append(T["before"].format(e1=e[2], e2=e[0]))
            planted = (5, 6, len(stm) - 1)
        elif kind == "logical":
            col = re.search(rf"({'|'.join(COLORS)})", base[2]).group(1)
            q = rng.choice(["heavy", "old", "large"])
            stm += [T["rule"].format(x=xs[0], col=col, q=q), T["notq"].format(x=xs[0], q=q)]
            planted = (2, len(stm) - 2, len(stm) - 1)
        else:
            # consistent distractors: a different colour for a different object, a harmless negation
            stm.append(T["notcolor"].format(x=xs[1], col=rng.choice(COLORS)))
            planted = ()
        order = list(range(len(stm)))
        rng.shuffle(order)
        inv = {o: k for k, o in enumerate(order)}
        out.append(StatementSet([stm[o] for o in order], incons, kind, tuple(sorted(inv[p] for p in planted))))
    return out
