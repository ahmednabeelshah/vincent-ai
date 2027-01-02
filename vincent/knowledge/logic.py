"""Propositional logic: parser, evaluation, truth tables, NNF/CNF (distributive + Tseitin), DPLL SAT, entailment.

Math.
  * Syntax: phi ::= T | F | p | ~phi | phi & phi | phi | phi | phi -> phi | phi <-> phi | phi ^ phi (xor).
    Precedence (tightest first): ~, &, ^, |, ->, <->.  `->` is right-associative, the others left-associative.
  * Semantics: an assignment v: Vars -> {0,1} extends homomorphically; phi is SAT iff some v makes it 1.
  * Entailment: KB |= phi  <=>  KB & ~phi is UNSAT (refutation).  Equivalence: phi <-> psi is valid.
  * CNF (distributive): eliminate ->, <->, ^; push ~ inward (De Morgan) to NNF; distribute | over & .  Exact but
    worst-case exponential.  Tseitin: introduce a fresh variable x_g for every gate g with clauses encoding
    x_g <-> g; the result is equisatisfiable (not equivalent) with size O(|phi|).  SAT checks use Tseitin.
  * DPLL (Davis-Putnam-Logemann-Loveland): unit propagation (a unit clause forces its literal), pure-literal
    elimination (a literal whose negation never appears can be set true w.l.o.g.), then branch on the variable
    occurring most often (MOM-style heuristic) with chronological backtracking.  Sound and complete: every branch
    either finds a model that satisfies every clause or derives the empty clause.
Clauses are frozensets of non-zero ints (DIMACS style: +k = var k true, -k = var k false).
"""
from __future__ import annotations

import itertools
import re
from dataclasses import dataclass
from typing import Dict, FrozenSet, Iterable, Iterator, List, Optional, Sequence, Set, Tuple, Union

Clause = FrozenSet[int]


# ------------------------------------------------------------------ AST
@dataclass(frozen=True)
class Formula:
    """Base class. Subclasses: Const, Var, Not, And, Or, Implies, Iff, Xor."""

    def __and__(self, o: "Formula") -> "Formula":
        return And(self, o)

    def __or__(self, o: "Formula") -> "Formula":
        return Or(self, o)

    def __invert__(self) -> "Formula":
        return Not(self)

    def __rshift__(self, o: "Formula") -> "Formula":
        return Implies(self, o)


@dataclass(frozen=True)
class Const(Formula):
    value: bool

    def __str__(self) -> str:
        return "T" if self.value else "F"


@dataclass(frozen=True)
class Var(Formula):
    name: str

    def __str__(self) -> str:
        return self.name


@dataclass(frozen=True)
class Not(Formula):
    a: Formula

    def __str__(self) -> str:
        return f"~{_wrap(self.a)}"


@dataclass(frozen=True)
class _Bin(Formula):
    a: Formula
    b: Formula
    SYM = "?"

    def __str__(self) -> str:
        return f"({self.a} {self.SYM} {self.b})"


@dataclass(frozen=True)
class And(_Bin):
    SYM = "&"


@dataclass(frozen=True)
class Or(_Bin):
    SYM = "|"


@dataclass(frozen=True)
class Implies(_Bin):
    SYM = "->"


@dataclass(frozen=True)
class Iff(_Bin):
    SYM = "<->"


@dataclass(frozen=True)
class Xor(_Bin):
    SYM = "^"


def _wrap(f: Formula) -> str:
    return str(f)


TRUE, FALSE = Const(True), Const(False)


def conj(fs: Iterable[Formula]) -> Formula:
    out: Optional[Formula] = None
    for f in fs:
        out = f if out is None else And(out, f)
    return out if out is not None else TRUE


def disj(fs: Iterable[Formula]) -> Formula:
    out: Optional[Formula] = None
    for f in fs:
        out = f if out is None else Or(out, f)
    return out if out is not None else FALSE


# ------------------------------------------------------------------ parser (recursive descent)
_TOKEN = re.compile(r"\s*(<->|<=>|->|=>|↔|→|∧|∨|¬|[~!&|^()]|\b(?:and|or|not|implies|iff|xor)\b|[A-Za-z_][A-Za-z0-9_]*)")
_CANON = {"<=>": "<->", "↔": "<->", "iff": "<->", "=>": "->", "→": "->", "implies": "->", "∧": "&", "and": "&",
          "∨": "|", "or": "|", "¬": "~", "!": "~", "not": "~", "xor": "^"}


class ParseError(ValueError):
    pass


def tokenize(s: str) -> List[str]:
    toks, pos = [], 0
    s = s.rstrip()
    while pos < len(s):
        m = _TOKEN.match(s, pos)
        if not m or m.end() == pos:
            raise ParseError(f"bad character at {pos}: {s[pos:pos + 10]!r}")
        t = m.group(1)
        toks.append(_CANON.get(t.lower() if t.isalpha() else t, t))
        pos = m.end()
    return toks


def parse(s: str) -> Formula:
    """Parse a propositional formula. Accepts ASCII (~ & | -> <-> ^), unicode and keyword (and/or/not/implies/iff)
    connectives (keywords case-insensitive). Constants: `T`/`F`/`true`/`false`/`top`/`bot`. Identifiers starting
    with `__` are reserved for Tseitin auxiliaries."""
    toks = tokenize(s)
    pos = 0

    def peek() -> Optional[str]:
        return toks[pos] if pos < len(toks) else None

    def eat(t: Optional[str] = None) -> str:
        nonlocal pos
        if pos >= len(toks) or (t is not None and toks[pos] != t):
            raise ParseError(f"expected {t!r} at token {pos}, got {peek()!r}")
        pos += 1
        return toks[pos - 1]

    def iff() -> Formula:
        f = imp()
        while peek() == "<->":
            eat()
            f = Iff(f, imp())
        return f

    def imp() -> Formula:
        f = orr()
        if peek() == "->":
            eat()
            return Implies(f, imp())          # right-assoc
        return f

    def orr() -> Formula:
        f = xor()
        while peek() == "|":
            eat()
            f = Or(f, xor())
        return f

    def xor() -> Formula:
        f = andd()
        while peek() == "^":
            eat()
            f = Xor(f, andd())
        return f

    def andd() -> Formula:
        f = unary()
        while peek() == "&":
            eat()
            f = And(f, unary())
        return f

    def unary() -> Formula:
        t = peek()
        if t == "~":
            eat()
            return Not(unary())
        if t == "(":
            eat()
            f = iff()
            eat(")")
            return f
        if t is None or t in {")", "&", "|", "->", "<->", "^"}:
            raise ParseError(f"unexpected token {t!r}")
        eat()
        if t in ("T", "top") or t.lower() == "true":
            return TRUE
        if t in ("F", "bot") or t.lower() == "false":
            return FALSE
        return Var(t)

    f = iff()
    if pos != len(toks):
        raise ParseError(f"trailing tokens: {toks[pos:]}")
    return f


def as_formula(f: Union[str, Formula]) -> Formula:
    return parse(f) if isinstance(f, str) else f


# ------------------------------------------------------------------ semantics
def variables(f: Formula) -> Set[str]:
    if isinstance(f, Var):
        return {f.name}
    if isinstance(f, Const):
        return set()
    if isinstance(f, Not):
        return variables(f.a)
    assert isinstance(f, _Bin)
    return variables(f.a) | variables(f.b)


def evaluate(f: Formula, v: Dict[str, bool]) -> bool:
    if isinstance(f, Const):
        return f.value
    if isinstance(f, Var):
        return bool(v[f.name])
    if isinstance(f, Not):
        return not evaluate(f.a, v)
    a, b = evaluate(f.a, v), evaluate(f.b, v)  # type: ignore[attr-defined]
    if isinstance(f, And):
        return a and b
    if isinstance(f, Or):
        return a or b
    if isinstance(f, Implies):
        return (not a) or b
    if isinstance(f, Iff):
        return a == b
    if isinstance(f, Xor):
        return a != b
    raise TypeError(type(f))


def truth_table(f: Union[str, Formula], vars_: Optional[Sequence[str]] = None) -> List[Tuple[Dict[str, bool], bool]]:
    """All 2^n rows (variables sorted). Exponential: intended for n <= ~16 and as a reference oracle in tests."""
    f = as_formula(f)
    vs = sorted(vars_ if vars_ is not None else variables(f))
    rows = []
    for bits in itertools.product([False, True], repeat=len(vs)):
        v = dict(zip(vs, bits))
        rows.append((v, evaluate(f, v)))
    return rows


def is_tautology_tt(f: Union[str, Formula]) -> bool:
    return all(val for _, val in truth_table(f))


# ------------------------------------------------------------------ normal forms
def eliminate(f: Formula) -> Formula:
    """Rewrite ->, <->, ^ into ~, &, |."""
    if isinstance(f, (Var, Const)):
        return f
    if isinstance(f, Not):
        return Not(eliminate(f.a))
    a, b = eliminate(f.a), eliminate(f.b)  # type: ignore[attr-defined]
    if isinstance(f, And):
        return And(a, b)
    if isinstance(f, Or):
        return Or(a, b)
    if isinstance(f, Implies):
        return Or(Not(a), b)
    if isinstance(f, Iff):
        return And(Or(Not(a), b), Or(a, Not(b)))
    if isinstance(f, Xor):
        return And(Or(a, b), Or(Not(a), Not(b)))
    raise TypeError(type(f))


def nnf(f: Formula) -> Formula:
    """Negation normal form (only ~ on variables). Applies De Morgan and double-negation elimination."""
    f = eliminate(f)

    def go(g: Formula, neg: bool) -> Formula:
        if isinstance(g, Const):
            return Const(g.value != neg)
        if isinstance(g, Var):
            return Not(g) if neg else g
        if isinstance(g, Not):
            return go(g.a, not neg)
        if isinstance(g, And):
            return (Or if neg else And)(go(g.a, neg), go(g.b, neg))
        if isinstance(g, Or):
            return (And if neg else Or)(go(g.a, neg), go(g.b, neg))
        raise TypeError(type(g))
    return go(f, False)


def cnf_clauses(f: Union[str, Formula]) -> List[FrozenSet[Tuple[str, bool]]]:
    """Equivalent CNF by distribution, as a list of clauses of (var, polarity) literals. Tautological clauses are
    dropped; constants folded. Exponential in the worst case (e.g. (a1&b1)|...|(an&bn) -> 2^n clauses)."""
    g = nnf(as_formula(f))

    def go(h: Formula) -> List[FrozenSet[Tuple[str, bool]]]:
        if isinstance(h, Const):
            return [] if h.value else [frozenset()]
        if isinstance(h, Var):
            return [frozenset({(h.name, True)})]
        if isinstance(h, Not):
            assert isinstance(h.a, Var)
            return [frozenset({(h.a.name, False)})]
        if isinstance(h, And):
            return go(h.a) + go(h.b)
        if isinstance(h, Or):
            out = []
            for c1 in go(h.a):
                for c2 in go(h.b):
                    c = c1 | c2
                    if not any((n, not p) in c for n, p in c):
                        out.append(c)
            return out
        raise TypeError(type(h))
    seen, res = set(), []
    for c in go(g):
        if c not in seen:
            seen.add(c)
            res.append(c)
    return res


def cnf(f: Union[str, Formula]) -> Formula:
    """Equivalent CNF as a Formula."""
    cls = cnf_clauses(f)
    if not cls:
        return TRUE
    return conj(disj(Var(n) if p else Not(Var(n)) for n, p in sorted(c)) if c else FALSE for c in cls)


class VarMap:
    """Bidirectional name <-> positive int map for DIMACS clauses."""

    def __init__(self) -> None:
        self.ids: Dict[str, int] = {}
        self.names: List[str] = [""]

    def __call__(self, name: str) -> int:
        if name not in self.ids:
            self.ids[name] = len(self.names)
            self.names.append(name)
        return self.ids[name]

    def fresh(self, prefix: str = "__ts") -> int:
        return self(f"{prefix}{len(self.names)}")


def tseitin(f: Union[str, Formula], vm: Optional[VarMap] = None) -> Tuple[List[Clause], VarMap]:
    """Equisatisfiable CNF in O(|f|) clauses. Each gate output x_g gets clauses for x_g <-> op(children)."""
    vm = vm or VarMap()
    clauses: List[Clause] = []
    f = as_formula(f)
    true_var: List[int] = []

    def const_lit(val: bool) -> int:
        if not true_var:
            t = vm("__TRUE")
            true_var.append(t)
            clauses.append(frozenset({t}))
        return true_var[0] if val else -true_var[0]

    def lit(g: Formula) -> int:
        if isinstance(g, Var):
            return vm(g.name)
        if isinstance(g, Const):
            return const_lit(g.value)
        if isinstance(g, Not):
            return -lit(g.a)
        a, b = lit(g.a), lit(g.b)  # type: ignore[attr-defined]
        x = vm.fresh()
        if isinstance(g, And):
            clauses.extend([frozenset({-x, a}), frozenset({-x, b}), frozenset({x, -a, -b})])
        elif isinstance(g, Or):
            clauses.extend([frozenset({x, -a}), frozenset({x, -b}), frozenset({-x, a, b})])
        elif isinstance(g, Implies):
            clauses.extend([frozenset({x, a}), frozenset({x, -b}), frozenset({-x, -a, b})])
        elif isinstance(g, Iff):
            clauses.extend([frozenset({-x, -a, b}), frozenset({-x, a, -b}), frozenset({x, a, b}), frozenset({x, -a, -b})])
        elif isinstance(g, Xor):
            clauses.extend([frozenset({-x, a, b}), frozenset({-x, -a, -b}), frozenset({x, -a, b}), frozenset({x, a, -b})])
        else:
            raise TypeError(type(g))
        return x

    root = lit(f)
    clauses.append(frozenset({root}))
    return [c for c in clauses if not any(-l in c for l in c)], vm


# ------------------------------------------------------------------ DPLL
@dataclass
class SatResult:
    sat: bool
    model: Optional[Dict[int, bool]]
    decisions: int = 0
    propagations: int = 0


def _simplify(clauses: List[Clause], lit: int) -> Optional[List[Clause]]:
    """Assign lit=true: drop satisfied clauses, remove -lit from the rest. None if the empty clause appears."""
    out = []
    for c in clauses:
        if lit in c:
            continue
        if -lit in c:
            c = c - {-lit}
            if not c:
                return None
        out.append(c)
    return out


def dpll(clauses: Iterable[Iterable[int]], max_decisions: int = 1_000_000) -> SatResult:
    """DPLL with unit propagation, pure-literal elimination and max-occurrence branching (iterative, explicit
    stack, so deep problems do not hit Python's recursion limit)."""
    cls0 = [frozenset(c) for c in clauses]
    stats = {"dec": 0, "prop": 0}
    all_vars = {abs(l) for c in cls0 for l in c}

    def propagate(cls: List[Clause], asg: Dict[int, bool]) -> Optional[List[Clause]]:
        while True:
            unit = next((c for c in cls if len(c) == 1), None)
            if unit is not None:
                (l,) = tuple(unit)
                asg[abs(l)] = l > 0
                stats["prop"] += 1
                nxt = _simplify(cls, l)
                if nxt is None:
                    return None
                cls = nxt
                continue
            lits = {l for c in cls for l in c}
            pure = [l for l in lits if -l not in lits]
            if not pure:
                return cls
            for l in pure:
                asg[abs(l)] = l > 0
                nxt = _simplify(cls, l)
                assert nxt is not None
                cls = nxt

    if any(len(c) == 0 for c in cls0):
        return SatResult(False, None)
    stack: List[Tuple[List[Clause], Dict[int, bool]]] = [(cls0, {})]
    while stack:
        cls, asg = stack.pop()
        asg = dict(asg)
        cls_p = propagate(cls, asg)
        if cls_p is None:
            continue
        if not cls_p:
            for v in all_vars:
                asg.setdefault(v, False)
            return SatResult(True, asg, stats["dec"], stats["prop"])
        stats["dec"] += 1
        if stats["dec"] > max_decisions:
            raise RuntimeError("DPLL decision budget exhausted")
        counts: Dict[int, int] = {}
        for c in cls_p:
            w = 1 if len(c) > 2 else 3       # weight short clauses (MOM-style)
            for l in c:
                counts[l] = counts.get(l, 0) + w
        best = max(counts, key=lambda l: (counts[l] + counts.get(-l, 0), counts[l], -abs(l)))
        for l in (-best, best):              # push the preferred polarity last so it is explored first
            nxt = _simplify(cls_p, l)
            if nxt is not None:
                a2 = dict(asg)
                a2[abs(l)] = l > 0
                stack.append((nxt, a2))
    return SatResult(False, None, stats["dec"], stats["prop"])


# ------------------------------------------------------------------ high-level API
def satisfiable(f: Union[str, Formula, Sequence[Union[str, Formula]]]) -> Optional[Dict[str, bool]]:
    """Return a satisfying assignment over the user variables, or None if UNSAT. A list means conjunction."""
    g = conj(as_formula(x) for x in f) if isinstance(f, (list, tuple)) else as_formula(f)
    cls, vm = tseitin(g)
    r = dpll(cls)
    if not r.sat:
        return None
    assert r.model is not None
    model = {name: r.model.get(i, False) for name, i in vm.ids.items() if not name.startswith("__")}
    for v in variables(g):
        model.setdefault(v, False)
    assert evaluate(g, model), "DPLL model failed verification"   # self-check: models are always re-verified
    return model


def entails(kb: Sequence[Union[str, Formula]], query: Union[str, Formula]) -> bool:
    """KB |= query  iff  KB & ~query is UNSAT."""
    return satisfiable(list(kb) + [Not(as_formula(query))]) is None


def equivalent(a: Union[str, Formula], b: Union[str, Formula]) -> bool:
    return satisfiable(Not(Iff(as_formula(a), as_formula(b)))) is None


def is_valid(f: Union[str, Formula]) -> bool:
    return satisfiable(Not(as_formula(f))) is None


def consistent(fs: Sequence[Union[str, Formula]]) -> bool:
    return satisfiable(list(fs)) is not None


def minimal_unsat_core(fs: Sequence[Union[str, Formula]]) -> List[int]:
    """Deletion-based MUS extraction: indices of a minimal subset of `fs` that is UNSAT (empty list if `fs` is SAT).
    Each formula is tried for removal once; a formula stays iff removing it makes the remaining set SAT, so the
    result is subset-minimal (O(n) SAT calls)."""
    forms = [as_formula(x) for x in fs]
    if consistent(forms):
        return []
    core = list(range(len(forms)))
    for i in list(core):
        trial = [j for j in core if j != i]
        if not consistent([forms[j] for j in trial]):
            core = trial
    return core


def models(f: Union[str, Formula], limit: int = 1000) -> Iterator[Dict[str, bool]]:
    """Enumerate models (over the formula's variables) with blocking clauses."""
    g = as_formula(f)
    vs = sorted(variables(g))
    blocks: List[Formula] = []
    for _ in range(limit):
        m = satisfiable([g] + blocks)
        if m is None:
            return
        m = {v: m[v] for v in vs}
        yield m
        blocks.append(disj(Not(Var(v)) if m[v] else Var(v) for v in vs) if vs else FALSE)


def random_3sat(n_vars: int, n_clauses: int, rng) -> List[Clause]:
    """Uniform random 3-SAT (phase transition at clauses/vars ~ 4.26)."""
    out = []
    for _ in range(n_clauses):
        vs = rng.sample(range(1, n_vars + 1), 3)
        out.append(frozenset(v if rng.random() < .5 else -v for v in vs))
    return out


def brute_force_sat(clauses: Sequence[Clause]) -> bool:
    vs = sorted({abs(l) for c in clauses for l in c})
    for bits in itertools.product([False, True], repeat=len(vs)):
        a = dict(zip(vs, bits))
        if all(any(a[abs(l)] == (l > 0) for l in c) for c in clauses):
            return True
    return False
