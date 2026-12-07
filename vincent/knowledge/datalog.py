"""Small Datalog engine: stratified negation, comparison built-ins, semi-naive forward chaining, proof traces.

Math.  A Datalog program P (function-free Horn rules + facts) has a unique least Herbrand model
lfp(T_P) = U_n T_P^n(EDB), where T_P is the immediate-consequence operator.  Because the Herbrand base is finite
(no function symbols) the iteration terminates in at most |base| rounds.  Semi-naive evaluation computes the same
fixpoint while only firing rule instances that use at least one fact new in the previous round (Delta_{n} = T(I_n)
\\ I_n), which avoids re-deriving old facts.  Negation is allowed when the predicate dependency graph has no cycle
through a negative edge (stratification); strata are evaluated bottom-up, giving the perfect model.
Proof traces: the FIRST derivation recorded for each fact is from the earliest round in which it appears, so the
returned proof tree has minimal height among derivations within its stratum.

Syntax:  `parent(alice, bob).`   `anc(X, Y) :- parent(X, Y).`   `anc(X, Z) :- parent(X, Y), anc(Y, Z).`
         `bachelor(X) :- male(X), not married(X).`   `older(X, Y) :- age(X, A), age(Y, B), A > B.`
Variables start with an upper-case letter or `_`; constants are lower-case identifiers, numbers or quoted strings.
"""
from __future__ import annotations

import operator
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set, Tuple

Const = Any
Fact = Tuple[str, Tuple[Const, ...]]


class Sym(str):
    """A quoted constant: never treated as a variable even when it starts with an upper-case letter."""


def is_var(t: Any) -> bool:
    return isinstance(t, str) and not isinstance(t, Sym) and bool(t) and (t[0].isupper() or t[0] == "_")


@dataclass(frozen=True)
class Atom:
    pred: str
    args: Tuple[Any, ...]
    negated: bool = False

    def __str__(self) -> str:
        return ("not " if self.negated else "") + f"{self.pred}({', '.join(map(_fmt, self.args))})"


@dataclass(frozen=True)
class Builtin:
    op: str
    a: Any
    b: Any

    def __str__(self) -> str:
        return f"{_fmt(self.a)} {self.op} {_fmt(self.b)}"


@dataclass(frozen=True)
class Rule:
    head: Atom
    body: Tuple[Any, ...]       # Atom | Builtin
    name: str = ""

    def __str__(self) -> str:
        return f"{self.head} :- {', '.join(map(str, self.body))}." if self.body else f"{self.head}."


def _fmt(x: Any) -> str:
    return x if isinstance(x, str) else repr(x)


_BUILTIN = {"!=": operator.ne, "=": operator.eq, "<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge}


class DatalogError(ValueError):
    pass


# ------------------------------------------------------------------ parsing
_ATOM = re.compile(r"\s*(not\s+)?([a-z_][A-Za-z0-9_]*)\s*\(([^()]*)\)\s*")
_CMP = re.compile(r"\s*([A-Za-z0-9_.'\"-]+)\s*(!=|<=|>=|=|<|>)\s*([A-Za-z0-9_.'\"-]+)\s*")


def _term(s: str) -> Any:
    s = s.strip()
    if not s:
        raise DatalogError("empty term")
    if s[0] in "'\"" and s[-1] == s[0]:
        return Sym(s[1:-1])
    if re.fullmatch(r"-?\d+", s):
        return int(s)
    if re.fullmatch(r"-?\d+\.\d*", s):
        return float(s)
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", s):
        raise DatalogError(f"bad term {s!r}")
    return s


def _split_body(s: str) -> List[str]:
    parts, depth, cur = [], 0, ""
    for ch in s:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    if cur.strip():
        parts.append(cur)
    return parts


def parse_atom(s: str) -> Atom:
    m = _ATOM.fullmatch(s)
    if not m:
        raise DatalogError(f"bad atom {s!r}")
    args = tuple(_term(a) for a in m.group(3).split(",")) if m.group(3).strip() else ()
    return Atom(m.group(2), args, bool(m.group(1)))


def parse_literal(s: str):
    if _ATOM.fullmatch(s):
        return parse_atom(s)
    m = _CMP.fullmatch(s)
    if m:
        return Builtin(m.group(2), _term(m.group(1)), _term(m.group(3)))
    raise DatalogError(f"bad literal {s!r}")


def parse_program(text: str) -> Tuple[List[Fact], List[Rule]]:
    text = re.sub(r"%[^\n]*", "", text)
    facts: List[Fact] = []
    rules: List[Rule] = []
    for k, stmt in enumerate(s for s in re.split(r"\.(?=\s|$)", text) if s.strip()):
        if ":-" in stmt:
            h, b = stmt.split(":-", 1)
            rules.append(Rule(parse_atom(h), tuple(parse_literal(x) for x in _split_body(b)), name=f"r{len(rules)}"))
        else:
            a = parse_atom(stmt)
            if any(is_var(x) for x in a.args) or a.negated:
                raise DatalogError(f"facts must be ground and positive: {stmt.strip()}")
            facts.append((a.pred, a.args))
    return facts, rules


# ------------------------------------------------------------------ engine
@dataclass
class Proof:
    fact: Fact
    rule: Optional[str]                  # None for EDB facts
    premises: List["Proof"] = field(default_factory=list)
    checks: List[str] = field(default_factory=list)    # satisfied built-ins / negations

    def height(self) -> int:
        return 0 if not self.premises else 1 + max(p.height() for p in self.premises)

    def render(self, indent: int = 0) -> str:
        pred, args = self.fact
        line = "  " * indent + f"{pred}({', '.join(map(_fmt, args))})" + (f"   [by {self.rule}]" if self.rule else "   [fact]")
        if self.checks:
            line += "  where " + "; ".join(self.checks)
        return "\n".join([line] + [p.render(indent + 1) for p in self.premises])


class Datalog:
    def __init__(self, program: str = ""):
        self.edb: Set[Fact] = set()
        self.rules: List[Rule] = []
        self.db: Dict[str, Set[Tuple]] = defaultdict(set)
        self.why: Dict[Fact, Tuple[Optional[str], List[Fact], List[str]]] = {}
        self._dirty = True
        if program:
            self.load(program)

    # -- building
    def load(self, program: str) -> "Datalog":
        facts, rules = parse_program(program)
        for f in facts:
            self.add_fact(*f)
        for r in rules:
            self.add_rule(r)
        return self

    def add_fact(self, pred: str, args: Sequence[Const]) -> None:
        self.edb.add((pred, tuple(args)))
        self._dirty = True

    def add_rule(self, rule: Rule) -> None:
        pos_vars = {a for lit in rule.body if isinstance(lit, Atom) and not lit.negated for a in lit.args if is_var(a)}
        unsafe = [v for v in rule.head.args if is_var(v) and v not in pos_vars]
        for lit in rule.body:
            if isinstance(lit, Builtin):
                unsafe += [v for v in (lit.a, lit.b) if is_var(v) and v not in pos_vars]
            elif isinstance(lit, Atom) and lit.negated:
                unsafe += [v for v in lit.args if is_var(v) and v not in pos_vars and v != "_"]
        if unsafe:
            raise DatalogError(f"unsafe rule (variables {sorted(set(unsafe))} not bound by a positive atom): {rule}")
        if not rule.name:
            rule = Rule(rule.head, rule.body, f"r{len(self.rules)}")
        self.rules.append(rule)
        self._dirty = True

    # -- stratification
    def strata(self) -> List[List[Rule]]:
        preds = {r.head.pred for r in self.rules} | {p for p, _ in self.edb}
        for r in self.rules:
            preds |= {l.pred for l in r.body if isinstance(l, Atom)}
        level = {p: 0 for p in preds}
        for _ in range(len(preds) + 1):
            changed = False
            for r in self.rules:
                for l in r.body:
                    if isinstance(l, Atom):
                        need = level[l.pred] + (1 if l.negated else 0)
                        if level[r.head.pred] < need:
                            level[r.head.pred] = need
                            changed = True
            if not changed:
                break
            if max(level.values()) > len(preds):
                break
        if max(level.values(), default=0) > len(preds) or changed:
            raise DatalogError("program is not stratifiable (recursion through negation)")
        n = max((level[r.head.pred] for r in self.rules), default=0)
        return [[r for r in self.rules if level[r.head.pred] == k] for k in range(n + 1)]

    # -- evaluation
    def _match(self, atom: Atom, fact_args: Tuple, env: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if len(atom.args) != len(fact_args):
            return None
        e = env
        for t, v in zip(atom.args, fact_args):
            if is_var(t):
                if t == "_":
                    continue
                if t in e:
                    if e[t] != v:
                        return None
                else:
                    if e is env:
                        e = dict(env)
                    e[t] = v
            elif t != v:
                return None
        return e if e is not env else dict(env)

    def _subst(self, t: Any, env: Dict[str, Any]) -> Any:
        return env[t] if is_var(t) and t != "_" else t

    def _solve_body(self, body: Sequence[Any], delta_pos: int, delta: Dict[str, Set[Tuple]]
                    ) -> Iterator[Tuple[Dict[str, Any], List[Fact], List[str]]]:
        """Enumerate bindings. Positive atoms are joined in order (the one at index delta_pos ranges over delta);
        built-ins / negations are checked once all positive atoms are bound (safety guarantees groundness)."""
        pos = [(i, l) for i, l in enumerate(body) if isinstance(l, Atom) and not l.negated]
        checks = [l for l in body if not (isinstance(l, Atom) and not l.negated)]

        def rec(k: int, env: Dict[str, Any], used: List[Fact]):
            if k == len(pos):
                notes = []
                for c in checks:
                    if isinstance(c, Builtin):
                        a, b = self._subst(c.a, env), self._subst(c.b, env)
                        try:
                            ok = _BUILTIN[c.op](a, b)
                        except TypeError:
                            ok = False
                        if not ok:
                            return
                        notes.append(f"{_fmt(a)} {c.op} {_fmt(b)}")
                    else:
                        args = tuple(self._subst(t, env) for t in c.args)
                        if any(self._match(Atom(c.pred, c.args), fa, env) is not None for fa in self.db.get(c.pred, ())):
                            return
                        notes.append(f"not {c.pred}({', '.join(map(_fmt, args))})")
                yield env, used, notes
                return
            i, atom = pos[k]
            src = delta.get(atom.pred, set()) if i == delta_pos else self.db.get(atom.pred, set())
            for fa in list(src):
                e2 = self._match(atom, fa, env)
                if e2 is not None:
                    yield from rec(k + 1, e2, used + [(atom.pred, fa)])
        yield from rec(0, {}, [])

    def _fire(self, rule: Rule, delta_pos: int, delta: Dict[str, Set[Tuple]], new: Dict[str, Set[Tuple]]) -> None:
        for env, used, notes in self._solve_body(rule.body, delta_pos, delta):
            args = tuple(self._subst(t, env) for t in rule.head.args)
            f = (rule.head.pred, args)
            if args not in self.db[rule.head.pred] and args not in new[rule.head.pred]:
                new[rule.head.pred].add(args)
                self.why[f] = (rule.name, used, notes)

    def run(self, max_rounds: int = 10_000) -> "Datalog":
        self.db = defaultdict(set)
        self.why = {}
        for p, a in self.edb:
            self.db[p].add(a)
            self.why[(p, a)] = (None, [], [])
        for stratum in self.strata():
            # round 0: naive firing of every rule against the current db
            delta: Dict[str, Set[Tuple]] = defaultdict(set)
            for r in stratum:
                self._fire(r, -1, {}, delta)
            for rounds in range(max_rounds):
                if not any(delta.values()):
                    break
                for p, s in delta.items():
                    self.db[p] |= s
                new: Dict[str, Set[Tuple]] = defaultdict(set)
                for r in stratum:
                    for i, l in enumerate(r.body):
                        if isinstance(l, Atom) and not l.negated and delta.get(l.pred):
                            self._fire(r, i, delta, new)
                delta = new
            else:
                raise DatalogError("round budget exhausted")
        self._dirty = False
        return self

    # -- querying
    def facts(self, pred: str) -> Set[Tuple]:
        if self._dirty:
            self.run()
        return set(self.db.get(pred, set()))

    def holds(self, pred: str, *args: Const) -> bool:
        return tuple(args) in self.facts(pred)

    def query(self, q: str) -> List[Dict[str, Any]]:
        """`query("anc(alice, X)")` -> list of variable bindings (sorted for determinism)."""
        atom = parse_atom(q)
        if self._dirty:
            self.run()
        out = []
        for fa in self.db.get(atom.pred, set()):
            e = self._match(atom, fa, {})
            if e is not None:
                out.append({k: v for k, v in e.items()})
        return sorted(out, key=lambda d: sorted((k, str(v)) for k, v in d.items()))

    def explain(self, pred: str, *args: Const) -> Optional[Proof]:
        if self._dirty:
            self.run()
        f = (pred, tuple(args))
        if f not in self.why:
            return None

        def build(g: Fact, depth: int = 0) -> Proof:
            rule, prem, notes = self.why[g]
            if depth > 10_000:
                raise DatalogError("proof too deep")
            return Proof(g, rule, [build(p, depth + 1) for p in prem], list(notes))
        return build(f)

    def verify_proof(self, proof: Proof) -> bool:
        """Independently re-check a proof tree: every leaf is an EDB fact and every internal node is an instance of
        the named rule whose positive body atoms are exactly the children (built-ins re-evaluated, negations
        re-checked against the final model)."""
        if proof.rule is None:
            return proof.fact in self.edb
        rule = next((r for r in self.rules if r.name == proof.rule), None)
        if rule is None:
            return False
        pos = [l for l in rule.body if isinstance(l, Atom) and not l.negated]
        if len(pos) != len(proof.premises):
            return False
        env: Optional[Dict[str, Any]] = {}
        for atom, child in zip(pos, proof.premises):
            if child.fact[0] != atom.pred or env is None:
                return False
            env = self._match(atom, child.fact[1], env)
        if env is None:
            return False
        head = self._match(rule.head, proof.fact[1], env)
        if head is None:
            return False
        for c in rule.body:
            if isinstance(c, Builtin):
                try:
                    if not _BUILTIN[c.op](self._subst(c.a, head), self._subst(c.b, head)):
                        return False
                except TypeError:
                    return False
            elif isinstance(c, Atom) and c.negated:
                if any(self._match(Atom(c.pred, c.args), fa, head) is not None for fa in self.db.get(c.pred, ())):
                    return False
        return all(self.verify_proof(p) for p in proof.premises)
