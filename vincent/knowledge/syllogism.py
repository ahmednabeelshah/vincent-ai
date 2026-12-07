"""First-order-lite reasoning: monadic predicate logic (categorical syllogisms, sorites, individuals) decided by SAT.

Math.  Monadic first-order logic (only unary predicates, no function symbols) has the finite-model property and a
complete "Venn" characterisation: with k predicate terms T_1..T_k, a structure is determined (up to the truth of
every monadic sentence) by WHICH of the 2^k regions  R_b = {x : T_i(x) <-> b_i for all i}  are non-empty, plus the
region each named individual lives in.  So we introduce boolean variables
    r_b  ("region b is non-empty")   and   m_{c,T}  ("individual c has property T")
and translate
    All X are Y      ->  AND_{b: b_X & ~b_Y} ~r_b
    No X are Y       ->  AND_{b: b_X &  b_Y} ~r_b
    Some X are Y     ->  OR_{b: b_X &  b_Y}  r_b
    Some X are not Y ->  OR_{b: b_X & ~b_Y}  r_b
    c is X / c is not X -> m_{c,X} / ~m_{c,X},   with   (AND_T m_{c,T} == b_T) -> r_b  (c's region is non-empty).
Existential import (Aristotelian reading) adds  OR_{b: b_X} r_b  for each term X.  Then
    premises |= conclusion  <=>  premises & ~conclusion is UNSAT    (decided by vincent.knowledge.logic DPLL)
which is sound and complete for this fragment.  Known check (tested): of the 256 mood/figure syllogisms, exactly 15
are valid under the modern (Boolean) reading and 24 when every term is assumed non-empty.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from .logic import And, Formula, Not, Or, Var, conj, disj, satisfiable

FORMS = ("A", "E", "I", "O")   # All / No / Some / Some-not


@dataclass(frozen=True)
class Cat:
    """Categorical proposition: form in {A,E,I,O}, subject term, predicate term."""
    form: str
    s: str
    p: str

    def __str__(self) -> str:
        return {"A": "All {s} are {p}", "E": "No {s} are {p}", "I": "Some {s} are {p}",
                "O": "Some {s} are not {p}"}[self.form].format(s=self.s, p=self.p)


@dataclass(frozen=True)
class Member:
    """Singular proposition: individual `c` is (or is not) a `term`."""
    c: str
    term: str
    positive: bool = True

    def __str__(self) -> str:
        return f"{self.c} is {'' if self.positive else 'not '}{self.term}"


Statement = object  # Cat | Member


def _terms(stmts: Sequence[Statement]) -> List[str]:
    ts: List[str] = []
    for st in stmts:
        for t in ((st.s, st.p) if isinstance(st, Cat) else (st.term,)):  # type: ignore[union-attr]
            if t not in ts:
                ts.append(t)
    return ts


def _consts(stmts: Sequence[Statement]) -> List[str]:
    return sorted({st.c for st in stmts if isinstance(st, Member)})


class MonadicEncoder:
    def __init__(self, terms: Sequence[str], consts: Sequence[str]):
        self.terms, self.consts = list(terms), list(consts)
        self.regions = list(itertools.product([0, 1], repeat=len(self.terms)))
        self.ix = {t: i for i, t in enumerate(self.terms)}

    def r(self, b: Tuple[int, ...]) -> Var:
        return Var("r_" + "".join(map(str, b)))

    def m(self, c: str, t: str) -> Var:
        return Var(f"m_{c}_{self.ix[t]}")

    def enc(self, st: Statement) -> Formula:
        if isinstance(st, Member):
            v = self.m(st.c, st.term)
            return v if st.positive else Not(v)
        assert isinstance(st, Cat)
        i, j = self.ix[st.s], self.ix[st.p]
        if st.form == "A":
            return conj(Not(self.r(b)) for b in self.regions if b[i] and not b[j])
        if st.form == "E":
            return conj(Not(self.r(b)) for b in self.regions if b[i] and b[j])
        if st.form == "I":
            return disj(self.r(b) for b in self.regions if b[i] and b[j])
        if st.form == "O":
            return disj(self.r(b) for b in self.regions if b[i] and not b[j])
        raise ValueError(st.form)

    def background(self, existential_import: bool) -> List[Formula]:
        bg: List[Formula] = []
        for c in self.consts:
            for b in self.regions:
                inside = conj(self.m(c, t) if b[k] else Not(self.m(c, t)) for k, t in enumerate(self.terms))
                bg.append(Or(Not(inside), self.r(b)))
        if existential_import:
            for k in range(len(self.terms)):
                bg.append(disj(self.r(b) for b in self.regions if b[k]))
        return bg


@dataclass
class MonadicVerdict:
    label: str                      # "valid" (entailed) | "contradicted" (negation entailed) | "unknown"
    countermodel: Optional[Dict[str, List[str]]] = None   # non-empty regions as lists of terms, when not valid

    @property
    def valid(self) -> bool:
        return self.label == "valid"


def check(premises: Sequence[Statement], conclusion: Statement, existential_import: bool = False) -> MonadicVerdict:
    """Decide premises |= conclusion in monadic FOL. Returns valid / contradicted / unknown (+ a countermodel)."""
    allst = list(premises) + [conclusion]
    enc = MonadicEncoder(_terms(allst), _consts(allst))
    base = enc.background(existential_import) + [enc.enc(p) for p in premises]
    concl = enc.enc(conclusion)
    if satisfiable(base) is None:
        return MonadicVerdict("valid", None)       # inconsistent premises entail everything (ex falso)
    cm = satisfiable(base + [Not(concl)])
    if cm is None:
        return MonadicVerdict("valid")
    model = {"nonempty_regions": [",".join(t for k, t in enumerate(enc.terms) if b[k]) or "(none)"
                                  for b in enc.regions if cm.get(enc.r(b).name, False)]}
    if satisfiable(base + [concl]) is None:
        return MonadicVerdict("contradicted", model)
    return MonadicVerdict("unknown", model)


def consistent(stmts: Sequence[Statement], existential_import: bool = False) -> bool:
    enc = MonadicEncoder(_terms(stmts), _consts(stmts))
    return satisfiable(enc.background(existential_import) + [enc.enc(s) for s in stmts]) is not None


FIGURES = {1: (("M", "P"), ("S", "M")), 2: (("P", "M"), ("S", "M")), 3: (("M", "P"), ("M", "S")), 4: (("P", "M"), ("M", "S"))}


def syllogism(mood: str, figure: int, S: str = "S", M: str = "M", P: str = "P") -> Tuple[List[Cat], Cat]:
    """Build the standard-form syllogism with mood e.g. 'AAA' and figure 1..4 (major premise first)."""
    names = {"S": S, "M": M, "P": P}
    (a1, b1), (a2, b2) = FIGURES[figure]
    prem = [Cat(mood[0], names[a1], names[b1]), Cat(mood[1], names[a2], names[b2])]
    return prem, Cat(mood[2], S, P)


def valid_forms(existential_import: bool = False) -> List[str]:
    out = []
    for mood in itertools.product(FORMS, repeat=3):
        for fig in (1, 2, 3, 4):
            prem, concl = syllogism("".join(mood), fig)
            if check(prem, concl, existential_import).valid:
                out.append(f"{''.join(mood)}-{fig}")
    return out
