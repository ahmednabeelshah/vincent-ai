"""Sympy-based solvers with step verification and exact rational arithmetic.

Math.  Untrusted text is parsed with a character whitelist + `parse_expr` restricted to an explicit local
namespace (no attribute access, no dunder names), so model output is never eval'd as Python.
  * Expression step  a -> b  is valid iff simplify(a - b) == 0 (sound; incomplete only where simplify is).
    As a cheap refutation we first evaluate a-b at random rational points: a non-zero value is a certificate
    that the step is wrong.
  * Equation step  (l1 = r1) -> (l2 = r2) is valid iff both have the same solution set over C (for polynomial /
    rational equations solved by sympy); we report "equivalent", "lossy" (solutions lost) or "spurious"
    (solutions added, e.g. after squaring).
  * Calculus answers are verified by the inverse operation: F is an antiderivative of f iff d/dx F - f == 0;
    derivatives are checked by direct differentiation; limits by sympy.limit.
  * Solutions of equations/systems are verified by back-substitution (exact for rationals).
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

import sympy as sp
from sympy.parsing.sympy_parser import (convert_xor, implicit_multiplication_application, parse_expr,
                                        standard_transformations)

_ALLOWED = re.compile(r"^[\w\s+\-*/^().,=<>!]*$")
_FUNCS = {n: getattr(sp, n) for n in ("sqrt", "exp", "log", "sin", "cos", "tan", "asin", "acos", "atan", "sinh",
                                      "cosh", "tanh", "Abs", "pi", "E", "oo", "Rational", "factorial")}
_TRANS = standard_transformations + (convert_xor, implicit_multiplication_application)


def safe_sympify(s: str, symbols: Optional[Mapping[str, sp.Symbol]] = None) -> sp.Expr:
    s = s.strip()
    if not _ALLOWED.match(s) or "__" in s or len(s) > 2000:
        raise ValueError(f"disallowed expression {s!r}")
    ns: Dict[str, Any] = dict(_FUNCS)
    for name in set(re.findall(r"[A-Za-z_]\w*", s)):
        if name not in ns:
            ns[name] = sp.Symbol(name)
    ns.update(symbols or {})
    return parse_expr(s, local_dict=ns, global_dict={"Integer": sp.Integer, "Float": sp.Float, "Rational": sp.Rational,
                                                    "Symbol": sp.Symbol}, transformations=_TRANS, evaluate=True)


def parse_eq(s: str) -> sp.Eq:
    if s.count("=") != 1 or any(op in s for op in ("<=", ">=", "!=")):
        raise ValueError(f"not an equation: {s!r}")
    l, r = s.split("=")
    return sp.Eq(safe_sympify(l), safe_sympify(r), evaluate=False)


def _sym(e: sp.Basic) -> List[sp.Symbol]:
    return sorted(e.free_symbols, key=str)


def solve_equation(s: str, var: Optional[str] = None) -> List[sp.Expr]:
    eq = parse_eq(s)
    v = sp.Symbol(var) if var else _sym(eq)[0]
    return sorted(sp.solve(eq.lhs - eq.rhs, v), key=sp.default_sort_key)


def solve_system(eqs: Sequence[str]) -> List[Dict[str, sp.Expr]]:
    es = [parse_eq(e) for e in eqs]
    vs = sorted(set().union(*[e.free_symbols for e in es]), key=str)
    sol = sp.solve([e.lhs - e.rhs for e in es], vs, dict=True)
    return [{str(k): v for k, v in d.items()} for d in sol]


def solve_inequality(s: str, var: Optional[str] = None) -> sp.Set:
    m = re.match(r"(.+?)(<=|>=|<|>)(.+)", s)
    if not m:
        raise ValueError("not an inequality")
    l, op, r = safe_sympify(m.group(1)), m.group(2), safe_sympify(m.group(3))
    v = sp.Symbol(var) if var else _sym(l - r)[0]
    rel = {"<": sp.Lt, "<=": sp.Le, ">": sp.Gt, ">=": sp.Ge}[op](l, r)
    return sp.solveset(rel, v, domain=sp.S.Reals)


def simplify(s: str) -> sp.Expr:
    return sp.simplify(safe_sympify(s))


def derivative(s: str, var: str = "x", n: int = 1) -> sp.Expr:
    return sp.diff(safe_sympify(s), sp.Symbol(var), n)


def integral(s: str, var: str = "x", lo: Optional[str] = None, hi: Optional[str] = None) -> sp.Expr:
    e, v = safe_sympify(s), sp.Symbol(var)
    return sp.integrate(e, (v, safe_sympify(lo), safe_sympify(hi))) if lo is not None else sp.integrate(e, v)


def limit(s: str, var: str, point: str) -> sp.Expr:
    return sp.limit(safe_sympify(s), sp.Symbol(var), safe_sympify(point))


def exact_eval(s: str) -> Fraction:
    """Exact rational evaluation of an arithmetic expression ('1/3 + 0.25' -> 7/12). Decimals are read exactly."""
    e = safe_sympify(s)
    e = sp.nsimplify(e, rational=True)
    if not e.is_Rational:
        raise ValueError(f"not rational: {e}")
    return Fraction(int(e.p), int(e.q))


# ------------------------------------------------------------------ verification
@dataclass
class StepCheck:
    ok: bool
    kind: str
    detail: str = ""


def _random_refute(d: sp.Expr, trials: int = 6, seed: int = 0) -> bool:
    """True if a random rational point shows d != 0 (a certificate the step is wrong)."""
    rng = random.Random(seed)
    syms = list(d.free_symbols)
    for _ in range(trials):
        sub = {s: sp.Rational(rng.randint(-40, 40), rng.randint(1, 9)) for s in syms}
        try:
            v = d.subs(sub)
            if v.is_number and v.is_finite and abs(complex(sp.N(v))) > 1e-9:
                return True
        except (TypeError, ZeroDivisionError, ValueError):
            continue
    return False


def expressions_equal(a: str, b: str) -> bool:
    d = safe_sympify(a) - safe_sympify(b)
    if _random_refute(d):
        return False
    return sp.simplify(d) == 0


def check_step(prev: str, nxt: str) -> StepCheck:
    """Verify one derivation step between expressions or equations."""
    if "=" in prev and "=" in nxt:
        e1, e2 = parse_eq(prev), parse_eq(nxt)
        vs = sorted((e1.free_symbols | e2.free_symbols), key=str)
        if not vs:
            return StepCheck(bool(sp.simplify((e1.lhs - e1.rhs) - (e2.lhs - e2.rhs)) == 0), "equation")
        v = vs[0]
        s1 = set(sp.solve(e1.lhs - e1.rhs, v))
        s2 = set(sp.solve(e2.lhs - e2.rhs, v))
        s1 = {sp.nsimplify(x) for x in s1}
        s2 = {sp.nsimplify(x) for x in s2}
        if s1 == s2:
            return StepCheck(True, "equation", "equivalent")
        if s2 < s1:
            return StepCheck(False, "equation", f"lossy: lost {s1 - s2}")
        if s1 < s2:
            return StepCheck(False, "equation", f"spurious: added {s2 - s1}")
        return StepCheck(False, "equation", f"different solutions {s1} vs {s2}")
    ok = expressions_equal(prev, nxt)
    return StepCheck(ok, "expression", "" if ok else "not equal")


def verify_chain(steps: Sequence[str]) -> List[StepCheck]:
    """Check every consecutive pair of a worked solution; first failing index pinpoints the error."""
    return [check_step(a, b) for a, b in zip(steps, steps[1:])]


def verify_solution(eq: str, var: str, value: str) -> bool:
    e = parse_eq(eq)
    d = (e.lhs - e.rhs).subs(sp.Symbol(var), safe_sympify(value))
    return sp.simplify(d) == 0


def verify_antiderivative(f: str, F: str, var: str = "x") -> bool:
    return sp.simplify(sp.diff(safe_sympify(F), sp.Symbol(var)) - safe_sympify(f)) == 0


def verify_derivative(f: str, df: str, var: str = "x") -> bool:
    return expressions_equal(str(sp.diff(safe_sympify(f), sp.Symbol(var))), df)


@dataclass
class MathTask:
    kind: str                     # solve | system | simplify | diff | integrate | inequality
    expr: Union[str, Sequence[str]]
    var: str = "x"
    meta: Dict[str, Any] = field(default_factory=dict)


def check_answer(task: MathTask, answer: str) -> bool:
    """Objective checker for an LLM's final answer to a MathTask (RLVR-style reward)."""
    try:
        if task.kind == "solve":
            vals = [a for a in re.split(r"[,;]|\bor\b", answer) if a.strip()]
            vals = [re.sub(rf"^\s*{task.var}\s*=", "", v) for v in vals]
            gold = {sp.nsimplify(x) for x in solve_equation(str(task.expr), task.var)}
            got = {sp.nsimplify(safe_sympify(v)) for v in vals}
            return got == gold
        if task.kind == "system":
            pairs = dict(re.findall(r"(\w+)\s*=\s*([^,;]+)", answer))
            sols = solve_system(list(task.expr))
            return any(all(k in pairs and sp.simplify(safe_sympify(pairs[k]) - v) == 0 for k, v in s.items()) for s in sols)
        if task.kind == "simplify":
            return expressions_equal(str(task.expr), answer)
        if task.kind == "diff":
            return verify_derivative(str(task.expr), answer, task.var)
        if task.kind == "integrate":
            return verify_antiderivative(str(task.expr), re.sub(r"\+\s*C\s*$", "", answer), task.var)
        if task.kind == "inequality":
            return solve_inequality(str(task.expr), task.var) == solve_inequality(answer, task.var)
    except (ValueError, TypeError, SyntaxError, sp.SympifyError, IndexError, NotImplementedError):
        return False
    raise ValueError(task.kind)
