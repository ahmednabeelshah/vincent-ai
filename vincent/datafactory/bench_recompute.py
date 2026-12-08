"""Independent recomputation of every math gold answer in ``data/reasoning_bench`` (audit, not a generator).

Each entry recomputes the answer from the question by brute force / exact enumeration / sympy, without reading the
stored gold. ``audit_reasoning_bench`` then compares the recomputed value with the gold, every ``accepted_forms``
entry (each must equal gold) and every ``wrong_answers`` entry (each must differ from gold). The checker used for the
comparison is the benchmark's own exact sympy checker, so a disagreement is a data defect, not a parsing quirk.
"""
from __future__ import annotations

import itertools
import math
from fractions import Fraction as F
from typing import Callable, Dict


def _sp():
    import sympy as sp
    return sp


def _abs_equation():
    sp = _sp()
    x = sp.Symbol("x", real=True)
    return sp.FiniteSet(*sp.solveset(sp.Abs(x - 3) - (2 * x + 1), x, domain=sp.S.Reals))


def _arith_geom():
    sp = _sp()
    n = sp.Symbol("n", integer=True, positive=True)
    return sp.summation(n / 2 ** n, (n, 1, sp.oo))


def _bayes():
    p, sens, fp = F(1, 100), F(9, 10), F(1, 20)
    return p * sens / (p * sens + (1 - p) * fp)


def _balanced(n=7):
    count = 0
    for bits in itertools.combinations(range(2 * n), n):
        s, depth, ok = set(bits), 0, True
        for i in range(2 * n):
            depth += 1 if i in s else -1
            if depth < 0:
                ok = False
                break
        count += ok
    return count


def _cos_pi_12():
    sp = _sp()
    return sp.cos(sp.pi / 12)


def _crt():
    return next(n for n in range(1, 1000) if n % 3 == 2 and n % 5 == 3 and n % 7 == 2)


def _derangements():
    return sum(all(p[i] != i for i in range(6)) for p in itertools.permutations(range(6)))


def _derivative():
    sp = _sp()
    x = sp.Symbol("x")
    return sp.diff(x ** 3 * sp.log(x), x)


def _dice_prime():
    primes = {2, 3, 5, 7, 11}
    return F(sum(a + b in primes for a in range(1, 7) for b in range(1, 7)), 36)


def _expected_hh():
    # Markov chain: E0 = 1 + (E1 + E0)/2 ; E1 = 1 + (0 + E0)/2  -> solve exactly
    sp = _sp()
    e0, e1 = sp.symbols("e0 e1")
    sol = sp.solve([sp.Eq(e0, 1 + (e1 + e0) / 2), sp.Eq(e1, 1 + e0 / 2)], [e0, e1])
    return sol[e0]


def _floor_sum():
    return sum(k // 3 for k in range(1, 101))


def _geometric_prob():
    sp = _sp()
    x, y = sp.symbols("x y", positive=True)
    # region x+y<1, xy<2/9 within the unit square; split where 1-x = (2/9)/x, i.e. x in {1/3, 2/3}
    a, b = sp.Rational(1, 3), sp.Rational(2, 3)
    part = sp.integrate(1 - x, (x, 0, a)) + sp.integrate(sp.Rational(2, 9) / x, (x, a, b)) + sp.integrate(1 - x, (x, b, 1))
    return sp.nsimplify(sp.simplify(part))


def _harmonic():
    return sum(F(1, k) for k in range(1, 7))


def _integral():
    sp = _sp()
    x = sp.Symbol("x")
    return sp.integrate(x ** 2 * sp.exp(x), (x, 0, 1))


def _lattice():
    total = 0
    for steps in itertools.combinations(range(10), 6):           # positions of the 6 right-steps
        x = y = 0
        hit = False
        for i in range(10):
            if i in steps:
                x += 1
            else:
                y += 1
            hit |= (x, y) == (3, 2)
        total += not hit
    return total


def _lcm_pairs():
    return sum(math.lcm(a, b) == 72 for a in range(1, 73) for b in range(1, 73))


def _max_area():
    sp = _sp()
    t = sp.Symbol("t")
    area = 4 * 3 * sp.cos(t) * 2 * sp.sin(t)
    crit = [c for c in sp.solve(sp.diff(area, t), t) if 0 < float(c) < float(sp.pi / 2)]
    return max(sp.simplify(area.subs(t, c)) for c in crit)


def _modpow():
    v = 1
    for _ in range(1000):
        v = v * 3 % 13
    return v


def _poly_rem():
    sp = _sp()
    x = sp.Symbol("x")
    return sp.rem(x ** 100, x ** 2 - 1, x)


def _recurrence():
    a = 1
    for n in range(1, 10):
        a = 2 * a + n
    return a


def _root_squares():
    sp = _sp()
    x = sp.Symbol("x")
    r, s = sp.solve(x ** 2 - 5 * x + 3, x)
    return sp.simplify(r ** 2 + s ** 2)


def _sum_divisors():
    return sum(d for d in range(1, 361) if 360 % d == 0)


def _tel_product():
    out = F(1)
    for k in range(2, 51):
        out *= 1 - F(1, k * k)
    return out


def _tel_sum():
    return sum(F(1, k * (k + 1)) for k in range(1, 21))


RECOMPUTE: Dict[str, Callable] = {
    "abs_equation": _abs_equation, "arith_geom_series": _arith_geom, "bayes_test": _bayes, "catalan_paths": _balanced,
    "cos_pi_12": _cos_pi_12, "crt_small": _crt, "derangements6": _derangements, "derivative_xlnx": _derivative,
    "dice_prime": _dice_prime, "expected_hh": _expected_hh, "floor_sum": _floor_sum, "geometric_prob": _geometric_prob,
    "harmonic_partial": _harmonic, "integral_x2ex": _integral, "lattice_avoid": _lattice, "lcm_pairs": _lcm_pairs,
    "max_area": _max_area, "modpow": _modpow, "poly_remainder": _poly_rem, "recurrence": _recurrence,
    "root_squares": _root_squares, "sum_divisors": _sum_divisors, "telescoping_product": _tel_product,
    "telescoping_sum": _tel_sum,
}


def _to_text(value) -> str:
    sp = _sp()
    if isinstance(value, F):
        return f"{value.numerator}/{value.denominator}"
    if isinstance(value, sp.Set):
        return "{" + ", ".join(str(v) for v in value) + "}"
    return str(value).replace("**", "^")


def audit_reasoning_bench(suite=None) -> dict:
    """Recompute every math gold; check accepted forms equal and wrong answers differ (exact checker)."""
    from ..benchmarks.reasoning_bench import check_math_answer, load_suite
    suite = suite or load_suite()
    rows, problems = [], []
    for task in suite.tasks:
        if task["domain"] != "math":
            continue
        fn = RECOMPUTE.get(task["id"])
        if fn is None:
            problems.append(f"{task['id']}: no independent recomputation")
            continue
        value = _to_text(fn())
        gold_ok = check_math_answer(f"\\boxed{{{value}}}", task).ok
        forms_bad = [f for f in task.get("accepted_forms", []) if not check_math_answer(f"\\boxed{{{f}}}", task).ok]
        wrong_pass = [w for w in task["wrong_answers"] if check_math_answer(f"\\boxed{{{w}}}", task).ok]
        if not gold_ok:
            problems.append(f"{task['id']}: recomputed {value} != gold {task['answer']}")
        if forms_bad:
            problems.append(f"{task['id']}: accepted forms rejected {forms_bad}")
        if wrong_pass:
            problems.append(f"{task['id']}: wrong answers accepted {wrong_pass}")
        rows.append({"id": task["id"], "recomputed": value, "gold": task["answer"], "ok": gold_ok and not forms_bad and not wrong_pass})
    return {"checked": len(rows), "ok": not problems, "problems": problems, "rows": rows}
