"""Mathematical reasoning generators: multi-step word problems, algebra, number theory.

Construction: problems are built *backwards* from a chosen solution with exact ``Fraction`` arithmetic, so the
gold answer is exact. Every arithmetic step is rendered as ``a op b = c`` so the independent checker can re-evaluate
each step of the chain of thought (not just the final answer). Algebra specs carry sympy-parsable equations that the
checker solves with sympy, independently of how the generator chose the roots; number-theory specs are re-computed
with ``sympy.ntheory`` while the generator uses its own elementary loops.
"""
from __future__ import annotations

import math
import random
from fractions import Fraction as F
from typing import Any, Callable, Dict, List, Tuple

from .base import NAMES, boxed, fmt_num, is_terminating, pick

ITEMS = ["notebooks", "lamps", "tickets", "mugs", "plants", "books", "bottles", "chairs", "kites", "jars",
         "candles", "posters", "puzzles", "scarves", "batteries", "brushes", "baskets", "maps", "pencils", "tiles"]
UNITS = ["parts", "widgets", "bolts", "panels", "gears", "cups", "loaves", "bricks", "boxes", "masks"]
FOODS = ["flour", "sugar", "rice", "oats", "milk", "butter"]


def _wp_shop(rng: random.Random, lvl: int) -> Tuple[str, List[str], F, str]:
    n, p = rng.randint(2, 6 + 4 * lvl), rng.randint(2, 40) * 5
    d, s = pick(rng, [10, 20, 25, 30, 40, 50]), rng.randint(3, 15)
    who, it = pick(rng, NAMES), pick(rng, ITEMS)
    sub = n * p
    disc = F(sub * d, 100)
    tot = sub - disc + s
    q = pick(rng, [f"{who} buys {n} {it} at ${p} each. The store takes {d}% off the total, then adds ${s} for delivery. How much does {who} pay in dollars?",
                   f"A school orders {n} {it} priced at {p} dollars apiece, gets a {d} percent discount on the order, and pays a {s} dollar shipping fee. What is the final cost in dollars?"])
    steps = [f"Subtotal: {n} × {p} = {sub}.", f"Discount: {sub} × {d} / 100 = {fmt_num(disc)}.",
             f"After discount: {sub} - {fmt_num(disc)} = {fmt_num(sub - disc)}.", f"With delivery: {fmt_num(sub - disc)} + {s} = {fmt_num(tot)}."]
    return q, steps, tot, f"{n}*{p}*(100-{d})/100+{s}"


def _wp_boxes(rng: random.Random, lvl: int) -> Tuple[str, List[str], F, str]:
    w, r, h, b = rng.randint(2, 9), rng.randint(5, 30 + 10 * lvl), rng.randint(2, 10), rng.randint(6, 24)
    u = pick(rng, UNITS)
    t = w * r * h
    qn, rem = divmod(t, b)
    q = f"A workshop runs {w} machines. Each machine makes {r} {u} per hour, and they all run for {h} hours. The {u} are packed in boxes of {b}. How many boxes can be filled completely?"
    steps = [f"Total made: {w} × {r} × {h} = {t}.", f"Division with remainder: {b} × {qn} + {rem} = {t}, so {qn} full boxes."]
    return q, steps, F(qn), f"({w}*{r}*{h}-({w}*{r}*{h})%{b})/{b}"


def _wp_ages(rng: random.Random, lvl: int) -> Tuple[str, List[str], F, str]:
    b, k, y = rng.randint(3, 30), rng.randint(1, 25), rng.randint(2, 15)
    a = b + k
    s = a + y + b + y
    n1, n2 = rng.sample(NAMES, 2)
    q = f"{n1} is {k} years older than {n2}. In {y} years, the sum of their ages will be {s}. How old is {n2} now?"
    steps = [f"Sum now: {s} - 2 × {y} = {s - 2 * y}.", f"Twice {n2}'s age: {s - 2 * y} - {k} = {s - 2 * y - k}.",
             f"{n2}'s age: {s - 2 * y - k} / 2 = {b}."]
    return q, steps, F(b), f"({s}-2*{y}-{k})/2"


def _wp_speed(rng: random.Random, lvl: int) -> Tuple[str, List[str], F, str]:
    for _ in range(50):
        v1, t1, v2, t2 = rng.randint(30, 110), rng.randint(1, 4), rng.randint(30, 110), rng.randint(1, 4)
        avg = F(v1 * t1 + v2 * t2, t1 + t2)
        if is_terminating(avg, 2):
            break
    who = pick(rng, NAMES)
    q = f"{who} drives at {v1} km/h for {t1} hours and then at {v2} km/h for {t2} hours. What is the average speed for the whole trip in km/h?"
    steps = [f"First leg: {v1} × {t1} = {v1 * t1} km.", f"Second leg: {v2} × {t2} = {v2 * t2} km.",
             f"Total distance: {v1 * t1} + {v2 * t2} = {v1 * t1 + v2 * t2} km.", f"Total time: {t1} + {t2} = {t1 + t2} h.",
             f"Average: {v1 * t1 + v2 * t2} / {t1 + t2} = {fmt_num(avg)} km/h."]
    return q, steps, avg, f"({v1}*{t1}+{v2}*{t2})/({t1}+{t2})"


def _wp_savings(rng: random.Random, lvl: int) -> Tuple[str, List[str], F, str]:
    a, w, s0 = rng.randint(5, 60), rng.randint(3, 12 + 4 * lvl), rng.randint(0, 100)
    c, d = rng.randint(5, 50), rng.randint(5, 50)
    who = pick(rng, NAMES)
    tot = s0 + a * w
    q = f"{who} has ${s0} and saves ${a} every week for {w} weeks. Then {who} spends ${c} on a gift and ${d} on a concert ticket. How many dollars are left?"
    steps = [f"Saved: {a} × {w} = {a * w}.", f"Total: {s0} + {a * w} = {tot}.", f"Spent: {c} + {d} = {c + d}.",
             f"Left: {tot} - {c + d} = {tot - c - d}."]
    return q, steps, F(tot - c - d), f"{s0}+{a}*{w}-{c}-{d}"


def _wp_recipe(rng: random.Random, lvl: int) -> Tuple[str, List[str], F, str]:
    s, t = rng.randint(2, 8), rng.randint(3, 24)
    qty = F(rng.randint(1, 12), pick(rng, [1, 2, 4]))
    food = pick(rng, FOODS)
    per = qty / s
    res = per * t
    q = f"A recipe for {s} servings needs {fmt_num(qty)} cups of {food}. How many cups of {food} are needed for {t} servings?"
    steps = [f"Per serving: {fmt_num(qty)} / {s} = {fmt_num(per)}.", f"For {t} servings: {fmt_num(per)} × {t} = {fmt_num(res)}."]
    return q, steps, res, f"{fmt_num(qty)}/{s}*{t}"


def _wp_inventory(rng: random.Random, lvl: int) -> Tuple[str, List[str], F, str]:
    n0, r, o, d = rng.randint(50, 500), rng.randint(10, 80), rng.randint(5, 60), rng.randint(2, 9 + lvl)
    it = pick(rng, ITEMS)
    end = n0 + (r - o) * d
    if end < 0:
        o = r - 1
        end = n0 + (r - o) * d
    q = f"A warehouse starts with {n0} {it}. Every day it receives {r} {it} and ships out {o}. How many {it} are in the warehouse after {d} days?"
    steps = [f"Net change per day: {r} - {o} = {r - o}.", f"Change over {d} days: {r - o} × {d} = {(r - o) * d}.",
             f"Final stock: {n0} + {(r - o) * d} = {end}."]
    return q, steps, F(end), f"{n0}+({r}-{o})*{d}"


def _wp_ratio(rng: random.Random, lvl: int) -> Tuple[str, List[str], F, str]:
    a, b, c = rng.randint(1, 7), rng.randint(1, 7), rng.randint(1, 7)
    unit = rng.randint(2, 20 + 5 * lvl)
    tot = (a + b + c) * unit
    n1, n2, n3 = rng.sample(NAMES, 3)
    big = max(a, b, c) * unit
    q = f"{n1}, {n2} and {n3} share {tot} marbles in the ratio {a}:{b}:{c}. How many marbles does the person with the largest share get?"
    steps = [f"Total parts: {a} + {b} + {c} = {a + b + c}.", f"One part: {tot} / {a + b + c} = {unit}.",
             f"Largest share: {max(a, b, c)} × {unit} = {big}."]
    return q, steps, F(big), f"max({a},{b},{c})*{tot}/({a}+{b}+{c})"


def _wp_percent(rng: random.Random, lvl: int) -> Tuple[str, List[str], F, str]:
    p0 = rng.randint(2, 50) * 20
    up, dn = pick(rng, [10, 20, 25, 50]), pick(rng, [10, 20, 25, 40])
    p1 = F(p0 * (100 + up), 100)
    p2 = p1 * F(100 - dn, 100)
    it = pick(rng, ITEMS)
    q = f"A batch of {it} costs ${p0}. The price rises by {up}% and later falls by {dn}%. What is the final price in dollars?"
    steps = [f"After the rise: {p0} × {100 + up} / 100 = {fmt_num(p1)}.", f"After the fall: {fmt_num(p1)} × {100 - dn} / 100 = {fmt_num(p2)}."]
    return q, steps, p2, f"{p0}*(100+{up})/100*(100-{dn})/100"


def _wp_tank(rng: random.Random, lvl: int) -> Tuple[str, List[str], F, str]:
    r2 = rng.randint(1, 10)
    r1 = r2 + rng.randint(1, 10)
    tmin = rng.randint(3, 40 + 10 * lvl)
    cap = (r1 - r2) * tmin
    q = f"A tank holds {cap} liters. A pipe fills it at {r1} liters per minute while a leak drains {r2} liters per minute. Starting empty, how many minutes until the tank is full?"
    steps = [f"Net rate: {r1} - {r2} = {r1 - r2} L/min.", f"Time: {cap} / {r1 - r2} = {tmin} minutes."]
    return q, steps, F(tmin), f"{cap}/({r1}-{r2})"


WORD_TEMPLATES: Dict[str, Callable[[random.Random, int], Tuple[str, List[str], F, str]]] = {
    "shop": _wp_shop, "boxes": _wp_boxes, "ages": _wp_ages, "speed": _wp_speed, "savings": _wp_savings,
    "recipe": _wp_recipe, "inventory": _wp_inventory, "ratio": _wp_ratio, "percent": _wp_percent, "tank": _wp_tank}


def word_problem(rng: random.Random, lvl: int) -> Dict[str, Any]:
    tid = pick(rng, sorted(WORD_TEMPLATES))
    q, steps, gold, expr = WORD_TEMPLATES[tid](rng, lvl)
    g = fmt_num(gold)
    return {"task": "word_problem", "template": f"math.word.{tid}", "prompt": q + " Show your steps.",
            "response": "\n".join(steps) + "\n" + boxed("Final answer", g),
            "spec": {"gold": g, "expr": expr, "step_check": True}, "difficulty": lvl}


# ------------------------------------------------------------------ algebra (sympy-checked)
def _poly(coeffs: List[int]) -> str:
    """coeffs high->low degree, rendered like '3x^2 - 7x + 2'."""
    deg = len(coeffs) - 1
    out = []
    for i, c in enumerate(coeffs):
        p = deg - i
        if c == 0:
            continue
        mag = abs(c)
        core = ("" if mag == 1 and p > 0 else str(mag)) + ("x" if p >= 1 else "") + (f"^{p}" if p >= 2 else "")
        out.append(("-" if c < 0 else "+") + core)
    s = " ".join(out) if out else "0"
    s = s.replace("+", "+ ").replace("-", "- ")
    s = s[2:] if s.startswith("+ ") else ("-" + s[2:] if s.startswith("- ") else s)
    return s


def algebra(rng: random.Random, lvl: int) -> Dict[str, Any]:
    kind = pick(rng, ["linear", "system", "quadratic", "expand", "derivative", "inequality"])
    if kind == "linear":
        x = rng.randint(-20, 20)
        a, c = rng.randint(2, 12), rng.randint(1, 11)
        if a == c:
            a += 1
        b = rng.randint(-30, 30)
        d = a * x + b - c * x
        q = f"Solve for x: {a}x + {b} = {c}x + {d}."
        steps = [f"Move x terms: {a}x - {c}x = {a - c}x.", f"Move constants: {d} - {b} = {d - b}.",
                 f"So {a - c}x = {d - b}, x = {d - b} / {a - c} = {x}."]
        gold, eqs, target = str(x), [f"{a}*x + {b} - ({c}*x + {d})"], "x"
    elif kind == "system":
        x, y = rng.randint(-9, 9), rng.randint(-9, 9)
        while True:
            a1, b1, a2, b2 = (rng.randint(-6, 6) or 1 for _ in range(4))
            det = a1 * b2 - a2 * b1
            if det != 0:
                break
        c1, c2 = a1 * x + b1 * y, a2 * x + b2 * y
        tgt = pick(rng, ["x", "y", "x + y", "x*y"])
        val = {"x": x, "y": y, "x + y": x + y, "x*y": x * y}[tgt]
        q = f"Solve the system {a1}x + {b1}y = {c1} and {a2}x + {b2}y = {c2}. What is {tgt.replace('*', '·')}?"
        steps = [f"Determinant: {a1} × {b2} - {a2} × {b1} = {det}.",
                 f"Cramer: x = ({c1} × {b2} - {c2} × {b1}) / {det} = {x}.",
                 f"Cramer: y = ({a1} × {c2} - {a2} × {c1}) / {det} = {y}."]
        steps = [s.replace("+ -", "- ") for s in steps]
        q = q.replace("+ -", "- ")
        gold, eqs, target = str(val), [f"{a1}*x + {b1}*y - ({c1})", f"{a2}*x + {b2}*y - ({c2})"], tgt
    elif kind == "quadratic":
        r1, r2 = rng.randint(-12, 12), rng.randint(-12, 12)
        k = pick(rng, [1, 1, 2, 3])
        co = [k, -k * (r1 + r2), k * r1 * r2]
        ask = pick(rng, ["larger root", "sum of the squares of the roots"])
        val = max(r1, r2) if ask == "larger root" else r1 * r1 + r2 * r2
        q = f"For the equation {_poly(co)} = 0, find the {ask}."
        steps = [f"Divide by {k} and factor: (x - {r1})(x - {r2}) = 0.".replace("- -", "+ "), f"Roots: {r1} and {r2}."]
        if ask != "larger root":
            steps.append(f"Sum of squares: {r1} × {r1} + {r2} × {r2} = {val}.".replace("+ -", "- "))
        gold, eqs, target = str(val), [f"{co[0]}*x**2 + ({co[1]})*x + ({co[2]})"], ("max_root" if ask == "larger root" else "sum_sq_roots")
    elif kind == "expand":
        a, b, c, d = (rng.randint(-9, 9) or 2 for _ in range(4))
        co = [a * c, a * d + b * c, b * d]
        q = f"Expand ({_poly([a, b])})({_poly([c, d])}) and simplify."
        steps = [f"Outer terms: {a}x × {c}x = {a * c}x^2.", f"Middle: {a} × {d} + {b} × {c} = {a * d + b * c}.", f"Constant: {b} × {d} = {b * d}."]
        steps = [s.replace("+ -", "- ") for s in steps]
        gold, eqs, target = _poly(co), [f"({a}*x + ({b}))*({c}*x + ({d}))"], "expand"
    elif kind == "derivative":
        co = [rng.randint(-5, 5) for _ in range(2 + min(lvl, 2))]
        co[0] = co[0] or 1
        x0 = rng.randint(-4, 4)
        deg = len(co) - 1
        dco = [c * (deg - i) for i, c in enumerate(co[:-1])]
        val = sum(c * x0 ** (deg - 1 - i) for i, c in enumerate(dco))
        q = f"Let p(x) = {_poly(co)}. Compute p'({x0})."
        steps = [f"p'(x) = {_poly(dco)}.", f"Evaluate at x = {x0}: p'({x0}) = {val}."]
        gold, eqs, target = str(val), ["+".join(f"({c})*x**{deg - i}" for i, c in enumerate(co))], f"deriv_at:{x0}"
    else:
        a, b = rng.randint(2, 9), rng.randint(-20, 20)
        c = rng.randint(-30, 50)
        # smallest integer x with a x + b > c  <=>  x > (c-b)/a
        bound = F(c - b, a)
        val = math.floor(bound) + 1
        q = f"What is the smallest integer x such that {a}x + {b} > {c}?".replace("+ -", "- ")
        steps = [f"Subtract: {c} - {b} = {c - b}.", f"Divide: x > {c - b} / {a} = {fmt_num(bound)}.",
                 f"Smallest integer greater than {fmt_num(bound)} is {val}."]
        gold, eqs, target = str(val), [f"{a}*x + ({b}) - ({c})"], "min_int_gt"
    return {"task": "algebra", "template": f"math.algebra.{kind}", "prompt": q,
            "response": "\n".join(steps) + "\n" + boxed("Final answer", gold),
            "spec": {"gold": gold, "sympy": {"kind": kind, "eqs": eqs, "target": target}}, "difficulty": lvl + 1}


# ------------------------------------------------------------------ number theory
def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    i = 2
    while i * i <= n:
        if n % i == 0:
            return False
        i += 1
    return True


# Eval-reserved instances: the reasoning benchmark asks sigma(360); training must not contain it in any phrasing.
EVAL_RESERVED_SIGMA = frozenset({360})


def number_theory(rng: random.Random, lvl: int) -> Dict[str, Any]:
    kind = pick(rng, ["modinv", "crt", "totient", "ndiv", "lastdigits", "lcm3", "sigma"])
    if kind == "modinv":
        m = pick(rng, [p for p in range(11, 200) if _is_prime(p)])
        a = rng.randint(2, m - 1)
        inv = next(x for x in range(1, m) if a * x % m == 1)
        q = f"Find the multiplicative inverse of {a} modulo {m}, as an integer between 1 and {m - 1}."
        steps = [f"We need x with {a}x ≡ 1 (mod {m}).", f"Check: {a} × {inv} = {a * inv} = {m} × {a * inv // m} + 1."]
        gold, args = inv, [a, m]
    elif kind == "crt":
        m1, m2 = rng.sample([3, 4, 5, 7, 9, 11, 13], 2)
        while math.gcd(m1, m2) != 1:
            m2 += 1
        x = rng.randint(0, m1 * m2 - 1)
        r1, r2 = x % m1, x % m2
        q = f"Find the smallest non-negative integer x with x ≡ {r1} (mod {m1}) and x ≡ {r2} (mod {m2})."
        steps = [f"Candidates ≡ {r1} mod {m1} below {m1 * m2} are checked mod {m2}.", f"x = {x}: {x} mod {m1} = {r1}, {x} mod {m2} = {r2}."]
        gold, args = x, [r1, m1, r2, m2]
    elif kind == "totient":
        n = rng.randint(10, 300 * lvl)
        phi = sum(1 for k in range(1, n + 1) if math.gcd(k, n) == 1)
        q = f"How many integers from 1 to {n} are coprime to {n}?"
        steps = [f"This is Euler's totient φ({n}); counting k with gcd(k, {n}) = 1 gives {phi}."]
        gold, args = phi, [n]
    elif kind == "ndiv":
        n = rng.randint(12, 2000 * lvl)
        nd = sum(1 for k in range(1, n + 1) if n % k == 0)
        q = f"How many positive divisors does {n} have?"
        steps = [f"Counting k with {n} mod k = 0 gives {nd} divisors."]
        gold, args = nd, [n]
    elif kind == "lastdigits":
        a, e = rng.randint(2, 99), rng.randint(5, 60 + 40 * lvl)
        v = pow(a, e, 100)
        q = f"What are the last two digits of {a}^{e}? Give the number formed by them (0 to 99)."
        steps = [f"Compute {a}^{e} mod 100 by repeated squaring: result {v}."]
        gold, args = v, [a, e]
    elif kind == "lcm3":
        a, b, c = rng.randint(2, 30), rng.randint(2, 30), rng.randint(2, 30)
        l1 = a * b // math.gcd(a, b)
        l2 = l1 * c // math.gcd(l1, c)
        q = f"What is the least common multiple of {a}, {b} and {c}?"
        steps = [f"lcm({a}, {b}) = {a} × {b} / {math.gcd(a, b)} = {l1}.", f"lcm({l1}, {c}) = {l1} × {c} / {math.gcd(l1, c)} = {l2}."]
        gold, args = l2, [a, b, c]
    else:
        n = rng.randint(6, 500 * lvl)
        while n in EVAL_RESERVED_SIGMA:          # never emit an eval item's exact number (reasoning_bench sum_divisors)
            n += 1
        s = sum(k for k in range(1, n + 1) if n % k == 0)
        q = f"Compute sigma({n}): add up every positive integer that divides {n} exactly."
        steps = [f"Divisors of {n} summed: {s}."]
        gold, args = s, [n]
    return {"task": "number_theory", "template": f"math.nt.{kind}", "prompt": q,
            "response": "\n".join(steps) + "\n" + boxed("Final answer", str(gold)),
            "spec": {"gold": str(gold), "nt": {"kind": kind, "args": args}, "step_check": True}, "difficulty": lvl + 1}
