"""Multi-step hard problems: an integer-valued advanced-math problem feeds one or two further computations.

``A`` = answer of a stage-1 problem (number theory / combinatorics / exact linear algebra); stage 2 (and, at higher
levels, stage 3) applies a parametrised operation to it (modular power, divisor count, digit sum, coprime count, ...).
The oracle recomputes ``A`` with stage 1's own independent oracle, then applies independently written operations.
``structure`` = stage-1 structure + the operation chain, so new structure comes from genuinely new reasoning chains.
"""
from __future__ import annotations

import math
import random
from fractions import Fraction
from typing import Any, Dict, List, Tuple

from . import math_adv
from .common import BOX, boxed, fr, pick

STAGE1 = (math_adv.number_theory, math_adv.combinatorics, math_adv.linear_algebra)


def _ndiv(n: int) -> int:
    n, cnt, p = abs(n), 1, 2
    while p * p <= n:
        e = 0
        while n % p == 0:
            n //= p
            e += 1
        cnt *= e + 1
        p += 1
    return cnt * (2 if n > 1 else 1)


def _op(rng: random.Random, x: int, sym: str) -> Tuple[str, str, int, List[Any], str]:
    k = pick(rng, ["powmod", "ndiv", "digitsum", "coprime", "tri", "gcd"])
    if k == "powmod":
        e, m = rng.randint(2, 50), rng.choice([7, 11, 13, 17, 19, 23, 97, 101])
        v = pow(x, e, m)
        return k, f"the remainder when {sym}^{e} is divided by {m}", v, [e, m], f"{sym}^{e} mod {m} = {v}"
    if k == "ndiv":
        c = rng.randint(1, 30)
        v = _ndiv(abs(x) + c)
        return k, f"the number of positive divisors of |{sym}| + {c}", v, [c], f"|{sym}| + {c} = {abs(x) + c} has {v} divisors"
    if k == "digitsum":
        c = rng.randint(2, 99)
        v = sum(int(d) for d in str(abs(x) * c))
        return k, f"the sum of the decimal digits of {c}·|{sym}|", v, [c], f"{c}·|{sym}| = {abs(x) * c}, digit sum {v}"
    if k == "coprime":
        c = rng.randint(1, 60)
        m = rng.choice([6, 10, 12, 15, 30])
        n = abs(x) % 200 + c
        v = sum(1 for i in range(1, n + 1) if math.gcd(i, m) == 1)
        return k, f"how many integers from 1 to (|{sym}| mod 200) + {c} are coprime to {m}", v, [c, m], f"N = {n}; {v} of 1..{n} are coprime to {m}"
    if k == "tri":
        m = rng.choice([1000, 997, 101])
        v = (x * (x + 1) // 2) % m
        return k, f"({sym}·({sym} + 1)/2) mod {m}", v, [m], f"{sym}({sym}+1)/2 mod {m} = {v}"
    c = rng.randint(12, 720)
    v = math.gcd(x, c)
    return k, f"gcd({sym}, {c})", v, [c], f"gcd({x}, {c}) = {v}"


def multistep(rng: random.Random, lvl: int, variant: str) -> Dict[str, Any]:
    while True:
        st = pick(rng, STAGE1)(rng, lvl, "base")
        a = Fraction(st["verifier"]["answer"])
        if a.denominator == 1:
            break
    A = int(a)
    p1 = st["prompt"][: -len(BOX)]
    steps1 = st["reference"].rsplit("\nTherefore", 1)[0]
    nst = 1 + (lvl >= 2) + (lvl >= 4 and rng.random() < 0.5)
    ops, lines, x = [], [], A
    syms = ["A", "B", "C", "D"]
    desc = []
    for i in range(nst):
        k, text, v, params, why = _op(rng, x, syms[i])
        ops.append([k, params])
        desc.append(f"Step {i + 2}: let {syms[i + 1]} be {text}.")
        lines.append(why + ".")
        x = v
    tid = rng.randrange(2)
    head = ["Multi-step problem.\nStep 1: ", "Solve in stages.\nStep 1: "][tid]
    prompt = head + p1 + f" Call this answer A.\n" + "\n".join(desc) + f"\nWhat is {syms[nst]}?" + BOX
    reference = boxed([f"Step 1: {steps1}", f"So A = {A}."] + lines, str(x))
    return {"template": f"compose.t{tid}", "structure": f"{st['structure']}>" + ">".join(o[0] for o in ops),
            "prompt": prompt, "reference": reference,
            "verifier": {"kind": "math_exact", "answer": str(x), "answer_kind": "number"},
            "cost": float(st["cost"]) * (nst + 1), "cost_measure": "stage-1 cost x stages",
            "oracle": {"fn": "compose_chain", "args": [st["oracle"], ops]}}
