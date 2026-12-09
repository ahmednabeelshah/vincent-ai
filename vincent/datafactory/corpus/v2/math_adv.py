"""Advanced math generators: number theory by computation, combinatorics, exact linear algebra, calculus, probability.

Gold answers are computed with the *clever* method (CRT construction, DP / automata, inclusion-exclusion, Fraction
Gaussian elimination, power rule / forward-mode AD, convolution); :mod:`.oracles` re-derives each by brute force or
sympy. ``structure`` is the coarse problem shape used for the diversity cap (task + size class + sub-variant).
"""
from __future__ import annotations

import functools
import math
import random
from fractions import Fraction
from itertools import product
from typing import Any, Dict, List

from .common import distract, fr, math_view, person, pick


# ======================================================================== number theory
def _crt(rs, ms):
    x, m = 0, 1
    for r, mi in zip(rs, ms):
        # solve x + m*t = r (mod mi)
        t = ((r - x) * pow(m, -1, mi)) % mi
        x, m = x + m * t, m * mi
    return x % m, m


def _divisors(n):
    out = []
    for d in range(1, int(math.isqrt(n)) + 1):
        if n % d == 0:
            out += [d, n // d]
    return sorted(set(out))


def _phi(n):
    r, m, p = n, n, 2
    while p * p <= m:
        if m % p == 0:
            while m % p == 0:
                m //= p
            r -= r // p
        p += 1
    if m > 1:
        r -= r // m
    return r


@functools.lru_cache(maxsize=8)
def _primes(n):
    s = bytearray([1]) * (n + 1)
    s[:2] = b"\x00\x00"
    for i in range(2, int(n ** 0.5) + 1):
        if s[i]:
            s[i * i::i] = bytearray(len(s[i * i::i]))
    return s


def number_theory(rng: random.Random, lvl: int, variant: str) -> Dict[str, Any]:
    task = pick(rng, ["crt", "order", "coprime_count", "divisor_sum", "counterexample", "last_digits"])
    tid = rng.randrange(2)
    if task == "crt":
        k = 2 + min(2, lvl // 2)
        pool = [3, 4, 5, 7, 9, 11, 13, 16, 17, 19, 23][: 5 + 2 * lvl]
        while True:
            ms = sorted(rng.sample(pool, k))
            if all(math.gcd(a, b) == 1 for i, a in enumerate(ms) for b in ms[i + 1:]):
                break
        rs = [rng.randrange(m) for m in ms]
        x, M = _crt(rs, ms)
        if x == 0:
            x = M
        conds = ", ".join(f"x ≡ {r} (mod {m})" for r, m in zip(rs, ms))
        prompt = [f"Find the smallest positive integer x such that {conds}.",
                  f"An integer x leaves remainder {', '.join(f'{r} when divided by {m}' for r, m in zip(rs, ms))}. What is the least positive such x?"][tid]
        steps = [f"The moduli {ms} are pairwise coprime, so by the Chinese remainder theorem there is a unique solution modulo {M}.",
                 f"Combining the congruences one at a time gives x ≡ {x % M} (mod {M})."]
        return math_view(f"nt.crt.t{tid}", f"crt:k{k}", prompt, steps, Fraction(x), math.log2(M), "log2(search size)",
                         {"fn": "crt_brute", "args": [rs, ms]})
    if task == "order":
        n = rng.choice([p for p in range(7, 40 + 30 * lvl) if _primes(200)[p] or rng.random() < 0.3])
        a = rng.choice([a for a in range(2, n) if math.gcd(a, n) == 1])
        ph = _phi(n)
        order = min(d for d in _divisors(ph) if pow(a, d, n) == 1)
        prompt = [f"What is the multiplicative order of {a} modulo {n}, i.e. the least k ≥ 1 with {a}^k ≡ 1 (mod {n})?",
                  f"Find the smallest positive integer k such that {n} divides {a}^k - 1."][tid]
        steps = [f"φ({n}) = {ph}, so the order divides {ph}; its divisors are {_divisors(ph)}.",
                 f"Testing them in increasing order, the first d with {a}^d ≡ 1 (mod {n}) is {order}."]
        return math_view(f"nt.order.t{tid}", f"order:{'prime' if _primes(400)[n] else 'composite'}", prompt, steps,
                         Fraction(order), math.log2(n), "log2(search size)", {"fn": "order_brute", "args": [a, n]})
    if task == "coprime_count":
        ps = sorted(rng.sample([2, 3, 5, 7, 11, 13], 2 + min(2, lvl // 2)))
        M = math.prod(ps) * rng.choice([1, ps[0]])
        N = rng.randint(50, 200 * (lvl + 1))
        tot = 0
        for r in range(len(ps) + 1):
            for sub in __import__("itertools").combinations(ps, r):
                tot += (-1) ** r * (N // math.prod(sub))
        prompt = [f"How many integers n with 1 ≤ n ≤ {N} satisfy gcd(n, {M}) = 1?",
                  f"Count the integers from 1 to {N} inclusive that share no prime factor with {M}."][tid]
        steps = [f"The prime factors of {M} are {ps}.",
                 f"By inclusion-exclusion over these primes, the count is {tot}."]
        return math_view(f"nt.coprime.t{tid}", f"coprime:p{len(ps)}", prompt, steps, Fraction(tot), math.log2(N),
                         "log2(search size)", {"fn": "coprime_brute", "args": [N, M]})
    if task == "divisor_sum":
        N = rng.randint(20, 150 * (lvl + 1))
        kind = pick(rng, ["count", "sigma"])
        if kind == "count":
            tot = sum(N // d for d in range(1, N + 1))
            prompt = f"Let d(k) be the number of positive divisors of k. Compute d(1) + d(2) + ... + d({N})."
            steps = [f"Each d ≤ {N} divides exactly ⌊{N}/d⌋ numbers in range, so the sum is Σ ⌊{N}/d⌋ = {tot}."]
        else:
            tot = sum(d * (N // d) for d in range(1, N + 1))
            prompt = f"Let σ(k) be the sum of the positive divisors of k. Compute σ(1) + σ(2) + ... + σ({N})."
            steps = [f"Each d ≤ {N} contributes d once for each of its ⌊{N}/d⌋ multiples, so the sum is Σ d·⌊{N}/d⌋ = {tot}."]
        return math_view(f"nt.divsum.{kind}", f"divsum:{kind}", prompt, steps, Fraction(tot), math.log2(N),
                         "log2(search size)", {"fn": "divsum_brute", "args": [N, kind]})
    if task == "counterexample":
        N = 30 + 30 * lvl
        sieve = _primes(200000)
        while True:
            a, b, c = rng.choice([1, 1, 2]), rng.randint(-5, 9), rng.choice([p for p in range(3, 200) if sieve[p]])
            vals = [a * n * n + b * n + c for n in range(1, N + 1)]
            bad = [n for n, v in zip(range(1, N + 1), vals) if v < 2 or not sieve[v]]
            if bad and bad[0] >= 2 + lvl:
                break
        ans = bad[0]
        poly = f"{a if a > 1 else ''}n² {'+' if b >= 0 else '-'} {abs(b)}n + {c}"
        prompt = [f"Someone claims that f(n) = {poly} is prime for every integer n from 1 to {N}. Find the smallest n in that range for which f(n) is NOT prime.",
                  f"Check the claim 'f(n) = {poly} is prime for all 1 ≤ n ≤ {N}' by computation and report the smallest counterexample n."][tid]
        steps = [f"f({n}) = {a * n * n + b * n + c} is prime." for n in range(1, ans)][-3:] + \
                [f"f({ans}) = {vals[ans - 1]}, which is not prime, so the smallest counterexample is n = {ans}."]
        return math_view(f"nt.counterex.t{tid}", f"counterex:a{a}", prompt, steps, Fraction(ans), math.log2(ans + 1),
                         "log2(search size)", {"fn": "counterexample_brute", "args": [a, b, c, N]})
    # last_digits
    a, e = rng.randint(2, 99), rng.randint(10 ** (2 + lvl), 10 ** (3 + lvl))
    m = pick(rng, [100, 1000, 7, 11, 13, 1001])
    ans = pow(a, e, m)
    prompt = (f"What are the last {len(str(m)) - 1} digits of {a}^{e}? Give them as an integer (drop leading zeros)."
              if m in (100, 1000) else f"What is the remainder when {a}^{e} is divided by {m}?")
    steps = [f"Using repeated squaring modulo {m}, {a}^{e} ≡ {ans} (mod {m})."]
    return math_view(f"nt.powmod.{'digits' if m in (100, 1000) else 'rem'}", f"powmod:m{m}", prompt, steps,
                     Fraction(ans), math.log2(e), "log2(exponent)", {"fn": "powmod_cycle", "args": [a, e, m]})


# ======================================================================== combinatorics
def _avoid_count(n, q, pat):
    """Strings of length n over q letters avoiding contiguous ``pat`` (KMP automaton DP)."""
    k = len(pat)
    fail = [0] * k
    j = 0
    for i in range(1, k):
        while j and pat[i] != pat[j]:
            j = fail[j - 1]
        if pat[i] == pat[j]:
            j += 1
        fail[i] = j
    def step(s, ch):
        while s and pat[s] != ch:
            s = fail[s - 1]
        return s + 1 if pat[s] == ch else 0
    dp = [1] + [0] * (k - 1)
    for _ in range(n):
        nd = [0] * k
        for s, c in enumerate(dp):
            if c:
                for ch in range(q):
                    t = step(s, ch)
                    if t < k:
                        nd[t] += c
        dp = nd
    return sum(dp)


def combinatorics(rng: random.Random, lvl: int, variant: str) -> Dict[str, Any]:
    task = pick(rng, ["avoid", "rook", "lattice", "subset_mod", "compositions"])
    tid = rng.randrange(2)
    letters = "abcd"
    if task == "avoid":
        q = rng.choice([2, 3])
        n = rng.randint(4, 6 + lvl if q == 2 else 4 + lvl)
        pat = [rng.randrange(q) for _ in range(rng.randint(2, 3))]
        ans = _avoid_count(n, q, pat)
        ps = "".join(letters[c] for c in pat)
        prompt = [f"How many strings of length {n} over the alphabet {{{', '.join(letters[:q])}}} do NOT contain '{ps}' as a contiguous substring?",
                  f"Count the words of length {n} using letters from {{{', '.join(letters[:q])}}} (repetition allowed) in which the block '{ps}' never appears."][tid]
        steps = [f"Track the longest suffix that is a prefix of '{ps}' (a KMP automaton with {len(pat)} live states).",
                 f"Running the transfer over {n} letters and summing the live states gives {ans}."]
        return math_view(f"comb.avoid.t{tid}", f"avoid:q{q}:L{len(pat)}:{'self' if len(set(pat)) == 1 else 'mixed'}", prompt, steps,
                         Fraction(ans), q ** n, "brute-force strings", {"fn": "avoid_brute", "args": [n, q, pat]})
    if task == "rook":
        n = rng.randint(4, 5 + min(2, lvl))
        forb = sorted({(i, rng.randrange(n)) for i in rng.sample(range(n), rng.randint(2, n))})
        # inclusion-exclusion over sets of non-attacking forbidden cells
        cells = list(forb)
        r = [0] * (n + 1)
        for mask in range(1 << len(cells)):
            sub = [cells[i] for i in range(len(cells)) if mask >> i & 1]
            if len({a for a, _ in sub}) == len(sub) and len({b for _, b in sub}) == len(sub):
                r[len(sub)] += 1
        ans = sum((-1) ** k * r[k] * math.factorial(n - k) for k in range(n + 1))
        desc = "; ".join(f"item {i + 1} may not go to slot {j + 1}" for i, j in forb)
        prompt = [f"In how many ways can items 1..{n} be placed into slots 1..{n}, one item per slot, if {desc}?",
                  f"Count the permutations p of {{1, ..., {n}}} such that none of the following holds: " +
                  ", ".join(f"p({i + 1}) = {j + 1}" for i, j in forb) + "."][tid]
        steps = [f"Rook numbers of the forbidden board: {r[:len(forb) + 1]}.",
                 f"Inclusion-exclusion: Σ (-1)^k r_k ({n}-k)! = {ans}."]
        return math_view(f"comb.rook.t{tid}", f"rook:n{n}:f{len(forb)}", prompt, steps, Fraction(ans),
                         math.factorial(n), "brute-force permutations", {"fn": "rook_brute", "args": [n, forb]})
    if task == "lattice":
        a, b = rng.randint(3, 5 + lvl), rng.randint(3, 4 + lvl)
        nb = rng.randint(1, 1 + lvl)
        blocked = sorted({(rng.randint(0, a), rng.randint(0, b)) for _ in range(nb)} - {(0, 0), (a, b)})
        dp = {}
        for x in range(a + 1):
            for y in range(b + 1):
                dp[(x, y)] = 0 if (x, y) in blocked else (1 if (x, y) == (0, 0) else dp.get((x - 1, y), 0) + dp.get((x, y - 1), 0))
        ans = dp[(a, b)]
        bl = ", ".join(f"({x}, {y})" for x, y in blocked) or "none"
        prompt = [f"A walker goes from (0, 0) to ({a}, {b}) using unit steps right (+1, 0) or up (0, +1). The points {bl} are blocked. How many paths avoid all blocked points?",
                  f"Count monotone lattice paths from the origin to ({a}, {b}) (steps R and U only) that never visit any of: {bl}."][tid]
        steps = [f"Let N(x, y) be the number of valid paths to (x, y); N = 0 on blocked points and N(x, y) = N(x-1, y) + N(x, y-1).",
                 f"Filling the table gives N({a}, {b}) = {ans}."]
        return math_view(f"comb.lattice.t{tid}", f"lattice:blocked{len(blocked)}", prompt, steps, Fraction(ans),
                         math.comb(a + b, a), "brute-force paths", {"fn": "lattice_brute", "args": [a, b, blocked]})
    if task == "subset_mod":
        n = rng.randint(6, 9 + lvl)
        k = rng.randint(2, min(5, n - 2))
        m = rng.randint(3, 7)
        dp = [[0] * m for _ in range(k + 1)]
        dp[0][0] = 1
        for v in range(1, n + 1):
            for j in range(k, 0, -1):
                for r in range(m):
                    dp[j][(r + v) % m] += dp[j - 1][r]
        ans = dp[k][0]
        prompt = [f"How many {k}-element subsets of {{1, 2, ..., {n}}} have a sum divisible by {m}?",
                  f"Choose {k} distinct numbers from 1 to {n}. In how many ways can this be done so that their total is a multiple of {m}?"][tid]
        steps = [f"DP over the numbers 1..{n}, tracking (subset size, sum mod {m}).", f"The count for size {k} and residue 0 is {ans}."]
        return math_view(f"comb.subsetmod.t{tid}", f"subsetmod:k{k}:m{m}", prompt, steps, Fraction(ans),
                         math.comb(n, k), "brute-force subsets", {"fn": "subset_mod_brute", "args": [n, k, m]})
    k = rng.randint(3, 4 + min(1, lvl // 2))
    lo, hi = rng.randint(0, 2), rng.randint(4, 6 + lvl)
    n = rng.randint(k * lo + 2, k * hi - 2)
    # inclusion-exclusion on the upper bound after shifting by lo
    s, w = n - k * lo, hi - lo + 1
    ans = sum((-1) ** j * math.comb(k, j) * math.comb(s - j * w + k - 1, k - 1) for j in range(k + 1) if s - j * w >= 0)
    prompt = [f"In how many ways can {n} be written as an ordered sum x1 + ... + x{k} with every xi an integer between {lo} and {hi} inclusive?",
              f"{person(rng)} distributes {n} identical coins to {k} labelled boxes so that every box gets at least {lo} and at most {hi} coins. How many distributions are possible?"][tid]
    steps = [f"Shift by {lo}: count solutions of y1 + ... + y{k} = {s} with 0 ≤ yi ≤ {w - 1}.",
             f"Inclusion-exclusion over boxes exceeding the cap: Σ (-1)^j C({k}, j) C({s} - {w}j + {k - 1}, {k - 1}) = {ans}."]
    return math_view(f"comb.compositions.t{tid}", f"compositions:k{k}", prompt, steps, Fraction(ans),
                     (hi - lo + 1) ** k, "brute-force tuples", {"fn": "compositions_brute", "args": [n, k, lo, hi]})


# ======================================================================== linear algebra (exact)
def _det(M):
    A = [[Fraction(x) for x in r] for r in M]
    n, d = len(A), Fraction(1)
    for c in range(n):
        p = next((r for r in range(c, n) if A[r][c] != 0), None)
        if p is None:
            return Fraction(0)
        if p != c:
            A[c], A[p] = A[p], A[c]
            d = -d
        d *= A[c][c]
        for r in range(c + 1, n):
            f = A[r][c] / A[c][c]
            A[r] = [a - f * b for a, b in zip(A[r], A[c])]
    return d


def _solve(M, b):
    n = len(M)
    A = [[Fraction(x) for x in r] + [Fraction(y)] for r, y in zip(M, b)]
    for c in range(n):
        p = next(r for r in range(c, n) if A[r][c] != 0)
        A[c], A[p] = A[p], A[c]
        A[c] = [x / A[c][c] for x in A[c]]
        for r in range(n):
            if r != c and A[r][c] != 0:
                f = A[r][c]
                A[r] = [a - f * bb for a, bb in zip(A[r], A[c])]
    return [A[r][n] for r in range(n)]


def _mat(rng, n, lo=-5, hi=6):
    return [[rng.randint(lo, hi) for _ in range(n)] for _ in range(n)]


def _mstr(M):
    return "[" + "; ".join(" ".join(str(x) for x in r) for r in M) + "]"


def _matmul(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(len(B))) for j in range(len(B[0]))] for i in range(len(A))]


def linear_algebra(rng: random.Random, lvl: int, variant: str) -> Dict[str, Any]:
    task = pick(rng, ["det", "solve", "inverse_entry", "trace_power", "rank"])
    n = 2 + min(3, lvl // 2 + rng.randint(0, 1))
    tid = rng.randrange(2)
    note = " (rows separated by ';')"
    if task == "det":
        M = _mat(rng, n)
        d = _det(M)
        prompt = [f"Compute the determinant of the {n}×{n} matrix {_mstr(M)}{note}.", f"Let A = {_mstr(M)}{note}. Find det(A)."][tid]
        steps = [f"Gaussian elimination with exact fractions (tracking row swaps) gives det = {fr(d)}."]
        return math_view(f"la.det.t{tid}", f"det:n{n}", prompt, steps, d, n ** 3, "elimination ops",
                         {"fn": "sympy_det", "args": [M]})
    if task == "solve":
        while True:
            M = _mat(rng, n)
            if _det(M) != 0:
                break
        b = [rng.randint(-9, 9) for _ in range(n)]
        x = _solve(M, b)
        k = rng.randrange(n)
        names = "xyzwv"[:n]
        eqs = "; ".join(" + ".join(f"{M[i][j]}{names[j]}" for j in range(n)) + f" = {b[i]}" for i in range(n))
        prompt = f"Solve the linear system {eqs}. What is the value of {names[k]}? (Give an exact fraction if needed.)"
        steps = [f"The coefficient determinant is {fr(_det(M))} ≠ 0, so the solution is unique.",
                 "Gauss-Jordan elimination gives " + ", ".join(f"{names[j]} = {fr(x[j])}" for j in range(n)) + "."]
        return math_view("la.solve", f"solve:n{n}:{'int' if x[k].denominator == 1 else 'frac'}", prompt, steps, x[k],
                         n ** 3, "elimination ops", {"fn": "sympy_solve", "args": [M, b, k]})
    if task == "inverse_entry":
        while True:
            M = _mat(rng, n)
            if _det(M) != 0:
                break
        i, j = rng.randrange(n), rng.randrange(n)
        e = [Fraction(int(r == j)) for r in range(n)]
        col = _solve(M, e)
        val = col[i]
        prompt = f"Let A = {_mstr(M)}{note}. Find the entry in row {i + 1}, column {j + 1} of A⁻¹ (exact fraction)."
        steps = [f"Column {j + 1} of A⁻¹ solves A·c = e{j + 1}; elimination gives c = [{', '.join(fr(v) for v in col)}].",
                 f"Its entry {i + 1} is {fr(val)}."]
        return math_view("la.inverse", f"inverse:n{n}", prompt, steps, val, n ** 3, "elimination ops",
                         {"fn": "sympy_inverse", "args": [M, i, j]})
    if task == "trace_power":
        M = _mat(rng, n, -3, 4)
        p = rng.randint(2, 3 + lvl)
        P = M
        for _ in range(p - 1):
            P = _matmul(P, M)
        tr = sum(P[i][i] for i in range(n))
        prompt = f"Let A = {_mstr(M)}{note}. Compute the trace of A^{p}."
        steps = [f"Multiplying out, A^{p} has diagonal {[P[i][i] for i in range(n)]}, so tr(A^{p}) = {tr}."]
        return math_view("la.tracepow", f"tracepow:n{n}", prompt, steps, Fraction(tr), p * n ** 3, "multiplication ops",
                         {"fn": "sympy_trace_pow", "args": [M, p]})
    # rank: build low-rank from products
    r = rng.randint(1, n)
    U = [[rng.randint(-3, 3) for _ in range(r)] for _ in range(n + 1)]
    V = [[rng.randint(-3, 3) for _ in range(n)] for _ in range(r)]
    M = _matmul(U, V)
    A = [[Fraction(x) for x in row] for row in M]
    rank, rows = 0, len(A)
    for c in range(n):
        p = next((i for i in range(rank, rows) if A[i][c] != 0), None)
        if p is None:
            continue
        A[rank], A[p] = A[p], A[rank]
        for i in range(rows):
            if i != rank and A[i][c] != 0:
                f = A[i][c] / A[rank][c]
                A[i] = [a - f * b for a, b in zip(A[i], A[rank])]
        rank += 1
    prompt = f"What is the rank of the {n + 1}×{n} matrix {_mstr(M)}{note}?"
    steps = [f"Row reduction leaves {rank} non-zero rows, so the rank is {rank}."]
    return math_view("la.rank", f"rank:n{n}", prompt, steps, Fraction(rank), n ** 3, "elimination ops",
                     {"fn": "sympy_rank", "args": [M]})


# ======================================================================== calculus
def _poly_str(c):  # c[i] = coeff of x^i
    terms = []
    for i in range(len(c) - 1, -1, -1):
        a = c[i]
        if a == 0:
            continue
        mono = "" if i == 0 else ("x" if i == 1 else f"x^{i}")
        coef = fr(a) if (abs(a) != 1 or i == 0) else ("-" if a < 0 else "")
        terms.append(f"{coef}{'*' if coef not in ('', '-') and mono else ''}{mono}")
    return " + ".join(terms).replace("+ -", "- ") or "0"


class _Dual:
    __slots__ = ("a", "b")

    def __init__(self, a, b=0):
        self.a, self.b = Fraction(a), Fraction(b)

    def __add__(self, o):
        o = o if isinstance(o, _Dual) else _Dual(o)
        return _Dual(self.a + o.a, self.b + o.b)
    __radd__ = __add__

    def __mul__(self, o):
        o = o if isinstance(o, _Dual) else _Dual(o)
        return _Dual(self.a * o.a, self.a * o.b + self.b * o.a)
    __rmul__ = __mul__

    def __truediv__(self, o):
        o = o if isinstance(o, _Dual) else _Dual(o)
        return _Dual(self.a / o.a, (self.b * o.a - self.a * o.b) / (o.a * o.a))

    def __pow__(self, k):
        r = _Dual(1)
        for _ in range(k):
            r = r * self
        return r


def _peval(c, x):
    r = _Dual(0) if isinstance(x, _Dual) else Fraction(0)
    for a in reversed(c):
        r = r * x + a
    return r


def calculus(rng: random.Random, lvl: int, variant: str) -> Dict[str, Any]:
    task = pick(rng, ["integral", "derivative", "limit", "series"])
    tid = rng.randrange(2)
    if task == "integral":
        deg = rng.randint(2, 3 + lvl)
        c = [Fraction(rng.randint(-6, 6)) for _ in range(deg + 1)]
        c[-1] = c[-1] or Fraction(1)
        a, b = sorted(rng.sample(range(-3, 5), 2))
        anti = [Fraction(0)] + [c[i] / (i + 1) for i in range(len(c))]
        val = _peval(anti, Fraction(b)) - _peval(anti, Fraction(a))
        p = _poly_str(c)
        prompt = [f"Evaluate the definite integral ∫ from {a} to {b} of ({p}) dx exactly.",
                  f"Compute the exact area-with-sign under f(x) = {p} between x = {a} and x = {b}."][tid]
        steps = [f"An antiderivative is F(x) = {_poly_str(anti)}.", f"F({b}) - F({a}) = {fr(val)}."]
        return math_view(f"calc.integral.t{tid}", f"integral:deg{deg}:{'pos' if a >= 0 else 'span0'}", prompt, steps, val, deg, "polynomial degree",
                         {"fn": "sympy_integral", "args": [[fr(x) for x in c], a, b]})
    if task == "derivative":
        form = pick(rng, ["product", "quotient", "power"])
        p = [Fraction(rng.randint(-4, 4)) for _ in range(rng.randint(2, 3))]
        q = [Fraction(rng.randint(-4, 4)) for _ in range(rng.randint(2, 3))]
        p[-1] = p[-1] or Fraction(1)
        q[-1] = q[-1] or Fraction(2)
        x0 = Fraction(rng.randint(-3, 3))
        if form == "quotient" and _peval(q, x0) == 0:
            q[0] += 1
            if _peval(q, x0) == 0:
                q[0] += 1
        k = rng.randint(2, 3 + lvl // 2)
        X = _Dual(x0, 1)
        if form == "product":
            expr, d = f"({_poly_str(p)}) * ({_poly_str(q)})", _peval(p, X) * _peval(q, X)
        elif form == "quotient":
            expr, d = f"({_poly_str(p)}) / ({_poly_str(q)})", _peval(p, X) / _peval(q, X)
        else:
            expr, d = f"({_poly_str(p)})^{k} * ({_poly_str(q)})", (_peval(p, X) ** k) * _peval(q, X)
        prompt = [f"Let f(x) = {expr}. Compute f'({fr(x0)}) exactly.",
                  f"Find the derivative of f(x) = {expr} evaluated at x = {fr(x0)}."][tid]
        steps = [f"Apply the {form} rule{' with the chain rule' if form == 'power' else ''} and evaluate at x = {fr(x0)}.",
                 f"f'({fr(x0)}) = {fr(d.b)}."]
        return math_view(f"calc.deriv.t{tid}", f"deriv:{form}:p{len(p)}q{len(q)}", prompt, steps, d.b, len(expr), "expression length",
                         {"fn": "sympy_derivative", "args": [expr, fr(x0)]})
    if task == "limit":
        a = Fraction(rng.randint(-3, 3))
        m = rng.randint(1, 1 + min(2, lvl // 2))
        p = [Fraction(rng.randint(-3, 3)) for _ in range(rng.randint(1, 3))]
        q = [Fraction(rng.randint(-3, 3)) for _ in range(rng.randint(1, 3))]
        p[-1] = p[-1] or Fraction(1)
        q[-1] = q[-1] or Fraction(1)
        if _peval(q, a) == 0:
            q[0] += 1
            if _peval(q, a) == 0:
                q[0] += 1
        lin = [-a, Fraction(1)]          # (x - a)
        def mul(u, v):
            out = [Fraction(0)] * (len(u) + len(v) - 1)
            for i, x in enumerate(u):
                for j, y in enumerate(v):
                    out[i + j] += x * y
            return out
        P, Q = p, q
        for _ in range(m):
            P, Q = mul(P, lin), mul(Q, lin)
        val = _peval(p, a) / _peval(q, a)
        prompt = [f"Compute the limit as x → {fr(a)} of ({_poly_str(P)}) / ({_poly_str(Q)}).",
                  f"Evaluate lim_(x→{fr(a)}) [{_poly_str(P)}] / [{_poly_str(Q)}] exactly."][tid]
        steps = [f"Both numerator and denominator vanish at x = {fr(a)}; each has the factor (x - {fr(a)})^{m}.",
                 f"After cancelling, the limit is {_poly_str(p)} over {_poly_str(q)} at x = {fr(a)}, i.e. {fr(val)}."]
        return math_view(f"calc.limit.t{tid}", f"limit:m{m}:p{len(p)}q{len(q)}", prompt, steps, val, m * (len(P) + len(Q)), "cancellation work",
                         {"fn": "sympy_limit", "args": [[fr(x) for x in P], [fr(x) for x in Q], fr(a)]})
    # series: coefficient of x^k in 1/(1 - a x - b x^2)
    A, Bc = rng.randint(-3, 4), rng.randint(-3, 3)
    k = rng.randint(4, 8 + 2 * lvl)
    seq = [1, A]
    for i in range(2, k + 1):
        seq.append(A * seq[-1] + Bc * seq[-2])
    den = _poly_str([Fraction(1), Fraction(-A), Fraction(-Bc)])
    prompt = f"Find the coefficient of x^{k} in the Maclaurin series of 1 / ({den})."
    steps = [f"If 1/({den}) = Σ c_n x^n then c_0 = 1, c_1 = {A} and c_n = {A}·c_(n-1) + {Bc}·c_(n-2).",
             f"Iterating, c_{k} = {seq[k]}."]
    return math_view("calc.series", f"series:{(A > 0) - (A < 0)}{(Bc > 0) - (Bc < 0)}", prompt, steps, Fraction(seq[k]), k, "series order",
                     {"fn": "sympy_series", "args": [A, Bc, k]})


# ======================================================================== probability
def probability(rng: random.Random, lvl: int, variant: str) -> Dict[str, Any]:
    task = pick(rng, ["dice_sum", "urn", "expected_max", "ruin", "bayes"])
    tid = rng.randrange(2)
    if task == "dice_sum":
        k, s = rng.randint(2, 3 + min(2, lvl // 2)), rng.choice([4, 6, 8])
        while s ** k > 40000:
            k -= 1
        rel = pick(rng, ["==", ">="])
        t = rng.randint(k + 1, k * s - 1)
        dist = {0: 1}
        for _ in range(k):
            nd: Dict[int, int] = {}
            for v, c in dist.items():
                for f in range(1, s + 1):
                    nd[v + f] = nd.get(v + f, 0) + c
            dist = nd
        hit = sum(c for v, c in dist.items() if (v == t if rel == "==" else v >= t))
        p = Fraction(hit, s ** k)
        word = "exactly" if rel == "==" else "at least"
        prompt = [f"{k} fair {s}-sided dice (faces 1..{s}) are rolled. What is the probability that the total is {word} {t}?",
                  f"Roll {k} fair dice, each numbered 1 to {s}. Find P(sum {'=' if rel == '==' else '≥'} {t}) as a reduced fraction."][tid]
        steps = [f"Convolving the single-die distribution {k} times gives {hit} favourable outcomes out of {s ** k}.", f"P = {fr(p)}."]
        return math_view(f"prob.dice.t{tid}", f"dice:{rel}:k{k}", prompt, steps, p, s ** k, "outcomes",
                         {"fn": "dice_brute", "args": [k, s, t, rel]})
    if task == "urn":
        R, Bl = rng.randint(2, 5 + lvl), rng.randint(2, 5 + lvl)
        d = rng.randint(2, min(5, R + Bl - 1))
        j = rng.randint(max(0, d - Bl), min(d, R))
        p = Fraction(math.comb(R, j) * math.comb(Bl, d - j), math.comb(R + Bl, d))
        prompt = [f"An urn holds {R} red and {Bl} blue balls. {d} balls are drawn without replacement. What is the probability that exactly {j} are red?",
                  f"From a bag with {R} red and {Bl} blue marbles, {person(rng)} takes {d} at random (no replacement). Find the probability of getting exactly {j} red marbles."][tid]
        steps = [f"Hypergeometric: C({R},{j})·C({Bl},{d - j}) / C({R + Bl},{d}) = {fr(p)}."]
        return math_view(f"prob.urn.t{tid}", f"urn:d{d}", prompt, steps, p, math.comb(R + Bl, d), "outcomes",
                         {"fn": "urn_brute", "args": [R, Bl, d, j]})
    if task == "expected_max":
        k, s = rng.randint(2, 3 + min(1, lvl // 2)), rng.choice([4, 6, 8])
        fn = pick(rng, ["max", "min"])
        if fn == "max":
            e = sum(1 - Fraction((m - 1) ** k, s ** k) for m in range(1, s + 1))
        else:
            e = sum(Fraction((s - m + 1) ** k, s ** k) for m in range(1, s + 1))
        prompt = f"{k} fair {s}-sided dice are rolled. What is the expected value of the {'largest' if fn == 'max' else 'smallest'} face shown?"
        steps = [f"E[{fn}] = Σ_m P({fn} ≥ m) over m = 1..{s}.", f"This sums to {fr(e)}."]
        return math_view(f"prob.expect.{fn}", f"expect:{fn}:k{k}", prompt, steps, e, s ** k, "outcomes",
                         {"fn": "expect_brute", "args": [k, s, fn]})
    if task == "ruin":
        N = rng.randint(3, 5 + lvl)
        i = rng.randint(1, N - 1)
        pn, pd = rng.choice([(1, 2), (1, 3), (2, 3), (2, 5), (3, 5), (3, 4)])
        p = Fraction(pn, pd)
        q = 1 - p
        if p == q:
            ans = Fraction(i, N)
        else:
            r = q / p
            ans = (1 - r ** i) / (1 - r ** N)
        prompt = [f"A gambler starts with {i} coins and bets 1 coin per round, winning a round with probability {fr(p)}. "
                  f"Play stops at 0 coins or {N} coins. What is the probability of reaching {N}?",
                  f"A token on positions 0..{N} starts at {i} and moves +1 with probability {fr(p)}, otherwise -1; 0 and {N} are absorbing. "
                  f"Find the probability it is absorbed at {N}."][tid]
        steps = [f"With r = q/p = {fr(q / p)}, P = (1 - r^{i}) / (1 - r^{N}) = {fr(ans)}." if p != q else f"Fair game: P = {i}/{N}."]
        return math_view(f"prob.ruin.t{tid}", f"ruin:{'fair' if p == q else 'biased'}", prompt, steps, ans, N, "states",
                         {"fn": "ruin_linear", "args": [i, N, fr(p)]})
    k, s = 2, 6
    t = rng.randint(6, 10)
    v = rng.randint(1, 6)
    fav = sum(1 for a, b in product(range(1, 7), repeat=2) if a + b >= t and a == v)
    tot = sum(1 for a, b in product(range(1, 7), repeat=2) if a + b >= t)
    p = Fraction(fav, tot)
    prompt = f"Two fair six-sided dice are rolled. Given that their sum is at least {t}, what is the probability that the first die shows {v}?"
    steps = [f"Of the {tot} outcomes with sum ≥ {t}, {fav} have first die {v}.", f"P = {fr(p)}."]
    return math_view("prob.bayes", "bayes:2d6", prompt, steps, p, 36, "outcomes", {"fn": "bayes_brute", "args": [t, v]})


def with_distractor(fn):
    def g(rng, lvl, variant):
        v = fn(rng, lvl, variant)
        if variant == "distractor":
            body = v["prompt"][: -len(" Put the final answer in \\boxed{}.")]
            v["prompt"] = distract(rng, body) + " Put the final answer in \\boxed{}."
        return v
    return g
