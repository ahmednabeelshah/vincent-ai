"""Independent oracles for v2 items: brute force, exhaustive enumeration, sympy, or a different algorithm.

This module must NOT import any v2 generator module (``math_adv``, ``algos``, ``science``, ``swe``, ``logic``,
``planning``, ``compose``, ``selfcorrect``) nor ``vincent.datafactory.generators`` -- enforced by a test -- so a bug in
a generator cannot be mirrored here. ``ORACLES[name](*args)`` returns the gold answer in the item's answer format
(a ``Fraction`` for math / science, JSON for logic / planning).
"""
from __future__ import annotations

import itertools
import math
from collections import deque
from fractions import Fraction
from typing import Any, Callable, Dict, List


def F(x) -> Fraction:
    return Fraction(str(x))


# ------------------------------------------------------------------ number theory (brute force)
def crt_brute(rs, ms):
    M = math.prod(ms)
    return next(Fraction(x) for x in range(1, M + 1) if all(x % m == r % m for r, m in zip(rs, ms)))


def order_brute(a, n):
    k, v = 1, a % n
    while v != 1:
        v, k = v * a % n, k + 1
    return Fraction(k)


def coprime_brute(N, M):
    return Fraction(sum(1 for n in range(1, N + 1) if math.gcd(n, M) == 1))


def divsum_brute(N, kind):
    tot = 0
    for k in range(1, N + 1):
        ds = [d for d in range(1, k + 1) if k % d == 0]
        tot += len(ds) if kind == "count" else sum(ds)
    return Fraction(tot)


def _is_prime(v):
    if v < 2:
        return False
    return all(v % d for d in range(2, math.isqrt(v) + 1))


def counterexample_brute(a, b, c, N):
    return next(Fraction(n) for n in range(1, N + 1) if not _is_prime(a * n * n + b * n + c))


def powmod_cycle(a, e, m):
    """a^e mod m via the eventual cycle of the power sequence (no pow())."""
    seen, seq, v = {}, [], 1 % m
    i = 0
    while v not in seen:
        seen[v] = i
        seq.append(v)
        v, i = v * a % m, i + 1
    start, length = seen[v], i - seen[v]
    if e < len(seq):
        return Fraction(seq[e])
    return Fraction(seq[start + (e - start) % length])


# ------------------------------------------------------------------ combinatorics (enumeration)
def avoid_brute(n, q, pat):
    p = tuple(pat)
    L = len(p)
    return Fraction(sum(1 for w in itertools.product(range(q), repeat=n)
                        if not any(w[i:i + L] == p for i in range(n - L + 1))))


def rook_brute(n, forb):
    fb = {(a, b) for a, b in forb}
    return Fraction(sum(1 for perm in itertools.permutations(range(n)) if not any((i, perm[i]) in fb for i in range(n))))


def lattice_brute(a, b, blocked):
    bl = {tuple(x) for x in blocked}
    cnt = 0
    for ups in itertools.combinations(range(a + b), b):
        x = y = 0
        ok = True
        us = set(ups)
        for s in range(a + b):
            if s in us:
                y += 1
            else:
                x += 1
            if (x, y) in bl:
                ok = False
                break
        cnt += ok and (0, 0) not in bl
    return Fraction(cnt)


def subset_mod_brute(n, k, m):
    return Fraction(sum(1 for c in itertools.combinations(range(1, n + 1), k) if sum(c) % m == 0))


def compositions_brute(n, k, lo, hi):
    return Fraction(sum(1 for t in itertools.product(range(lo, hi + 1), repeat=k) if sum(t) == n))


# ------------------------------------------------------------------ linear algebra / calculus (sympy)
def sympy_det(M):
    import sympy
    return F(sympy.Matrix(M).det())


def sympy_solve(M, b, k):
    import sympy
    x = sympy.Matrix(M).LUsolve(sympy.Matrix(b))
    return F(sympy.nsimplify(x[k]))


def sympy_inverse(M, i, j):
    import sympy
    return F(sympy.Matrix(M).inv()[i, j])


def sympy_trace_pow(M, p):
    import sympy
    return F((sympy.Matrix(M) ** p).trace())


def sympy_rank(M):
    import sympy
    return Fraction(sympy.Matrix(M).rank())


def _poly(coeffs):
    import sympy
    x = sympy.Symbol("x")
    return sum(sympy.Rational(c) * x ** i for i, c in enumerate(coeffs)), x


def sympy_integral(coeffs, a, b):
    import sympy
    p, x = _poly(coeffs)
    return F(sympy.integrate(p, (x, a, b)))


def sympy_derivative(expr, x0):
    import sympy
    x = sympy.Symbol("x")
    e = sympy.sympify(expr.replace("^", "**"))
    return F(sympy.diff(e, x).subs(x, sympy.Rational(x0)))


def sympy_limit(P, Q, a):
    import sympy
    p, x = _poly(P)
    q, _ = _poly(Q)
    return F(sympy.limit(p / q, x, sympy.Rational(a)))


def sympy_series(A, B, k):
    import sympy
    x = sympy.Symbol("x")
    s = sympy.series(1 / (1 - A * x - B * x ** 2), x, 0, k + 1).removeO()
    return F(sympy.Poly(s, x).coeff_monomial(x ** k))


# ------------------------------------------------------------------ probability (enumeration / linear system)
def dice_brute(k, s, t, rel):
    hit = tot = 0
    for r in itertools.product(range(1, s + 1), repeat=k):
        tot += 1
        hit += (sum(r) == t) if rel == "==" else (sum(r) >= t)
    return Fraction(hit, tot)


def urn_brute(R, B, d, j):
    balls = ["r"] * R + ["b"] * B
    hit = tot = 0
    for c in itertools.combinations(range(R + B), d):
        tot += 1
        hit += sum(balls[i] == "r" for i in c) == j
    return Fraction(hit, tot)


def expect_brute(k, s, fn):
    tot = Fraction(0)
    for r in itertools.product(range(1, s + 1), repeat=k):
        tot += max(r) if fn == "max" else min(r)
    return tot / s ** k


def ruin_linear(i, N, p):
    """Solve P_j = p P_(j+1) + q P_(j-1), P_0 = 0, P_N = 1 by exact Gaussian elimination."""
    p = Fraction(p)
    q = 1 - p
    n = N - 1
    A = [[Fraction(0)] * (n + 1) for _ in range(n)]
    for r in range(n):
        j = r + 1
        A[r][r] = Fraction(1)
        if j + 1 <= N - 1:
            A[r][r + 1] = -p
        else:
            A[r][n] += p
        if j - 1 >= 1:
            A[r][r - 1] = -q
    for c in range(n):
        piv = next(r for r in range(c, n) if A[r][c] != 0)
        A[c], A[piv] = A[piv], A[c]
        A[c] = [v / A[c][c] for v in A[c]]
        for r in range(n):
            if r != c and A[r][c] != 0:
                f = A[r][c]
                A[r] = [a - f * b for a, b in zip(A[r], A[c])]
    return A[i - 1][n]


def bayes_brute(t, v):
    outs = [(a, b) for a in range(1, 7) for b in range(1, 7) if a + b >= t]
    return Fraction(sum(1 for a, _ in outs if a == v), len(outs))


# ------------------------------------------------------------------ algorithms (exhaustive brute force, small inputs)
def _paths(n, adj, s, t):
    best = None
    stack = [(s, 0, frozenset([s]))]
    while stack:
        u, d, seen = stack.pop()
        if u == t:
            best = d if best is None else min(best, d)
            continue
        for v, w in adj[u]:
            if v not in seen:
                stack.append((v, d + w, seen | {v}))
    return -1 if best is None else best


def _b_shortest_path(tw, n, edges, s, t):
    adj = [[] for _ in range(n)]
    for u, v, w in edges:
        adj[u].append((v, w))
        if tw == "undirected":
            adj[v].append((u, w))
    return _paths(n, adj, s, t)


def _subseqs(a):
    for mask in range(1 << len(a)):
        yield [a[i] for i in range(len(a)) if mask >> i & 1]


def _b_lis(tw, nums):
    ok = (lambda x, y: x < y) if tw == "strict" else (lambda x, y: x <= y)
    return max(len(s) for s in _subseqs(nums) if all(ok(x, y) for x, y in zip(s, s[1:])))


def _b_knapsack(tw, ws, vs, cap):
    if tw == "zero_one":
        best = 0
        for mask in range(1 << len(ws)):
            w = sum(ws[i] for i in range(len(ws)) if mask >> i & 1)
            if w <= cap:
                best = max(best, sum(vs[i] for i in range(len(ws)) if mask >> i & 1))
        return best
    best = 0
    for cnt in itertools.product(*[range(cap // w + 1) for w in ws]):
        if sum(c * w for c, w in zip(cnt, ws)) <= cap:
            best = max(best, sum(c * v for c, v in zip(cnt, vs)))
    return best


def _b_coins(tw, denoms, amount):
    sols = [cnt for cnt in itertools.product(*[range(amount // d + 1) for d in denoms])
            if sum(c * d for c, d in zip(cnt, denoms)) == amount]
    if tw == "num_ways":
        return len(sols)
    return min((sum(c) for c in sols), default=-1)


def _b_intervals(tw, iv):
    def overlap(a, b):
        return (a[0] <= b[1] and b[0] <= a[1]) if tw == "closed" else (a[0] < b[1] and b[0] < a[1])
    for k in range(len(iv), 0, -1):
        for c in itertools.combinations(iv, k):
            if all(not overlap(x, y) for x, y in itertools.combinations(c, 2)):
                return k
    return 0


def _b_islands(tw, grid):
    cells = [(r, c) for r, row in enumerate(grid) for c, ch in enumerate(row) if ch == "1"]
    parent = {x: x for x in cells}
    def find(x):
        while parent[x] != x:
            x = parent[x]
        return x
    for a in cells:
        for b in cells:
            dr, dc = abs(a[0] - b[0]), abs(a[1] - b[1])
            adj = (dr + dc == 1) if tw == "four" else (max(dr, dc) == 1)
            if adj:
                parent[find(a)] = find(b)
    return len({find(x) for x in cells})


def _b_edit(tw, a, b):
    """Exhaustive search (no memo) over edit scripts."""
    def rec(x, y):
        if not x:
            return len(y)
        if not y:
            return len(x)
        opts = [1 + rec(x[1:], y), 1 + rec(x, y[1:])]
        if x[0] == y[0]:
            opts.append(rec(x[1:], y[1:]))
        elif tw == "levenshtein":
            opts.append(1 + rec(x[1:], y[1:]))
        return min(opts)
    return rec(a, b)


def _b_subarray(tw, nums):
    n = len(nums)
    best = None
    for i in range(n):
        for L in range(1, n + 1):
            if tw == "linear" and i + L > n:
                break
            s = sum(nums[(i + k) % n] for k in range(L))
            best = s if best is None else max(best, s)
    return best


def _b_mst(tw, n, edges):
    best = None
    for c in itertools.combinations(edges, n - 1):
        parent = list(range(n))
        def find(x):
            while parent[x] != x:
                x = parent[x]
            return x
        ok = True
        for u, v, _ in c:
            a, b = find(u), find(v)
            if a == b:
                ok = False
                break
            parent[a] = b
        if ok:
            w = sum(e[2] for e in c)
            best = w if best is None else (min(best, w) if tw == "min" else max(best, w))
    return -1 if best is None else best


def _b_jumps(tw, nums):
    n = len(nums)
    if tw == "reachable_count":
        seen, stack = {0}, [0]
        while stack:
            i = stack.pop()
            for j in range(i + 1, min(n, i + nums[i] + 1)):
                if j not in seen:
                    seen.add(j)
                    stack.append(j)
        return len(seen)
    best = None
    stack = [(0, 0)]
    while stack:
        i, k = stack.pop()
        if i == n - 1:
            best = k if best is None else min(best, k)
            continue
        for j in range(i + 1, min(n, i + nums[i] + 1)):
            stack.append((j, k + 1))
    return -1 if best is None else best


def _b_topo(tw, n, edges):
    valid = [list(p) for p in itertools.permutations(range(n))
             if all(p.index(a) < p.index(b) for a, b in edges)]
    return len(valid) if tw == "count" else (min(valid) if valid else [])


def _b_pairs(tw, nums, target):
    return sum(1 for i, j in itertools.combinations(range(len(nums)), 2)
               if (nums[i] + nums[j] == target if tw == "equal" else nums[i] + nums[j] < target))


def _b_common(tw, a, b):
    if tw == "substring":
        return max([L for i in range(len(a)) for L in range(1, len(a) - i + 1) if a[i:i + L] in b] + [0])
    subs_b = {"".join(s) for s in _subseqs(list(b))}
    return max(len(s) for s in ("".join(x) for x in _subseqs(list(a))) if s in subs_b)


def _b_robber(tw, nums):
    n = len(nums)
    best = 0
    for mask in range(1 << n):
        idx = [i for i in range(n) if mask >> i & 1]
        if any(j - i == 1 for i, j in zip(idx, idx[1:])):
            continue
        if tw == "circle" and n > 1 and 0 in idx and n - 1 in idx:
            continue
        best = max(best, sum(nums[i] for i in idx))
    return best


def _b_partition(tw, nums):
    tot = sum(nums)
    diffs = {abs(tot - 2 * sum(nums[i] for i in range(len(nums)) if mask >> i & 1)) for mask in range(1 << len(nums))}
    return min(diffs) if tw == "min_diff" else (0 in diffs)


def _b_rooms(tw, meetings):
    best = 0
    pts = [x for m in meetings for x in m]
    for t in pts:
        if tw == "half_open":
            best = max(best, sum(1 for s, e in meetings if s <= t < e))
        else:
            best = max(best, sum(1 for s, e in meetings if s <= t <= e))
    return best


def algo_brute_all(name, tw, pairs):
    fn = globals()["_b_" + name]
    return all(fn(tw, *args) == exp for args, exp in pairs)


# ------------------------------------------------------------------ science (float SI recomputation from the raw givens)
_UNIT = {"m": 1.0, "cm": 0.01, "km": 1000.0, "g": 1e-3, "mg": 1e-6}
_ATOM = {"H": 1.008 - 0.008, "C": 12.0, "N": 14.0, "O": 16.0, "Na": 23.0, "Mg": 24.0, "S": 32.0, "Cl": 35.5, "Ca": 40.0, "Fe": 56.0}
_RXN = [  # stoichiometry re-entered independently: {species: coefficient}, negative = reactant
    {"H2": -2, "O2": -1, "H2O": 2}, {"N2": -1, "H2": -3, "NH3": 2}, {"CH4": -1, "O2": -2, "CO2": 1, "H2O": 2},
    {"Mg": -2, "O2": -1, "MgO": 2}, {"Fe": -1, "S": -1, "FeS": 1}, {"Na": -2, "Cl2": -1, "NaCl": 2},
    {"Ca": -1, "H2O": -2, "Ca(OH)2": 1, "H2": 1}]
_MOLAR = {"H2": 2, "O2": 32, "H2O": 18, "N2": 28, "NH3": 17, "CH4": 16, "CO2": 44, "Mg": 24, "MgO": 40, "Fe": 56, "S": 32,
          "FeS": 88, "Na": 23, "Cl2": 71, "NaCl": 58.5, "Ca": 40, "Ca(OH)2": 74}


def _sci_value(name, g):
    G = 9.8
    if name == "projectile":
        return (g["vkmh"] / 3.6) * math.sqrt(2 * g["h"] / G) / _UNIT[g["unit"]]
    if name == "incline":
        a = G * g["sin"] - g["mu"] * G * g["cos"]
        return 0.5 * a * g["t"] ** 2
    if name == "circuit":
        R1, R2, R3 = g["R"]
        I = g["V"] / (R1 + 1 / (1 / R2 + 1 / R3))
        return (I * (1 / (1 / R2 + 1 / R3)) / R2) * 1e3 if g["what"] == "i2" else I ** 2 * R1 * 1e3
    if name == "two_stage":
        v = g["a1"] * g["t1"]
        return ((v / 2) * g["t1"] + (v / 2) * (v / g["a2"])) / _UNIT[g["unit"]]
    if name == "skid":
        v = g["vkmh"] / 3.6
        return v ** 2 / (2 * g["mu"] * G)
    if name == "collision":
        (m1, m2), (v1, v2) = g["m"], g["v"]
        vf = (m1 * v1 + m2 * v2) / (m1 + m2)
        return vf if g["what"] == "vf" else 0.5 * m1 * v1 ** 2 + 0.5 * m2 * v2 ** 2 - 0.5 * (m1 + m2) * vf ** 2
    if name == "calorimetry":
        c, L = 4.18, 334.0
        # heat lost by warm water = heat to melt + heat to warm melt water: solve linear in T
        return (g["mw"] * c * g["Tw"] - g["mi"] * L) / (c * (g["mw"] + g["mi"]))
    if name == "limiting":
        rx = _RXN[g["reaction"]]
        reac = [s for s, c in rx.items() if c < 0]
        prod = [s for s, c in rx.items() if c > 0]
        ext = min(gr / _MOLAR[s] / -rx[s] for gr, s in zip(g["grams"], reac))
        p = prod[g["product"]]
        return ext * rx[p] * _MOLAR[p] * 1e-3 / _UNIT[g["unit"]]
    if name == "gas":
        return g["P1"] * g["V1"] / (g["T1"] + 273.15) * (g["T2"] + 273.15) / g["V2"]
    if name == "dilution":
        (V1, V2, V3), (c1, c2) = g["V"], g["c"]
        return (c1 * V1 * 1e-3 + c2 * V2 * 1e-3) / (V3 * 1e-3) * 1e3
    raise KeyError(name)


def sci(name, givens, gold):
    v = _sci_value(name, givens)
    return abs(v - gold) <= 1e-9 * max(1.0, abs(gold))


# ------------------------------------------------------------------ logic (full enumeration)
_V = "pqrstuvwxyz"


def sat_brute(n, clauses):
    models = []
    for bits in itertools.product((False, True), repeat=n):
        if all(any(bits[abs(l) - 1] == (l > 0) for l in c) for c in clauses):
            models.append(bits)
    if not models:
        return "UNSAT"
    if len(models) > 1:
        return {"_ambiguous": len(models)}
    return {_V[i]: b for i, b in enumerate(models[0])}


def _seat_ok(c, perm):
    p = {x: i for i, x in enumerate(perm)}
    k = c[0]
    if k == "pos":
        return p[c[1]] == c[2]
    if k == "notpos":
        return p[c[1]] != c[2]
    if k == "left_of":
        return p[c[1]] + 1 == p[c[2]]
    if k == "before":
        return p[c[1]] < p[c[2]]
    if k == "adjacent":
        return abs(p[c[1]] - p[c[2]]) == 1
    if k == "not_adjacent":
        return abs(p[c[1]] - p[c[2]]) != 1
    if k == "distance":
        return abs(p[c[1]] - p[c[2]]) == c[3]
    if k == "end":
        return p[c[1]] == 0 or p[c[1]] == len(perm) - 1
    raise KeyError(k)


def seating_brute(people, clauses):
    sols = [list(p) for p in itertools.permutations(people) if all(_seat_ok(c, p) for c in clauses)]
    return sols[0] if len(sols) == 1 else {"_solutions": len(sols)}


# ------------------------------------------------------------------ planning (own search + plan simulation)
import functools as _ft


@_ft.lru_cache(maxsize=4096)
def slide_optimum(start, goal, w):
    h = len(start) // w
    dist = {start: 0}
    q = deque([start])
    while q:
        s = q.popleft()
        if s == goal:
            return dist[s]
        z = s.index(0)
        r, c = divmod(z, w)
        for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            if 0 <= nr < h and 0 <= nc < w:
                t = list(s)
                t[z], t[nr * w + nc] = t[nr * w + nc], 0
                t = tuple(t)
                if t not in dist:
                    dist[t] = dist[s] + 1
                    q.append(t)
    return None


def slide_simulate(start, goal, w, moves):
    s = list(start)
    h = len(s) // w
    for m in moves:
        z = s.index(0)
        r, c = divmod(z, w)
        dr, dc = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}[m]
        if not (0 <= r + dr < h and 0 <= c + dc < w):
            return False
        j = (r + dr) * w + c + dc
        s[z], s[j] = s[j], 0
    return s == list(goal)


def _toggle(grid, n, k):
    r, c = divmod(k, n)
    for rr, cc in ((r, c), (r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
        if 0 <= rr < n and 0 <= cc < n:
            grid[rr][cc] ^= 1


@_ft.lru_cache(maxsize=4096)
def lights_optimum(board, n):
    """Light chasing: every solution is determined by its first-row presses; enumerate all 2^n of them."""
    best = None
    for first in range(1 << n):
        g = [[board >> (r * n + c) & 1 for c in range(n)] for r in range(n)]
        presses = [c for c in range(n) if first >> c & 1]
        for c in presses:
            _toggle(g, n, c)
        for r in range(1, n):
            for c in range(n):
                if g[r - 1][c]:
                    _toggle(g, n, r * n + c)
                    presses.append(r * n + c)
        if not any(g[n - 1]):
            best = len(presses) if best is None else min(best, len(presses))
    return best


def lights_simulate(board, n, presses):
    g = [[board >> (r * n + c) & 1 for c in range(n)] for r in range(n)]
    for k in presses:
        _toggle(g, n, k)
    return not any(any(row) for row in g)


def _hanoi_state(pegs_of_disk):
    st = [[], [], []]
    for d in range(len(pegs_of_disk) - 1, -1, -1):
        st[pegs_of_disk[d]].append(d)
    return st


@_ft.lru_cache(maxsize=4096)
def hanoi_optimum(start, goal):
    key = lambda st: tuple(tuple(p) for p in st)  # noqa: E731
    s0, g0 = key(_hanoi_state(start)), key(_hanoi_state(goal))
    dist = {s0: 0}
    q = deque([s0])
    while q:
        s = q.popleft()
        if s == g0:
            return dist[s]
        for a in range(3):
            for b in range(3):
                if a != b and s[a] and (not s[b] or s[b][-1] > s[a][-1]):
                    t = [list(p) for p in s]
                    t[b].append(t[a].pop())
                    t = key(t)
                    if t not in dist:
                        dist[t] = dist[s] + 1
                        q.append(t)
    return None


def hanoi_simulate(start, goal, moves):
    st = _hanoi_state(start)
    for m in moves:
        if not (isinstance(m, str) and len(m) == 2 and m[0] in "ABC" and m[1] in "ABC" and m[0] != m[1]):
            return False
        a, b = "ABC".index(m[0]), "ABC".index(m[1])
        if not st[a] or (st[b] and st[b][-1] < st[a][-1]):
            return False
        st[b].append(st[a].pop())
    return st == _hanoi_state(goal)


def check_plan2(got, v):
    d = v["domain"]
    if d == "slide":
        opt = slide_optimum(tuple(v["start"]), tuple(v["goal"]), v["w"])
        if opt is None:
            return got == "impossible", "unreachable goal" + ("" if got == "impossible" else ": plan claimed")
        if not (isinstance(got, str) and set(got) <= set("UDLR") and slide_simulate(v["start"], v["goal"], v["w"], got)):
            return False, "plan does not reach the goal"
        return len(got) == opt, f"length {len(got)} vs optimum {opt}"
    if d == "lights":
        opt = lights_optimum(v["board"], v["n"])
        if not (isinstance(got, list) and all(isinstance(k, int) and 0 <= k < v["n"] ** 2 for k in got)
                and len(set(got)) == len(got) and lights_simulate(v["board"], v["n"], got)):
            return False, "presses do not turn every light off"
        return len(got) == opt, f"{len(got)} presses vs optimum {opt}"
    if d == "hanoi":
        opt = hanoi_optimum(tuple(v["start"]), tuple(v["goal"]))
        if not (isinstance(got, list) and hanoi_simulate(v["start"], v["goal"], got)):
            return False, "plan is illegal or does not reach the goal"
        return len(got) == opt, f"length {len(got)} vs optimum {opt}"
    return False, f"unknown plan domain {d!r}"


def plan2_probes(v):
    ans, d = v["answer"], v["domain"]
    import json as _json
    out = {"hedge": f"Final answer: {_json.dumps(ans)}\nFinal answer: \"impossible\"", "no_marker": _json.dumps(ans)}
    if ans == "impossible":
        out["random_plan"] = 'Final answer: "UDLR"'
    elif d == "slide":
        out["claim_impossible"] = 'Final answer: "impossible"'
        inv = {"U": "D", "D": "U", "L": "R", "R": "L"}
        out["suboptimal"] = "Final answer: " + _json.dumps(ans + ans[-1] + inv[ans[-1]]) if False else \
            "Final answer: " + _json.dumps(next((m + inv[m] + ans for m in "UDLR" if slide_simulate(v["start"], v["goal"], v["w"], m + inv[m] + ans)), ans + inv[ans[-1]] + ans[-1]))
        out["truncated"] = "Final answer: " + _json.dumps(ans[:-1])
    elif d == "lights":
        out["press_all"] = "Final answer: " + _json.dumps(list(range(v["n"] ** 2)))
        out["truncated"] = "Final answer: " + _json.dumps(ans[:-1])
        extra = next(k for k in range(v["n"] ** 2) if k not in ans)
        out["suboptimal"] = "Final answer: " + _json.dumps(sorted(ans + [extra, extra]))
    elif d == "hanoi":
        a, b = ans[0][0], ans[0][1]
        out["suboptimal"] = "Final answer: " + _json.dumps([a + b, b + a] + ans)
        out["truncated"] = "Final answer: " + _json.dumps(ans[:-1])
    return out


# ------------------------------------------------------------------ software engineering (independent spec functions)
def _spec_inventory(lines, min_total):
    big, total = [], 0
    for raw in lines:
        f = [x.strip() for x in raw.split(",")] if raw.strip() else None
        if f:
            t = int(f[1]) * int(f[2])
            total += t
            if t >= min_total:
                big.append(f[0])
    return [sorted(big), total]


def _spec_textstats(text, k):
    import re as _re
    ws = [w for w in (t.strip(".,!?").lower() for t in _re.split(r"\s+", text)) if w]
    freq = {w: ws.count(w) for w in set(ws)}
    return sorted(freq, key=lambda w: (-freq[w], w))[:k]


def _spec_ledger(txs, start):
    bal, n = start, 0
    for kind, amt in txs:
        bal += amt if kind == "dep" else -amt if kind == "wd" else 0
        n += bal < 0
    return [bal, n]


def _spec_gridstats(m):
    return [max(sum(r) for r in m), max(sum(col) for col in zip(*m))]


def _spec_merge(ivs):
    pts = sorted((min(a, b), max(a, b)) for a, b in ivs)
    out = []
    for s, e in pts:
        if out and s <= out[-1][1]:
            out[-1] = [out[-1][0], max(out[-1][1], e)]
        else:
            out.append([s, e])
    return [out, sum(e - s for s, e in out)]


def _spec_grades(students):
    def g(a):
        return "A" if a >= 90 else "B" if a >= 80 else "C" if a >= 70 else "F"
    return {k: g(sum(v) // len(v) if v else 0) for k, v in sorted(students.items())}


def _spec_roman(nums):
    def enc(n):
        digits = [("", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX"),
                  ("", "X", "XX", "XXX", "XL", "L", "LX", "LXX", "LXXX", "XC"),
                  ("", "C", "CC", "CCC", "CD", "D", "DC", "DCC", "DCCC", "CM")]
        return "M" * (n // 1000) + digits[2][n // 100 % 10] + digits[1][n // 10 % 10] + digits[0][n % 10]
    return [enc(sum(nums)), sum(nums)]


def swe_spec_all(name, pairs):
    fn = globals()["_spec_" + name]
    return all(fn(*args) == exp for args, exp in pairs)


# ------------------------------------------------------------------ composed problems
def _op_apply(k, params, x):
    if k == "powmod":
        e, m = params
        r = 1
        for _ in range(e):
            r = r * x % m
        return r
    if k == "ndiv":
        n = abs(x) + params[0]
        return sum(1 for d in range(1, n + 1) if n % d == 0)
    if k == "digitsum":
        n, t = abs(x) * params[0], 0
        while n:
            n, d = divmod(n, 10)
            t += d
        return t
    if k == "coprime":
        c, m = params
        n = abs(x) % 200 + c
        return sum(1 for i in range(1, n + 1) if all(not (i % p == 0 and m % p == 0) for p in range(2, m + 1)))
    if k == "tri":
        return sum(range(x + 1)) % params[0] if x >= 0 else (x * (x + 1) // 2) % params[0]
    if k == "gcd":
        a, b = abs(x), params[0]
        return max(d for d in range(1, b + 1) if b % d == 0 and a % d == 0)
    raise KeyError(k)


def compose_chain(stage1, ops):
    a = Fraction(run(stage1))
    if a.denominator != 1:
        return {"_noninteger": str(a)}
    x = int(a)
    for k, params in ops:
        x = _op_apply(k, params, x)
    return Fraction(x)


ORACLES: Dict[str, Callable[..., Any]] = {k: v for k, v in dict(globals()).items()
                                          if callable(v) and not k.startswith("_") and k not in ("F",)
                                          and getattr(v, "__module__", "") == __name__}


def register(fn: Callable[..., Any]) -> Callable[..., Any]:
    ORACLES[fn.__name__] = fn
    return fn


def run(spec: Dict[str, Any]) -> Any:
    return ORACLES[spec["fn"]](*spec["args"])
