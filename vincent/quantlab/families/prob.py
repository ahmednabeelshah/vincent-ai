"""Probability and stochastic processes: gambler's ruin, ruin duration, Poisson arrivals, Markov regime chains,
binomial tails.

Independent solvers: tridiagonal linear systems solved by forward elimination (ruin / duration), float recursion
(Poisson), the matrix-tree cofactor formula (Markov stationary law), and a dynamic program over trades (binomial).
"""
from __future__ import annotations

import math
from fractions import Fraction

from ..base import QLFamily, QLVariant, band_split, banded, fexp, fmt, numsol, pick_symbol, show, split_int

RUIN_N = {"train": (4, 14), "validation": (15, 17), "test": (18, 26)}


def _thomas(n, a, b, c, d):
    """Solve tridiagonal system (a: sub, b: diag, c: super, d: rhs) exactly in Fractions."""
    cp, dp = [Fraction(0)] * n, [Fraction(0)] * n
    cp[0], dp[0] = c[0] / b[0], d[0] / b[0]
    for i in range(1, n):
        m = b[i] - a[i] * cp[i - 1]
        cp[i] = c[i] / m if i < n - 1 else Fraction(0)
        dp[i] = (d[i] - a[i] * dp[i - 1]) / m
    x = [Fraction(0)] * n
    x[-1] = dp[-1]
    for i in range(n - 2, -1, -1):
        x[i] = dp[i] - cp[i] * x[i + 1]
    return x


class GamblersRuin(QLVariant):
    name = "prob.gamblers_ruin"
    nonneg = True
    alt_kind = "exact-linear-system"
    cf_keys = ("p", "i")
    templates = (
        "A trader risks 1 unit per trade, wins 1 unit with probability {p} and loses 1 unit otherwise, trades are independent. Starting with {i} units, she stops at 0 (ruin) or at {N} units (target). What is the probability of reaching the target first? Give 4 decimals.",
        "Random walk on the integers 0..{N}: from k it moves to k+1 with probability {p} and to k-1 with probability {qq}. Both ends are absorbing. Starting at {i}, find P(absorbed at {N}) to 4 decimal places.",
        "A bot's equity moves in steps of one stake: +1 with probability {p}, -1 with probability {qq}. It begins with {i} stakes and is switched off on hitting 0 or {N} stakes. Probability (4 dp) that it hits {N} before 0?",
        "Gambler's ruin: win probability per round {p}, starting bankroll {i}, target bankroll {N}, unit bets. Compute the probability of reaching the target before going broke, rounded to 4 decimals.",
        "Each trade of a scalping system gains or loses exactly one tick of risk capital, gaining with probability {p}. With {i} ticks of capital and a profit target of {N} ticks (stop at zero capital), what is P(target first)? 4 dp.",
    )

    def band_params(self):
        return {"p": (0.3, 0.7)}

    def sample(self, rng, split):
        N = split_int(rng, split, RUIN_N)
        return {"p": banded(rng, split, 0.3, 0.7, 2), "N": N, "i": rng.randint(1, N - 1)}

    def valid(self, p):
        return 0 < p["p"] < 1 and 1 <= p["i"] < p["N"] and band_split(p["p"], 0.3, 0.7) is not None

    def fields(self, p):
        return {"p": fmt(p["p"]), "qq": fmt(1 - p["p"]), "i": p["i"], "N": p["N"]}

    def value(self, p, pp=None):
        pr = p["p"] if pp is None else pp
        i, N, qq = p["i"], p["N"], 1 - pr
        if pr == qq:
            return Fraction(i, N)
        r = qq / pr
        return (1 - r ** i) / (1 - r ** N)

    def solve(self, p):
        pr, i, N = p["p"], p["i"], p["N"]
        v = self.value(p)
        if pr == Fraction(1, 2):
            steps = ["The walk is fair (p = q = 0.5), so P(target) = i / N.", f"P = {i} / {N} = {show(v)}."]
        else:
            r = (1 - pr) / pr
            steps = [f"q = 1 - p = {fmt(1 - pr)}; ratio r = q/p = {show(r)}.",
                     "For p != q: P(target) = (1 - r^i) / (1 - r^N).",
                     f"r^{i} = {show(r ** i)}, r^{N} = {show(r ** N)}.",
                     f"P = (1 - {show(r ** i)}) / (1 - {show(r ** N)}) = {show(v)}."]
        return numsol(v, 4, steps, difficulty=2 + (pr != Fraction(1, 2)) + (N > 10), signature=(int(pr > Fraction(1, 2)),))

    def alt(self, p):
        i, N, pr = p["i"], p["N"], p["p"]
        n = N - 1     # unknowns P_1..P_{N-1}: -q P_{k-1} + P_k - p P_{k+1} = 0, P_0 = 0, P_N = 1
        a = [-(1 - pr)] * n
        b = [Fraction(1)] * n
        c = [-pr] * n
        d = [Fraction(0)] * n
        d[-1] = pr
        if n == 1:
            return d[0] / b[0]
        return _thomas(n, a, b, c, d)[i - 1]

    def accept(self, p, sol):
        return 0 < self.value(p) < 1

    def neg(self, p, sol):
        v = self.value(p)
        out = {"COMPLEMENT_ERROR": (1 - v, "Probability of ending at 0 computed as the answer.")}
        if p["p"] != Fraction(1, 2):
            out["INVERTED_RATIO"] = (self.value(p, 1 - p["p"]), "Ratio taken as r = p/q in (1 - r^i)/(1 - r^N).")
            out["WRONG_FORMULA"] = (Fraction(p["i"], p["N"]), "Used the fair-game formula i/N.")
        return out


class RuinDuration(QLVariant):
    name = "prob.ruin_duration"
    nonneg = True
    holdout = True
    alt_kind = "exact-linear-system"
    templates = (
        "Unit-stake trades win with probability {p} (else lose one unit). Starting from {i} units and stopping at 0 or {N} units, what is the expected number of trades until stopping? 2 decimals.",
        "A random walk on 0..{N} steps up with probability {p}, down with probability {qq}, absorbing at both ends. From {i}, compute the expected time to absorption (2 dp).",
        "Expected duration of a gambler's ruin game: p = {p}, initial capital {i}, absorbing barriers at 0 and {N}. Round to 2 decimals.",
    )

    def sample(self, rng, split):
        N = rng.randint(5, 16)
        return {"p": Fraction(rng.randint(35, 65), 100), "N": N, "i": rng.randint(1, N - 1)}

    def fields(self, p):
        return {"p": fmt(p["p"]), "qq": fmt(1 - p["p"]), "i": p["i"], "N": p["N"]}

    def solve(self, p):
        pr, i, N = p["p"], p["i"], p["N"]
        qq = 1 - pr
        if pr == qq:
            v = Fraction(i * (N - i))
            steps = ["Fair walk: E[T] = i (N - i).", f"E[T] = {i} × {N - i} = {v}."]
        else:
            r = qq / pr
            prob = (1 - r ** i) / (1 - r ** N)
            v = Fraction(i) / (qq - pr) - Fraction(N) / (qq - pr) * prob
            steps = [f"q = {fmt(qq)}, r = q/p = {show(r)}; P(hit N first) = (1 - r^i)/(1 - r^N) = {show(prob)}.",
                     "For p != q: E[T] = i/(q - p) - (N/(q - p)) × P(hit N first).",
                     f"E[T] = {i}/{fmt(qq - pr)} - {N}/{fmt(qq - pr)} × {show(prob)} = {show(v)}."]
        return numsol(v, 2, steps, difficulty=4 if pr != qq else 3)

    def alt(self, p):
        i, N, pr = p["i"], p["N"], p["p"]
        n = N - 1     # -q E_{k-1} + E_k - p E_{k+1} = 1
        a, b, c, d = [-(1 - pr)] * n, [Fraction(1)] * n, [-pr] * n, [Fraction(1)] * n
        if n == 1:
            return d[0] / b[0]
        return _thomas(n, a, b, c, d)[i - 1]


class Poisson(QLVariant):
    name = "prob.poisson"
    nonneg = True
    alt_kind = "float-recursion"
    cf_keys = ("lam",)
    templates = (
        "Orders arrive at a matching engine as a Poisson process with rate {lam} per second. What is the probability of {what} {k} orders in a {t}-second window? 4 decimals.",
        "Liquidation events on {sym} follow a Poisson process averaging {lam} per second. Over {t} seconds, find P(N {op} {k}) to 4 decimal places.",
        "Trades print at Poisson rate λ = {lam} per second. For an interval of length {t} s, compute the probability that the count is {what} {k}. Round to 4 dp.",
        "Assume fills arrive as a Poisson process (intensity {lam}/s). Probability of {what} {k} fills within {t} seconds? Give 4 decimals.",
        "Quote updates arrive as a Poisson stream with mean {lam} per second. In {t} seconds, P(count {op} {k}) = ? (4 dp)",
    )

    def band_params(self):
        return {"lam": (0.1, 6.0)}

    def sample(self, rng, split):
        lam = banded(rng, split, 0.1, 6.0, 2)
        t = rng.randint(1, 6)
        m = lam * t
        k = max(0, int(round(float(m) + rng.uniform(-2, 2) * math.sqrt(float(m)))))
        return {"lam": lam, "t": t, "k": min(k, 40), "mode": rng.choice(["eq", "ge"]), "sym": pick_symbol(rng, split)}

    def valid(self, p):
        return p["lam"] > 0 and band_split(p["lam"], 0.1, 6.0) is not None

    def fields(self, p):
        return {"lam": fmt(p["lam"]), "t": p["t"], "k": p["k"], "sym": p["sym"],
                "what": "exactly" if p["mode"] == "eq" else "at least", "op": "=" if p["mode"] == "eq" else ">="}

    @staticmethod
    def pmf_list(m, kmax):
        e = fexp(-m)
        out, term = [], e
        for j in range(kmax + 1):
            if j > 0:
                term = term * m / j
            out.append(term)
        return out

    def value(self, p, m=None):
        m = p["lam"] * p["t"] if m is None else m
        k = p["k"]
        pm = self.pmf_list(m, k)
        return pm[k] if p["mode"] == "eq" else 1 - sum(pm[:k])

    def solve(self, p):
        m, k = p["lam"] * p["t"], p["k"]
        v = self.value(p)
        steps = [f"Mean count m = λ t = {fmt(p['lam'])} × {p['t']} = {fmt(m)}."]
        if p["mode"] == "eq":
            steps.append(f"P(N = {k}) = e^(-m) m^{k} / {k}! = {show(v)}.")
        else:
            steps.append(f"P(N >= {k}) = 1 - Σ_(j<{k}) e^(-m) m^j / j!" + (" = 1 - e^(-m)." if k == 1 else "."))
            steps.append(f"Σ_(j<{k}) = {show(1 - v)}; so P = {show(v)}.")
        return numsol(v, 4, steps, irrational=True, difficulty=1 + (p["mode"] == "ge") + (k > 4) + (p["t"] > 1))

    def accept(self, p, sol):
        v = Fraction(sol.exact) if sol.exact else Fraction(sol.answer)
        return Fraction(1, 2000) < v < Fraction(1999, 2000)

    def alt(self, p):
        m, k = float(p["lam"] * p["t"]), p["k"]
        logs = [-m + j * math.log(m) - math.lgamma(j + 1) for j in range(k + 1)]
        pm = [math.exp(x) for x in logs]
        return pm[k] if p["mode"] == "eq" else 1.0 - math.fsum(pm[:k])

    def neg(self, p, sol):
        out = {}
        if p["t"] > 1:
            out["MISSING_TERM"] = (self.value(p, p["lam"]), f"Mean count m = λ = {fmt(p['lam'])} (window length not applied).")
        if p["mode"] == "ge" and p["k"] >= 1:
            pm = self.pmf_list(p["lam"] * p["t"], p["k"])
            out["OFF_BY_ONE"] = (1 - sum(pm[:p["k"] + 1]), f"P(N >= {p['k']}) taken as 1 - Σ_(j<={p['k']}).")
        if p["mode"] == "ge":
            out["COMPLEMENT_ERROR"] = (1 - self.value(p), "Reported P(N < k).")
        return out


def _rows(rng, n):
    rows = []
    for _ in range(n):
        while True:
            cuts = sorted(rng.sample(range(5, 96), n - 1))
            parts = [b - a for a, b in zip([0] + cuts, cuts + [100])]
            if all(x >= 4 for x in parts):
                rows.append([Fraction(x, 100) for x in parts])
                break
    return rows


STATES = {2: ("BULL", "BEAR"), 3: ("TREND", "RANGE", "CRASH")}


class MarkovStationary(QLVariant):
    name = "prob.markov_stationary"
    nonneg = True
    alt_kind = "exact-matrix-tree"
    templates = (
        "A regime model has states {states} with one-step transition probabilities (row = from, columns in the same order): {matrix}. What is the long-run fraction of time spent in {target}? 4 decimals.",
        "Daily market regimes follow a Markov chain over {states}. Transition matrix rows: {matrix}. Compute the stationary probability of {target} (4 dp).",
        "Markov chain, states {states}, P = {matrix} (each row sums to 1). Find π({target}) of the stationary distribution, rounded to 4 decimals.",
        "Given the regime transition matrix {matrix} for states {states}, what share of days is the market in {target} in the long run? 4 dp.",
    )

    def band_params(self):
        return {"stay": (0.3, 0.95)}

    def sample(self, rng, split):
        n = rng.choice([2, 2, 3])
        stay = banded(rng, split, 0.3, 0.95, 2)
        rows = _rows(rng, n)
        rest = rows[0][1:]
        tot = sum(rest)
        new = [r * (1 - stay) / tot for r in rest]
        new = [Fraction(round(x * 100), 100) for x in new]
        new[-1] = 1 - stay - sum(new[:-1])
        rows[0] = [stay] + new
        return {"stay": stay, "P": rows, "target": rng.randrange(n)}

    def valid(self, p):
        return all(sum(r) == 1 and all(x > 0 for x in r) for r in p["P"])

    def fields(self, p):
        names = STATES[len(p["P"])]
        mat = "; ".join(f"{names[i]}: [" + ", ".join(fmt(x) for x in r) + "]" for i, r in enumerate(p["P"]))
        return {"states": ", ".join(names), "matrix": mat, "target": names[p["target"]]}

    @staticmethod
    def stationary(P):
        n = len(P)
        # Gaussian elimination on (P^T - I) pi = 0 with the normalization row replacing the last equation
        A = [[P[j][i] - (1 if i == j else 0) for j in range(n)] for i in range(n)]
        A[-1] = [Fraction(1)] * n
        bvec = [Fraction(0)] * (n - 1) + [Fraction(1)]
        M = [row[:] + [bvec[i]] for i, row in enumerate(A)]
        for col in range(n):
            piv = next(r for r in range(col, n) if M[r][col] != 0)
            M[col], M[piv] = M[piv], M[col]
            for r in range(n):
                if r != col and M[r][col] != 0:
                    f = M[r][col] / M[col][col]
                    M[r] = [a - f * b for a, b in zip(M[r], M[col])]
        return [M[i][n] / M[i][i] for i in range(n)]

    def solve(self, p):
        P, t = p["P"], p["target"]
        pi = self.stationary(P)
        names = STATES[len(P)]
        if len(P) == 2:
            a, b = P[0][1], P[1][0]
            steps = [f"Two states: leave {names[0]} with prob a = {fmt(a)}, leave {names[1]} with prob b = {fmt(b)}.",
                     f"Balance π({names[0]}) a = π({names[1]}) b gives π({names[0]}) = b/(a+b) = {show(pi[0])}, π({names[1]}) = a/(a+b) = {show(pi[1])}."]
        else:
            steps = ["Solve π P = π with Σ π = 1 (balance equations for each state).",
                     "Stationary distribution: " + ", ".join(f"π({names[i]}) = {show(x)}" for i, x in enumerate(pi)) + "."]
        steps.append(f"Long-run share in {names[t]} = {show(pi[t])}.")
        return numsol(pi[t], 4, steps, difficulty=2 + (len(P) == 3) * 2, signature=(len(P),))

    def alt(self, p):
        P = p["P"]
        n = len(P)
        L = [[(1 if i == j else 0) - P[i][j] for j in range(n)] for i in range(n)]

        def det(M):
            if len(M) == 1:
                return M[0][0]
            if len(M) == 2:
                return M[0][0] * M[1][1] - M[0][1] * M[1][0]
            return sum((-1) ** c * M[0][c] * det([r[:c] + r[c + 1:] for r in M[1:]]) for c in range(len(M)))
        w = [det([r[:i] + r[i + 1:] for k, r in enumerate(L) if k != i]) for i in range(n)]
        return w[p["target"]] / sum(w)

    def neg(self, p, sol):
        P, t = p["P"], p["target"]
        pi = self.stationary(P)
        out = {}
        if len(P) == 2:
            a, b = P[0][1], P[1][0]
            wrong = (a / (a + b)) if t == 0 else (b / (a + b))
            out["INVERTED_RATIO"] = (wrong, "π(state) taken as (its own leaving probability)/(a + b).")
        out["WRONG_FORMULA"] = (P[t][t], "Long-run share taken as the one-step stay probability.")
        return {k: v for k, v in out.items() if v[0] != pi[t]}


class BinomialTail(QLVariant):
    name = "prob.binomial_tail"
    nonneg = True
    alt_kind = "exact-dp"
    cf_keys = ("p",)
    templates = (
        "A strategy's trades are independent with win rate {p}. Over the next {n} trades, what is the probability of at least {k} winners? 4 decimals.",
        "Each signal is correct with probability {p}, independently. Probability that {k} or more of {n} signals are correct? Round to 4 dp.",
        "With a hit rate of {p} per trade and {n} independent trades, compute P(wins >= {k}) to 4 decimal places.",
        "Binomial model: n = {n} trades, success probability {p}. Find the probability of at least {k} successes (4 dp).",
    )

    def band_params(self):
        return {"p": (0.2, 0.8)}

    def sample(self, rng, split):
        n = split_int(rng, split, {"train": (3, 14), "validation": (15, 17), "test": (18, 25)})
        pr = banded(rng, split, 0.2, 0.8, 2)
        k = max(1, min(n, int(round(n * float(pr) + rng.uniform(-2, 2)))))
        return {"p": pr, "n": n, "k": k}

    def valid(self, p):
        return 0 < p["p"] < 1 and 1 <= p["k"] <= p["n"] and band_split(p["p"], 0.2, 0.8) is not None

    def fields(self, p):
        return {"p": fmt(p["p"]), "n": p["n"], "k": p["k"]}

    def value(self, p, k=None):
        n, pr = p["n"], p["p"]
        k = p["k"] if k is None else k
        return sum(math.comb(n, j) * pr ** j * (1 - pr) ** (n - j) for j in range(k, n + 1))

    def solve(self, p):
        n, pr, k = p["n"], p["p"], p["k"]
        v = self.value(p)
        steps = [f"Wins ~ Binomial(n = {n}, p = {fmt(pr)}).",
                 f"P(W >= {k}) = Σ_(j={k})^{n} C({n}, j) p^j (1-p)^({n}-j)" + (f" = 1 - P(W <= {k - 1})." if k > n / 2 else "."),
                 f"= {show(v)}."]
        return numsol(v, 4, steps, difficulty=2 + (n > 8) + (n > 14), signature=(n // 5,))

    def accept(self, p, sol):
        return 0 < self.value(p) < 1

    def alt(self, p):
        dist = [Fraction(1)]
        for _ in range(p["n"]):
            nxt = [Fraction(0)] * (len(dist) + 1)
            for j, x in enumerate(dist):
                nxt[j] += x * (1 - p["p"])
                nxt[j + 1] += x * p["p"]
            dist = nxt
        return sum(dist[p["k"]:])

    def neg(self, p, sol):
        out = {}
        if p["k"] < p["n"]:
            out["OFF_BY_ONE"] = (self.value(p, p["k"] + 1), f"Summed from j = {p['k'] + 1} (strictly more than {p['k']}).")
        n, pr, k = p["n"], p["p"], p["k"]
        out["WRONG_FORMULA"] = (math.comb(n, k) * pr ** k * (1 - pr) ** (n - k), f"Only P(W = {k}) computed.")
        return out


class Prob(QLFamily):
    name = "ql_prob"
    description = "probability and stochastic processes"
    variants = (GamblersRuin(), RuinDuration(), Poisson(), MarkovStationary(), BinomialTail())
