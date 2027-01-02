"""Black-box minimisers on the unit cube [0,1]^d, numpy only, plus a GP with Expected Improvement.

GP: f ~ GP(0, k), k Matern-5/2: k(r)=(1+sqrt5 r+5r^2/3) exp(-sqrt5 r), r=||x-x'||/ell. With y standardised and noise s_n^2,
K=k(X,X)+s_n^2 I = L L^T, alpha=K^-1 y; posterior mu*=k*^T alpha, var*=k(x*,x*)-||L^-1 k*||^2.
EI (minimisation, incumbent y+): z=(y+ - mu - xi)/sigma, EI = (y+-mu-xi) Phi(z) + sigma phi(z).
Hyper-parameters (ell, s_n) are chosen by maximising the log marginal likelihood over a small grid.
Optimisers share the signature opt(f, dim, n_evals, seed) -> (xs, ys) in evaluation order (minimisation).
"""
from __future__ import annotations

import math
from typing import Callable, Tuple

import numpy as np

Fn = Callable[[np.ndarray], float]


def matern52(A: np.ndarray, B: np.ndarray, ell: float) -> np.ndarray:
    d = np.sqrt(np.maximum(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1), 0.0)) / ell
    s = math.sqrt(5.0) * d
    return (1 + s + s * s / 3.0) * np.exp(-s)


def rbf(A: np.ndarray, B: np.ndarray, ell: float) -> np.ndarray:
    return np.exp(-0.5 * ((A[:, None, :] - B[None, :, :]) ** 2).sum(-1) / ell ** 2)


class GP:
    def __init__(self, kernel=matern52, ells=(0.15, 0.3, 0.6, 1.2), noises=(1e-6, 1e-3, 1e-2, 1e-1)):
        self.kernel, self.ells, self.noises = kernel, ells, noises

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GP":
        self.X, self.m, self.s = X, float(y.mean()), float(y.std() + 1e-12)
        z = (y - self.m) / self.s
        best = (-np.inf, None)
        for ell in self.ells:
            for sn in self.noises:
                K = self.kernel(X, X, ell) + (sn + 1e-8) * np.eye(len(X))
                try:
                    L = np.linalg.cholesky(K)
                except np.linalg.LinAlgError:
                    continue
                a = np.linalg.solve(L.T, np.linalg.solve(L, z))
                lml = -0.5 * z @ a - np.log(np.diag(L)).sum()
                if lml > best[0]:
                    best = (lml, (ell, sn, L, a))
        if best[1] is None:
            raise np.linalg.LinAlgError("GP fit failed for every hyper-parameter")
        self.lml = best[0]
        self.ell, self.sn, self.L, self.alpha = best[1]
        return self

    def predict(self, Xs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        Ks = self.kernel(Xs, self.X, self.ell)
        mu = Ks @ self.alpha
        v = np.linalg.solve(self.L, Ks.T)
        var = np.maximum(1.0 - (v ** 2).sum(0), 1e-12)
        return mu * self.s + self.m, var * self.s ** 2


def _ncdf(z):
    return 0.5 * (1 + np.vectorize(math.erf)(z / math.sqrt(2)))


def expected_improvement(mu, sigma, best, xi=0.0):
    sigma = np.maximum(sigma, 1e-12)
    d = best - mu - xi
    z = d / sigma
    return d * _ncdf(z) + sigma * np.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)


def random_search(f: Fn, dim: int, n: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    xs = [rng.random(dim) for _ in range(n)]
    return xs, [float(f(x)) for x in xs]


def bayes_opt(f: Fn, dim: int, n: int, seed: int = 0, n_init: int = 0, n_cand: int = 1000, kernel=matern52):
    rng = np.random.default_rng(seed)
    n_init = n_init or max(3, min(n // 3, 2 * dim))
    xs = [rng.random(dim) for _ in range(min(n_init, n))]
    ys = [float(f(x)) for x in xs]
    while len(xs) < n:
        X, y = np.array(xs), np.array(ys)
        gp = GP(kernel).fit(X, y)
        inc = X[int(np.argmin(y))]
        cand = np.vstack([rng.random((n_cand, dim)), np.clip(inc + 0.1 * rng.standard_normal((n_cand // 2, dim)), 0, 1)])
        mu, var = gp.predict(cand)
        x = cand[int(np.argmax(expected_improvement(mu, np.sqrt(var), y.min())))]
        xs.append(x)
        ys.append(float(f(x)))
    return xs, ys


def aging_evolution(f: Fn, dim: int, n: int, seed: int = 0, pop: int = 8, sample: int = 3, sigma: float = 0.2):
    """Regularized evolution (Real et al. 2019): tournament of `sample` from the population, mutate the winner's one
    random coordinate (Gaussian, clipped), append the child, discard the OLDEST (not the worst) member."""
    rng = np.random.default_rng(seed)
    pop = min(pop, n)
    xs = [rng.random(dim) for _ in range(pop)]
    ys = [float(f(x)) for x in xs]
    P = list(range(pop))
    while len(xs) < n:
        S = rng.choice(P, size=min(sample, len(P)), replace=False)
        par = xs[min(S, key=lambda i: ys[i])].copy()
        j = int(rng.integers(dim))
        par[j] = float(np.clip(par[j] + sigma * rng.standard_normal(), 0, 1))
        xs.append(par)
        ys.append(float(f(par)))
        P.append(len(xs) - 1)
        P.pop(0)
    return xs, ys


# ---- standard test functions on the unit cube (minimise)
def branin(u: np.ndarray) -> float:
    x1, x2 = -5 + 15 * u[0], 15 * u[1]
    return float((x2 - 5.1 / (4 * math.pi ** 2) * x1 ** 2 + 5 / math.pi * x1 - 6) ** 2 + 10 * (1 - 1 / (8 * math.pi)) * math.cos(x1) + 10)


BRANIN_MIN = 0.397887
_A = np.array([[3, 10, 30], [.1, 10, 35], [3, 10, 30], [.1, 10, 35]])
_P = 1e-4 * np.array([[3689, 1170, 2673], [4699, 4387, 7470], [1091, 8732, 5547], [381, 5743, 8828]])
HARTMANN3_MIN = -3.86278


def hartmann3(u: np.ndarray) -> float:
    return float(-(np.array([1, 1.2, 3, 3.2]) * np.exp(-(_A * (np.asarray(u) - _P) ** 2).sum(1))).sum())
