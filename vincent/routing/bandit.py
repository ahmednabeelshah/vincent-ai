"""Contextual-bandit routing (arms = models of the simulated pool) and off-policy learning from logged feedback.

LinUCB (Li et al. 2010), disjoint arms: A_a = reg*I + sum phi phi^T, b_a = sum r phi, theta_a = A_a^{-1} b_a,
    a_t = argmax_a theta_a^T phi + alpha * sqrt(phi^T A_a^{-1} phi).
Linear Thompson sampling (Agrawal & Goyal 2013): theta~_a ~ N(theta_a, v^2 A_a^{-1}), a_t = argmax theta~_a^T phi.
Off-policy (logged tuples (x_i, a_i, r_i, p_i) from a logging policy pi_0 with propensity p_i = pi_0(a_i|x_i)):
    IPS   V = 1/n sum 1[pi(x_i)=a_i] r_i / p_i
    SNIPS V = sum w_i r_i / sum w_i,  w_i = 1[pi(x_i)=a_i] / p_i
    DR    V = 1/n sum [ rhat(x_i, pi(x_i)) + 1[pi(x_i)=a_i] (r_i - rhat(x_i, a_i)) / p_i ]
Policy learning: per-arm ridge regression on DR pseudo-rewards
    Gamma_{i,a} = rhat(x_i, a) + 1[a=a_i] (r_i - rhat(x_i, a_i)) / p_i,  pi(x) = argmax_a w_a^T phi(x)
(unbiased for E[r|x,a] given correct propensities), compared with the direct method (ridge on observed arms only).
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence

import numpy as np


class LinUCB:
    def __init__(self, n_arms: int, dim: int, alpha: float = 0.5, reg: float = 1.0, thompson: bool = False,
                 v: float = 0.3, seed: int = 0):
        self.A = np.stack([reg * np.eye(dim) for _ in range(n_arms)])
        self.Ainv = np.stack([np.eye(dim) / reg for _ in range(n_arms)])
        self.b = np.zeros((n_arms, dim))
        self.alpha, self.thompson, self.v = alpha, thompson, v
        self.rng = np.random.default_rng(seed)

    @property
    def theta(self) -> np.ndarray:
        return np.einsum("aij,aj->ai", self.Ainv, self.b)

    def choose(self, phi: np.ndarray) -> int:
        th = self.theta
        if self.thompson:
            s = [self.rng.multivariate_normal(th[a], self.v ** 2 * self.Ainv[a]) @ phi for a in range(len(th))]
            return int(np.argmax(s))
        bonus = np.sqrt(np.einsum("i,aij,j->a", phi, self.Ainv, phi))
        return int(np.argmax(th @ phi + self.alpha * bonus))

    def update(self, a: int, phi: np.ndarray, r: float) -> None:
        Ai = self.Ainv[a]
        u = Ai @ phi
        self.Ainv[a] = Ai - np.outer(u, u) / (1 + phi @ u)      # Sherman–Morrison rank-1 inverse update
        self.A[a] += np.outer(phi, phi)
        self.b[a] += r * phi

    def greedy(self, Phi: np.ndarray) -> np.ndarray:
        return (Phi @ self.theta.T).argmax(1)


def ridge_per_arm(Phi: np.ndarray, a: np.ndarray, r: np.ndarray, n_arms: int, reg: float = 1.0,
                  w: Optional[np.ndarray] = None) -> np.ndarray:
    """theta_a = (Phi_a^T W Phi_a + reg I)^{-1} Phi_a^T W r_a over rows logged with arm a. Returns (n_arms, dim)."""
    d = Phi.shape[1]
    w = np.ones(len(r)) if w is None else w
    th = np.zeros((n_arms, d))
    for k in range(n_arms):
        m = a == k
        X, y, ww = Phi[m], r[m], w[m]
        th[k] = np.linalg.solve(X.T @ (ww[:, None] * X) + reg * np.eye(d), X.T @ (ww * y))
    return th


def dr_pseudo_rewards(Phi: np.ndarray, a: np.ndarray, r: np.ndarray, p: np.ndarray, rhat: np.ndarray) -> np.ndarray:
    """Gamma (n, n_arms): rhat everywhere plus importance-weighted residual on the logged arm."""
    G = rhat.copy()
    i = np.arange(len(a))
    G[i, a] += (r - rhat[i, a]) / p
    return G


def ope(target: np.ndarray, a: np.ndarray, r: np.ndarray, p: np.ndarray, rhat: np.ndarray) -> Dict[str, float]:
    """IPS / SNIPS / DR value estimates of a deterministic target policy (target[i] = chosen arm)."""
    i = np.arange(len(a))
    w = (target == a) / p
    return {"ips": float(np.mean(w * r)), "snips": float((w * r).sum() / max(w.sum(), 1e-9)),
            "dr": float(np.mean(rhat[i, target] + w * (r - rhat[i, a]))), "dm": float(np.mean(rhat[i, target]))}
