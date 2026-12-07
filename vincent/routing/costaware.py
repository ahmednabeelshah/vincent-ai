"""Cost-aware routing over a *simulated* model pool (all numbers are assumptions, documented in docs/research/ws_routing.md).

Simulator: model m answering a prompt of class c and difficulty d succeeds w.p.
    s(m, c, d) = clip(S[m, c] - delta_d * (1 - rho_m), 0, 1),   delta = {easy: 0, medium: .08, hard: .20}
where rho_m in [0,1] is the model's robustness to hard prompts. Utility of a decision:
    U(m | x) = s(m, c, d) - lambda * cost_m - mu * latency_m        (cost in $ per request, latency in s).
The router does not see (c, d); it has p(c|x) and the train-set difficulty prior pi(d), so it maximises
    EU(m | x) = sum_c p(c|x) sbar(m, c) - lambda cost_m - mu lat_m,  sbar(m, c) = sum_d pi(d) s(m, c, d).
Oracle: argmax_m U(m | c, d) with the true class and difficulty. Regret = U(oracle) - U(policy) (expected, no noise).
Dynamic expert selection: choose a set E (|E| <= 2) queried in parallel with a perfect answer selector:
    s(E) = s_max + gamma * ([1 - prod_{m in E} (1 - s(m))] - s_max),  cost(E) = sum cost_m,  latency(E) = max latency_m.
gamma in [0,1] interpolates between fully correlated failures (gamma=0: a 2nd model never helps) and independence
(gamma=1). Default gamma=0.3: hard prompts tend to defeat every model. Set regret is measured against the oracle over
sets (U*_sets >= U*_single), so it is comparable only with other set policies.
Abstention/escalation: if max_c p(c|x) < tau, the query is escalated to a fixed fallback model (a strong generalist).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .dataset import CLASSES

DELTA = {"easy": 0.0, "medium": 0.08, "hard": 0.20}

#                         coding pro_code reasoning summ fast_chat general creative multiling
_POOL = {
    "flash-8b":        (0.0002, 0.5, 0.2, [0.55, 0.20, 0.35, 0.80, 0.95, 0.70, 0.70, 0.55]),
    "coder-32b":       (0.0020, 2.0, 0.5, [0.90, 0.55, 0.55, 0.70, 0.80, 0.60, 0.50, 0.40]),
    "coder-pro-480b":  (0.0150, 9.0, 0.85, [0.95, 0.90, 0.75, 0.80, 0.85, 0.75, 0.65, 0.55]),
    "reasoner-r1":     (0.0100, 14.0, 0.85, [0.80, 0.65, 0.95, 0.75, 0.70, 0.80, 0.55, 0.55]),
    "general-70b":     (0.0030, 2.5, 0.6, [0.70, 0.45, 0.65, 0.88, 0.92, 0.88, 0.85, 0.70]),
    "poly-mt-12b":     (0.0015, 1.5, 0.4, [0.45, 0.20, 0.40, 0.80, 0.90, 0.70, 0.75, 0.95]),
}


@dataclass
class ModelPool:
    names: List[str] = field(default_factory=lambda: list(_POOL))
    lam: float = 10.0     # utility per $ (so $0.01 = 0.1 success units)
    mu: float = 0.01      # utility per second of latency
    fallback: str = "general-70b"
    gamma: float = 0.3    # failure-correlation interpolation for expert sets (see module docstring)

    def __post_init__(self):
        self.cost = np.array([_POOL[m][0] for m in self.names])
        self.lat = np.array([_POOL[m][1] for m in self.names])
        self.rho = np.array([_POOL[m][2] for m in self.names])
        self.S = np.array([_POOL[m][3] for m in self.names])          # (M, K)

    @property
    def penalty(self) -> np.ndarray:
        return self.lam * self.cost + self.mu * self.lat

    def success(self, c: int, d: str) -> np.ndarray:
        """s(., c, d) for all models, shape (M,)."""
        return np.clip(self.S[:, c] - DELTA[d] * (1 - self.rho), 0, 1)

    def sbar(self, prior: Dict[str, float]) -> np.ndarray:
        """Difficulty-marginalised success table, shape (M, K)."""
        return sum(p * np.clip(self.S - DELTA[d] * (1 - self.rho)[:, None], 0, 1) for d, p in prior.items())

    def true_utility(self, y: np.ndarray, diff: Sequence[str]) -> np.ndarray:
        """U(m | c_i, d_i) for every item and model, shape (n, M)."""
        return np.stack([self.success(c, d) - self.penalty for c, d in zip(y, diff)])

    # ------------------------------------------------------------ policies (return model index per item)
    def eu_route(self, P: np.ndarray, prior: Dict[str, float]) -> np.ndarray:
        return (P @ self.sbar(prior).T - self.penalty).argmax(1)

    def class_route(self, P: np.ndarray, prior: Dict[str, float]) -> np.ndarray:
        """Hard routing: argmax class, then the best model for that class (ignores router uncertainty)."""
        best = (self.sbar(prior) - self.penalty[:, None]).argmax(0)
        return best[P.argmax(1)]

    def escalate(self, choice: np.ndarray, P: np.ndarray, tau: float) -> np.ndarray:
        out = choice.copy()
        out[P.max(1) < tau] = self.names.index(self.fallback)
        return out

    # ------------------------------------------------------------ dynamic expert selection
    def expert_sets(self) -> List[Tuple[int, ...]]:
        M = len(self.names)
        return [(i,) for i in range(M)] + list(combinations(range(M), 2))

    def set_success(self, s: np.ndarray, E: Tuple[int, ...]) -> float:
        smax = max(s[i] for i in E)
        return float(smax + self.gamma * ((1 - np.prod([1 - s[i] for i in E])) - smax))

    def set_penalty(self, E: Tuple[int, ...]) -> float:
        return float(self.lam * self.cost[list(E)].sum() + self.mu * self.lat[list(E)].max())

    def dynamic_route(self, P: np.ndarray, prior: Dict[str, float]) -> List[Tuple[int, ...]]:
        """argmax_E sum_c p(c|x) s(E | c) - penalty(E), over singletons and pairs."""
        sb, sets = self.sbar(prior), self.expert_sets()
        V = np.array([[self.set_success(sb[:, c], E) for c in range(len(CLASSES))] for E in sets])  # (|sets|, K)
        pen = np.array([self.set_penalty(E) for E in sets])
        return [sets[j] for j in (P @ V.T - pen).argmax(1)]

    def set_oracle(self, y: np.ndarray, diff: Sequence[str]) -> List[Tuple[int, ...]]:
        sets = self.expert_sets()
        return [max(sets, key=lambda E: self.set_success(self.success(c, d), E) - self.set_penalty(E)) for c, d in zip(y, diff)]

    def evaluate_sets(self, sets: Sequence[Tuple[int, ...]], y: np.ndarray, diff: Sequence[str],
                      set_reference: bool = True) -> Dict[str, float]:
        if set_reference:
            ref = self.set_oracle(y, diff)
            best = np.array([self.set_success(self.success(c, d), E) - self.set_penalty(E) for E, c, d in zip(ref, y, diff)])
        else:
            best = self.true_utility(y, diff).max(1)
        succ = np.array([self.set_success(self.success(c, d), E) for E, c, d in zip(sets, y, diff)])
        pen = np.array([self.set_penalty(E) for E in sets])
        cost = np.array([self.cost[list(E)].sum() for E in sets])
        lat = np.array([self.lat[list(E)].max() for E in sets])
        u = succ - pen
        return {"utility": float(u.mean()), "regret": float((best - u).mean()), "success": float(succ.mean()),
                "cost_usd": float(cost.mean()), "latency_s": float(lat.mean()), "frac_multi": float(np.mean([len(E) > 1 for E in sets]))}

    def evaluate(self, choice: np.ndarray, y: np.ndarray, diff: Sequence[str]) -> Dict[str, float]:
        res = self.evaluate_sets([(int(m),) for m in choice], y, diff, set_reference=False)
        res.pop("frac_multi")
        res["model_share"] = {self.names[m]: float(np.mean(choice == m)) for m in range(len(self.names)) if np.any(choice == m)}
        return res

    def per_item_utility(self, choice: np.ndarray, y: np.ndarray, diff: Sequence[str]) -> np.ndarray:
        return self.true_utility(y, diff)[np.arange(len(y)), choice]

    def sample_reward(self, m: int, c: int, d: str, rng: np.random.Generator) -> float:
        """Realised bandit reward: Bernoulli(s) success minus the deterministic cost/latency penalty."""
        return float(rng.random() < self.success(c, d)[m]) - float(self.penalty[m])


def difficulty_prior(diffs: Sequence[str]) -> Dict[str, float]:
    n = max(1, len(diffs))
    return {d: sum(x == d for x in diffs) / n for d in DELTA}
