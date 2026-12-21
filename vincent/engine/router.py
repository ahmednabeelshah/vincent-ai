"""Trainable neural routing.

Router: one-hidden-layer MLP (or linear when hidden=0) over text embeddings, trained with cross-entropy +
L2 by mini-batch Adam in numpy. Outputs class probabilities; confidence = max prob; calibrated by temperature
scaling T fitted on a validation set (minimising NLL of softmax(z/T)). Supports online updates from feedback.
`ModelSelector` is a Thompson-sampling contextual bandit over (domain, model) with Beta posteriors and a
cost penalty: sample theta~Beta(a,b); pick argmax theta - lambda*cost. Both are CPU-cheap and testable.
`MoERouter` (token-level MoE gating) lives in vincent.training.moe (torch)."""
from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .embed import HashEmbedder


def softmax(z: np.ndarray, T: float = 1.0) -> np.ndarray:
    z = z / T
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


class NeuralRouter:
    def __init__(self, classes: Sequence[str], dim: int = 512, hidden: int = 64, seed: int = 0, embedder=None):
        self.classes, self.emb = list(classes), embedder or HashEmbedder(dim)
        self.dim, self.hidden, self.T = self.emb.dim, hidden, 1.0
        r = np.random.default_rng(seed)
        k = len(self.classes)
        if hidden:
            self.p = {"W1": r.normal(0, 1 / math.sqrt(self.dim), (self.dim, hidden)).astype(np.float32), "b1": np.zeros(hidden, np.float32),
                      "W2": r.normal(0, 1 / math.sqrt(hidden), (hidden, k)).astype(np.float32), "b2": np.zeros(k, np.float32)}
        else:
            self.p = {"W2": np.zeros((self.dim, k), np.float32), "b2": np.zeros(k, np.float32)}
        self._m = {n: np.zeros_like(v) for n, v in self.p.items()}
        self._v = {n: np.zeros_like(v) for n, v in self.p.items()}
        self._t = 0

    # forward / backward -------------------------------------------------------
    def _logits(self, X: np.ndarray, keep=False):
        if self.hidden:
            h = np.maximum(X @ self.p["W1"] + self.p["b1"], 0)
            z = h @ self.p["W2"] + self.p["b2"]
            return (z, h) if keep else z
        z = X @ self.p["W2"] + self.p["b2"]
        return (z, X) if keep else z

    def _step(self, X: np.ndarray, y: np.ndarray, lr: float, l2: float, w: Optional[np.ndarray] = None) -> float:
        z, h = self._logits(X, keep=True)
        P = softmax(z)
        n = len(y)
        sw = np.ones(n, np.float32) if w is None else w
        loss = float(-(sw * np.log(P[np.arange(n), y] + 1e-9)).mean())
        G = P.copy()
        G[np.arange(n), y] -= 1
        G *= (sw / n)[:, None]
        g = {"W2": h.T @ G + l2 * self.p["W2"], "b2": G.sum(0)}
        if self.hidden:
            dh = (G @ self.p["W2"].T) * (h > 0)
            g.update(W1=X.T @ dh + l2 * self.p["W1"], b1=dh.sum(0))
        self._t += 1
        for k, gr in g.items():          # Adam
            self._m[k] = 0.9 * self._m[k] + 0.1 * gr
            self._v[k] = 0.999 * self._v[k] + 0.001 * gr * gr
            mh, vh = self._m[k] / (1 - 0.9 ** self._t), self._v[k] / (1 - 0.999 ** self._t)
            self.p[k] -= (lr * mh / (np.sqrt(vh) + 1e-8)).astype(np.float32)
        return loss

    def fit(self, texts: Sequence[str], labels: Sequence[str], epochs: int = 40, lr: float = 5e-3, l2: float = 1e-4,
            batch: int = 64, seed: int = 0, val: Optional[Tuple[Sequence[str], Sequence[str]]] = None) -> Dict[str, List[float]]:
        X, y = self.emb.embed_many(list(texts)), np.array([self.classes.index(l) for l in labels])
        rng, hist = np.random.default_rng(seed), {"loss": []}
        for _ in range(epochs):
            idx = rng.permutation(len(y))
            hist["loss"].append(float(np.mean([self._step(X[b], y[b], lr, l2) for b in np.array_split(idx, max(1, len(y) // batch))])))
        if val:
            self.calibrate(*val)
        return hist

    def update(self, text: str, label: str, lr: float = 1e-2, reward: float = 1.0) -> float:
        """Online feedback step (reward-weighted cross-entropy on one example)."""
        return self._step(self.emb.embed_many([text]), np.array([self.classes.index(label)]), lr, 0.0, np.array([reward], np.float32))

    # inference ---------------------------------------------------------------
    def proba(self, texts: Sequence[str]) -> np.ndarray:
        return softmax(self._logits(self.emb.embed_many(list(texts))), self.T)

    def route(self, text: str) -> Tuple[str, float]:
        p = self.proba([text])[0]
        i = int(p.argmax())
        return self.classes[i], float(p[i])

    def calibrate(self, texts: Sequence[str], labels: Sequence[str]) -> float:
        z = self._logits(self.emb.embed_many(list(texts)))
        y = np.array([self.classes.index(l) for l in labels])
        best, bt = 1e18, 1.0
        for T in np.exp(np.linspace(math.log(.2), math.log(10), 60)):
            nll = -np.log(softmax(z, T)[np.arange(len(y)), y] + 1e-9).mean()
            if nll < best:
                best, bt = nll, float(T)
        self.T = bt
        return bt

    def accuracy(self, texts, labels) -> float:
        p = self.proba(texts).argmax(1)
        return float(np.mean([self.classes[i] == l for i, l in zip(p, labels)]))

    def save(self, path: Path) -> None:
        """Persist weights AND optimizer state (Adam moments, step count) so online updates resume exactly after a reload."""
        opt = {f"m_{k}": v for k, v in self._m.items()}
        opt.update({f"v_{k}": v for k, v in self._v.items()})
        np.savez(path, classes=json.dumps(self.classes), T=self.T, hidden=self.hidden, dim=self.dim, t=self._t, **self.p, **opt)

    @classmethod
    def load(cls, path: Path) -> "NeuralRouter":
        d = np.load(path, allow_pickle=False)
        hidden = int(d["hidden"])
        first = d["W1"] if hidden else d["W2"]
        dim = int(d["dim"]) if "dim" in d.files else int(first.shape[0])   # older files lack "dim": infer from the weights
        r = cls(json.loads(str(d["classes"])), dim=dim, hidden=hidden)
        r.p = {k: d[k] for k in r.p}
        r.T = float(d["T"])
        if "t" in d.files:                                                  # older files lack optimizer state: restart Adam
            r._t = int(d["t"])
            r._m = {k: d[f"m_{k}"] for k in r.p}
            r._v = {k: d[f"v_{k}"] for k in r.p}
        return r


def ece(conf: Sequence[float], correct: Sequence[bool], bins: int = 10) -> float:
    """Expected calibration error: sum_b (n_b/n)|acc_b - conf_b|."""
    conf, correct = np.asarray(conf), np.asarray(correct, float)
    tot = 0.0
    for b in range(bins):
        m = (conf > b / bins) & (conf <= (b + 1) / bins)
        if m.any():
            tot += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(tot)


class ModelSelector:
    """Thompson-sampling bandit: pick the model with best sampled success rate minus lambda * relative cost."""

    def __init__(self, models: Dict[str, float], lam: float = 0.1, seed: int = 0):
        self.cost, self.lam, self.rng = models, lam, random.Random(seed)
        self.ab: Dict[Tuple[str, str], List[float]] = {}

    def choose(self, domain: str, allowed: Optional[Sequence[str]] = None, explore: bool = True) -> str:
        best, bs = None, -1e9
        for m in allowed or self.cost:
            a, b = self.ab.get((domain, m), [1.0, 1.0])
            th = self.rng.betavariate(a, b) if explore else a / (a + b)
            s = th - self.lam * self.cost[m]
            if s > bs:
                best, bs = m, s
        return best

    def feedback(self, domain: str, model: str, success: bool) -> None:
        ab = self.ab.setdefault((domain, model), [1.0, 1.0])
        ab[0 if success else 1] += 1
