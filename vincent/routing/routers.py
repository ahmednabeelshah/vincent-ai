"""Intent routers compared in ws_routing. All expose ``proba(texts) -> (n, K)`` over ``dataset.CLASSES``.

* ``RegexRouter``      - wraps ``orchestrator.classify_intent`` (unchanged); one-hot output. ``margin`` exposes the
  weighted-signal score gap (top minus runner-up) as a zero-cost confidence for cascades.
* ``NeuralRouterAdapter`` - wraps ``vincent.engine.router.NeuralRouter`` (hash embedding + MLP), unchanged.
* ``LogRegRouter``     - multinomial logistic regression on char n-gram TF-IDF:
  min_W  -1/n sum_i log softmax(W x_i + b)_{y_i} + (1/(2Cn)) ||W||^2, solved by L-BFGS (convex => seed-free).
* ``KNNRouter``        - cosine k-NN on the same TF-IDF; p(c|x) ∝ eps + sum_{j in N_k(x), y_j=c} exp(cos(x,x_j)/tau).
* ``ByteTransformerRouter`` - 2-layer bidirectional transformer encoder over UTF-8 bytes (works for Urdu/Arabic/CJK,
  unlike the ASCII-only TinyLM tokenizer), mean-pooled, linear head, AdamW cross-entropy.
* ``EnsembleRouter``   - weighted arithmetic mean of member probabilities (linear opinion pool).
* ``CascadeRouter``    - multi-stage: stage i answers iff its confidence >= tau_i, else escalate to stage i+1.

Calibration: ``fit_temperature`` picks T minimising dev NLL of softmax(log p / T) (temperature scaling on
log-probabilities, valid for any probabilistic router)."""
from __future__ import annotations

import math
import os
import re
import time
from collections import Counter
from typing import Callable, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize

from .dataset import CLASSES

K = len(CLASSES)
EPS = 1e-9


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def labels_to_idx(labels: Sequence[str]) -> np.ndarray:
    return np.array([CLASSES.index(l) for l in labels])


def fit_temperature(P: np.ndarray, y: np.ndarray) -> float:
    """argmin_T NLL(softmax(log P / T)) over a log grid; T>1 softens over-confident routers."""
    L = np.log(P + EPS)
    best, bt = float("inf"), 1.0
    for T in np.exp(np.linspace(math.log(0.1), math.log(10), 80)):
        nll = -np.log(_softmax(L / T)[np.arange(len(y)), y] + EPS).mean()
        if nll < best:
            best, bt = nll, float(T)
    return bt


def apply_temperature(P: np.ndarray, T: float) -> np.ndarray:
    return P if T == 1.0 else _softmax(np.log(P + EPS) / T)


class Router:
    """Base: subclasses implement ``_proba``; ``T`` is an optional post-hoc temperature."""
    name = "router"
    T = 1.0

    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> "Router":
        return self

    def _proba(self, texts: Sequence[str]) -> np.ndarray:
        raise NotImplementedError

    def proba(self, texts: Sequence[str]) -> np.ndarray:
        return apply_temperature(self._proba(texts), self.T)

    def predict(self, texts: Sequence[str]) -> List[str]:
        return [CLASSES[i] for i in self.proba(texts).argmax(1)]

    def calibrate(self, texts: Sequence[str], labels: Sequence[str]) -> float:
        self.T = 1.0
        self.T = fit_temperature(self._proba(texts), labels_to_idx(labels))
        return self.T


# ------------------------------------------------------------------ features
class CharTfidf:
    """Sublinear-TF, smoothed-IDF, L2-normalised TF-IDF over word-bounded char n-grams (n in [lo, hi]) + words.
    tfidf(t, x) = (1 + log tf(t, x)) * (1 + log((1 + N) / (1 + df(t)))). Char n-grams make it script-agnostic."""

    def __init__(self, lo: int = 2, hi: int = 4, min_df: int = 1):
        self.lo, self.hi, self.min_df = lo, hi, min_df
        self.vocab: Dict[str, int] = {}
        self.idf = np.zeros(0)

    def _grams(self, text: str) -> Counter:
        t = text.lower()
        words = re.findall(r"\w+|[^\w\s]", t)
        c = Counter("w:" + w for w in words)
        for w in words:
            p = f" {w} "
            for n in range(self.lo, self.hi + 1):
                c.update(p[i:i + n] for i in range(max(0, len(p) - n + 1)))
        return c

    def fit(self, texts: Sequence[str]) -> "CharTfidf":
        df: Counter = Counter()
        for t in texts:
            df.update(self._grams(t).keys())
        terms = sorted(g for g, d in df.items() if d >= self.min_df)
        self.vocab = {g: i for i, g in enumerate(terms)}
        self.idf = np.array([1 + math.log((1 + len(texts)) / (1 + df[g])) for g in terms])
        return self

    def transform(self, texts: Sequence[str]) -> sp.csr_matrix:
        rows, cols, vals = [], [], []
        for r, t in enumerate(texts):
            for g, tf in self._grams(t).items():
                j = self.vocab.get(g)
                if j is not None:
                    rows.append(r), cols.append(j), vals.append((1 + math.log(tf)) * self.idf[j])
        X = sp.csr_matrix((vals, (rows, cols)), shape=(len(texts), len(self.vocab)))
        n = np.sqrt(np.asarray(X.multiply(X).sum(1)).ravel())
        return sp.diags(1 / np.maximum(n, EPS)) @ X


# ------------------------------------------------------------------ baselines
class RegexRouter(Router):
    name = "regex_classify_intent"

    def __init__(self):
        import orchestrator  # imported lazily: read-only use of the production router
        self._orc = orchestrator

    def _proba(self, texts: Sequence[str]) -> np.ndarray:
        P = np.zeros((len(texts), K))
        for i, t in enumerate(texts):
            P[i, CLASSES.index(self._orc.classify_intent(t))] = 1.0
        return P

    def margin(self, text: str) -> float:
        """Top-minus-second weighted signal score (0 when no regex fires => the length fallback decided)."""
        s = sorted((sum(w for rx, w in sig if rx.search(text[:4000])) for sig in self._orc._SIGNALS.values()), reverse=True)
        return float(s[0] - s[1])


class NeuralRouterAdapter(Router):
    name = "neural_router_hash_mlp"

    def __init__(self, seed: int = 0, hidden: int = 64, epochs: int = 60):
        from vincent.engine.router import NeuralRouter
        self.nr = NeuralRouter(CLASSES, dim=1024, hidden=hidden, seed=seed)
        self.seed, self.epochs = seed, epochs

    def fit(self, texts, labels):
        self.nr.fit(texts, labels, epochs=self.epochs, seed=self.seed)
        return self

    def _proba(self, texts):
        return self.nr.proba(texts)


class LogRegRouter(Router):
    name = "logreg_char_tfidf"

    def __init__(self, C: float = 10.0, feats: Optional[CharTfidf] = None):
        self.C, self.feats = C, feats or CharTfidf()
        self.W = self.b = None

    def fit(self, texts, labels):
        X = self.feats.fit(texts).transform(texts)
        y = labels_to_idx(labels)
        n, d = X.shape
        Y = np.eye(K)[y]
        lam = 1.0 / (self.C * n)

        def f(w):
            W, b = w[:d * K].reshape(d, K), w[d * K:]
            P = _softmax(np.asarray(X @ W) + b)
            loss = -np.log(P[np.arange(n), y] + EPS).mean() + 0.5 * lam * (W * W).sum()
            G = (P - Y) / n
            return loss, np.concatenate([(X.T @ G + lam * W).ravel(), G.sum(0)])

        res = minimize(f, np.zeros(d * K + K), jac=True, method="L-BFGS-B", options={"maxiter": 300})
        self.W, self.b = res.x[:d * K].reshape(d, K), res.x[d * K:]
        return self

    def _proba(self, texts):
        return _softmax(np.asarray(self.feats.transform(texts) @ self.W) + self.b)


class KNNRouter(Router):
    name = "knn_char_tfidf"

    def __init__(self, k: int = 7, tau: float = 0.1, eps: float = 0.02):
        self.k, self.tau, self.eps, self.feats = k, tau, eps, CharTfidf()

    def fit(self, texts, labels):
        self.X = self.feats.fit(texts).transform(texts)
        self.y = labels_to_idx(labels)
        return self

    def _proba(self, texts):
        S = np.asarray((self.feats.transform(texts) @ self.X.T).todense())
        P = np.full((len(texts), K), self.eps)
        for i in range(len(texts)):
            nn = np.argsort(-S[i])[:self.k]
            np.add.at(P[i], self.y[nn], np.exp(S[i, nn] / self.tau))
        return P / P.sum(1, keepdims=True)


class ByteTransformerRouter(Router):
    name = "byte_transformer"

    def __init__(self, seed: int = 0, d: int = 64, layers: int = 2, heads: int = 4, max_len: int = 192,
                 epochs: int = 30, lr: float = 2e-3, bs: int = 32):
        import torch
        torch.set_num_threads(1)
        self.torch, self.seed, self.max_len, self.epochs, self.lr, self.bs = torch, seed, max_len, epochs, lr, bs
        nn = torch.nn
        torch.manual_seed(seed)

        class Enc(nn.Module):
            def __init__(s):
                super().__init__()
                s.emb, s.pos = nn.Embedding(257, d, padding_idx=0), nn.Embedding(max_len, d)
                layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.1, batch_first=True, norm_first=True)
                s.enc, s.head = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False), nn.Linear(d, K)

            def forward(s, ids):
                pad = ids == 0
                h = s.enc(s.emb(ids) + s.pos.weight[:ids.shape[1]], src_key_padding_mask=pad)
                m = (~pad).float().unsqueeze(-1)
                return s.head((h * m).sum(1) / m.sum(1).clamp(min=1))

        self.net = Enc()

    def _ids(self, texts):
        b = [list(t.encode("utf-8")[:self.max_len]) for t in texts]
        L = max(1, max(map(len, b)))
        return self.torch.tensor([[x + 1 for x in s] + [0] * (L - len(s)) for s in b])

    def fit(self, texts, labels):
        torch = self.torch
        y = torch.tensor(labels_to_idx(labels))
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=0.01)
        g = torch.Generator().manual_seed(self.seed)
        self.net.train()
        for _ in range(self.epochs):
            for idx in torch.randperm(len(texts), generator=g).split(self.bs):
                loss = torch.nn.functional.cross_entropy(self.net(self._ids([texts[i] for i in idx])), y[idx])
                opt.zero_grad(), loss.backward(), opt.step()
        self.net.eval()
        return self

    def _proba(self, texts):
        with self.torch.no_grad():
            return self.torch.softmax(self.net(self._ids(list(texts))), -1).double().numpy()


class EnsembleRouter(Router):
    name = "ensemble"

    def __init__(self, members: Sequence[Router], weights: Optional[Sequence[float]] = None):
        self.members = list(members)
        w = np.ones(len(members)) if weights is None else np.asarray(weights, float)
        self.w = w / w.sum()

    def _proba(self, texts):
        return sum(w * m.proba(texts) for w, m in zip(self.w, self.members))


class CascadeRouter:
    """Multi-stage routing. ``stages`` = [(name, conf_fn(texts)->(P, conf), tau)]; last tau ignored.
    Returns predictions plus the stage index each query was answered at (to compute average compute/latency)."""

    def __init__(self, stages: Sequence[Tuple[str, Callable[[Sequence[str]], Tuple[np.ndarray, np.ndarray]], float]]):
        self.stages = list(stages)

    def route(self, texts: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
        n = len(texts)
        P, stage = np.zeros((n, K)), np.full(n, -1)
        todo = np.arange(n)
        for s, (_, fn, tau) in enumerate(self.stages):
            if not len(todo):
                break
            Ps, conf = fn([texts[i] for i in todo])
            last = s == len(self.stages) - 1
            take = np.ones(len(todo), bool) if last else conf >= tau
            P[todo[take]], stage[todo[take]] = Ps[take], s
            todo = todo[~take]
        return P, stage


def time_per_decision(fn: Callable[[Sequence[str]], object], texts: Sequence[str], reps: int = 1) -> Dict[str, float]:
    """Single-query latency (median µs, calling fn one text at a time) and batched throughput (decisions/s)."""
    lat = []
    for t in texts:
        t0 = time.perf_counter()
        fn([t])
        lat.append((time.perf_counter() - t0) * 1e6)
    t0 = time.perf_counter()
    for _ in range(reps):
        fn(list(texts))
    thr = reps * len(texts) / max(time.perf_counter() - t0, 1e-9)
    return {"latency_us_median": float(np.median(lat)), "latency_us_p95": float(np.percentile(lat, 95)), "throughput_per_s": float(thr)}
