"""TinyLM architecture search space, cached objective, population-based training, proxy-rank correlation.

Space (unit cube -> grid): d{16,32,48,64}, layers{1,2,3}, heads{1,2,4}, ff{32,64,128}, n_experts{0,2,4}, top_k{1,2}.
Objective: train on arithmetic ("+", 2-digit) for `steps` AdamW steps (fixed per-config seed => deterministic), score =
teacher-forced completion-token accuracy on held-out examples (smooth, cheap proxy for exact-match accuracy).
FLOPs (training) ~= 6 * active_params * tokens_seen; MoE active params scale the expert FFN by top_k/n_experts.
"""
from __future__ import annotations

import copy
import json
import random
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from vincent.training import tasks
from vincent.training.tinylm import TinyConfig, TinyLM, collate

GRID = {"d": [16, 32, 48, 64], "layers": [1, 2, 3], "heads": [1, 2, 4], "ff": [32, 64, 128], "n_experts": [0, 2, 4], "top_k": [1, 2]}
KEYS = list(GRID)
BS, TOK_PER_SEQ = 32, 12


def decode(x: Sequence[float]) -> Dict[str, int]:
    cfg = {k: GRID[k][min(int(np.clip(v, 0, 1 - 1e-9) * len(GRID[k])), len(GRID[k]) - 1)] for k, v in zip(KEYS, x)}
    if cfg["n_experts"] == 0:
        cfg["top_k"] = 1                      # canonical: top_k irrelevant for dense (dedupes cache keys)
    cfg["top_k"] = min(cfg["top_k"], max(cfg["n_experts"], 1))
    return cfg


def build(cfg: Dict[str, int], seed: int = 0) -> TinyLM:
    return TinyLM(TinyConfig(max_len=32, **cfg), seed=seed)


def n_params(cfg: Dict[str, int]) -> int:
    return sum(p.numel() for p in build(cfg).parameters())


def train_flops(cfg: Dict[str, int], steps: int) -> float:
    m = build(cfg)
    tot = sum(p.numel() for p in m.parameters())
    if cfg["n_experts"]:
        ex = sum(p.numel() for n, p in m.named_parameters() if (".up." in n or ".down." in n))
        tot -= ex * (1 - cfg["top_k"] / cfg["n_experts"])
    return 6.0 * tot * BS * TOK_PER_SEQ * steps


_DATA: Dict[str, list] = {}


def data():
    if not _DATA:
        _DATA["train"] = tasks.make("+", 800, seed=1)
        _DATA["test"] = tasks.make("+", 200, seed=2)
    return _DATA["train"], _DATA["test"]


@torch.no_grad()
def token_acc(model, pairs) -> float:
    model.eval()
    ids, m = collate(pairs, 32)
    pred = model(ids)[:, :-1].argmax(-1)
    ok = ((pred == ids[:, 1:]).float() * m[:, 1:]).sum() / m[:, 1:].sum()
    model.train()
    return float(ok)


def make_opt(model, lr: float, wd: float):
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)


def train_steps(model, opt, steps: int, rng: random.Random, lr: Optional[float] = None, wd: Optional[float] = None) -> None:
    train, _ = data()
    for g in opt.param_groups:
        g["lr"] = lr if lr is not None else g["lr"]
        g["weight_decay"] = wd if wd is not None else g["weight_decay"]
    model.train()
    for _ in range(steps):
        ids, mask = collate(rng.sample(train, BS), 32)
        logits = model(ids)[:, :-1]
        ce = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1), reduction="none").view_as(mask[:, 1:])
        loss = (ce * mask[:, 1:]).sum() / mask[:, 1:].sum()
        aux = getattr(model, "aux_loss", None)
        if aux is not None and model.c.n_experts:
            loss = loss + model.c.aux_coef * aux
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()


def evaluate(cfg: Dict[str, int], steps: int, lr: float = 3e-3, wd: float = 0.0, seed: int = 0) -> float:
    torch.manual_seed(seed)
    model = build(cfg, seed)
    train_steps(model, make_opt(model, lr, wd), steps, random.Random(seed), lr, wd)
    return token_acc(model, data()[1])


class CachedObjective:
    """Counts only cache misses; JSONL log makes searches resumable (re-running costs zero training)."""

    def __init__(self, path: Optional[Path] = None, steps: int = 150):
        self.path, self.steps, self.cache, self.calls = path, steps, {}, 0
        if path and Path(path).exists():
            for line in Path(path).read_text().splitlines():
                r = json.loads(line)
                self.cache[self._key(r["config"], r["steps"])] = r

    @staticmethod
    def _key(cfg, steps):
        return json.dumps([cfg, steps], sort_keys=True)

    def record(self, cfg: Dict[str, int], steps: Optional[int] = None) -> dict:
        steps = steps or self.steps
        k = self._key(cfg, steps)
        if k not in self.cache:
            r = {"config": cfg, "steps": steps, "acc": evaluate(cfg, steps), "params": n_params(cfg), "flops": train_flops(cfg, steps)}
            self.cache[k] = r
            self.calls += 1
            if self.path:
                Path(self.path).parent.mkdir(parents=True, exist_ok=True)
                with open(self.path, "a") as f:
                    f.write(json.dumps(r) + "\n")
        return self.cache[k]

    def loss(self, x) -> float:            # minimisation interface for bo.py
        return -self.record(decode(x))["acc"]


def spearman(a: Sequence[float], b: Sequence[float]) -> float:
    ra, rb = np.argsort(np.argsort(a)).astype(float), np.argsort(np.argsort(b)).astype(float)
    if ra.std() == 0 or rb.std() == 0:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def pbt(cfg: Dict[str, int], pop: int = 4, rounds: int = 4, steps_per_round: int = 40, seed: int = 0, exploit: bool = True,
        lr_range=(3e-4, 1e-2)) -> dict:
    """Population-based training (Jaderberg et al. 2017). Each round: train every member `steps_per_round`, then the bottom
    quartile copies weights (+ lr/wd) of a random top-quartile member (exploit) and perturbs lr,wd by x{0.8,1.25} (explore).
    exploit=False gives the identical-compute independent-members control."""
    rng = random.Random(seed)
    import math
    members = []
    for i in range(pop):
        torch.manual_seed(seed * 100 + i)
        m = build(cfg, seed * 100 + i)
        lr = math.exp(rng.uniform(math.log(lr_range[0]), math.log(lr_range[1])))
        members.append({"m": m, "lr": lr, "wd": rng.choice([0.0, 0.01, 0.1]), "rng": random.Random(seed * 100 + i), "opt": None})
        members[-1]["opt"] = make_opt(m, lr, members[-1]["wd"])
    hist = []
    for r in range(rounds):
        for mb in members:
            train_steps(mb["m"], mb["opt"], steps_per_round, mb["rng"], mb["lr"], mb["wd"])
            mb["score"] = token_acc(mb["m"], data()[1])
        hist.append(max(mb["score"] for mb in members))
        if exploit and r < rounds - 1:
            order = sorted(range(pop), key=lambda i: members[i]["score"])
            q = max(1, pop // 4)
            for lo in order[:q]:
                src = members[rng.choice(order[-q:])]
                dst = members[lo]
                dst["m"].load_state_dict(copy.deepcopy(src["m"].state_dict()))
                dst["lr"] = float(np.clip(src["lr"] * rng.choice([0.8, 1.25]), *lr_range))
                dst["wd"] = max(0.0, src["wd"] * rng.choice([0.8, 1.25]))
                dst["opt"] = make_opt(dst["m"], dst["lr"], dst["wd"])
    best = max(members, key=lambda mb: mb["score"])
    return {"best": best["score"], "history": hist, "final_lr": best["lr"]}
