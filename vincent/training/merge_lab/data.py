"""Leak-free task splits and fast evaluation for merge experiments.

The repo's `tasks.make(op, n, seed)` samples operand pairs uniformly from [0, hi]^2 (961 pairs for hi=30), so a 4000-example
training set covers ~98% of all pairs and "held-out" prompts are mostly seen in training. Merge research needs three
disjoint splits (train / dev for merge-hyper-parameter search / test for the final report), so operand pairs are partitioned
by a hash that ignores the operator: a given (a, b) is in the same split for every op.

Fast metric: `teacher_forced` scores a prompt as correct iff, given the gold prefix, argmax predicts every gold completion
token AND the EOS token. That is exactly the condition under which greedy decoding emits the gold string followed by EOS,
so it equals greedy exact match (gold strings contain no whitespace, so `strip()` in the checker cannot rescue a different
output). It costs one batched forward instead of one per generated token, which makes searching hundreds of merge
candidates affordable on CPU. Final reported numbers are re-measured with real generation (`gen_accuracy`).
"""
from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn.functional as F

from .. import algos, tasks
from ..tinylm import collate

Pair = Tuple[str, str]
OPS = ("+", "-", "*")


def _bucket(a: int, b: int) -> float:
    h = hashlib.sha256(f"{a},{b}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2 ** 64


def split_of(a: int, b: int, dev_frac: float = 0.12, test_frac: float = 0.18) -> str:
    u = _bucket(a, b)
    return "test" if u < test_frac else ("dev" if u < test_frac + dev_frac else "train")


@dataclass(frozen=True)
class Splits:
    """All (prompt, answer) examples of one op, partitioned by operand pair."""
    train: Tuple[Pair, ...]
    dev: Tuple[Pair, ...]
    test: Tuple[Pair, ...]


def op_splits(op: str, hi: int = 30) -> Splits:
    parts: Dict[str, List[Pair]] = {"train": [], "dev": [], "test": []}
    for a in range(hi + 1):
        for b in range(hi + 1):
            parts[split_of(a, b)].append((f"{a}{op}{b}=", str(tasks.OPS[op](a, b))))
    return Splits(tuple(parts["train"]), tuple(parts["dev"]), tuple(parts["test"]))


def subset(pairs: Sequence[Pair], n: int, seed: int) -> List[Pair]:
    """n distinct examples (or all of them if n >= len), deterministic in `seed`."""
    lst = list(pairs)
    random.Random(seed).shuffle(lst)
    return lst[:n]


@torch.no_grad()
def teacher_forced(model, pairs: Sequence[Pair]) -> Tuple[float, float]:
    """(exact-match accuracy, mean per-token NLL over completion+EOS tokens) under teacher forcing; one forward pass."""
    if not pairs:
        return 0.0, 0.0
    was = model.training
    model.eval()
    ids, mask = collate(pairs)
    logits = model(ids)[:, :-1].float()
    tgt, m = ids[:, 1:], mask[:, 1:]
    ok = (logits.argmax(-1) == tgt) | (m == 0)
    nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), reduction="none").view_as(m)
    model.train(was)
    return float(ok.all(-1).float().mean()), float((nll * m).sum() / m.sum())


def gen_accuracy(model, pairs: Sequence[Pair]) -> float:
    """Real greedy-generation exact-match accuracy (the repo's `algos.accuracy`)."""
    return algos.accuracy(model, list(pairs), tasks.correct)


def eval_tasks(model, sets: Dict[str, Sequence[Pair]], generate: bool = False) -> Dict[str, float]:
    """Accuracy per task name. `generate=True` uses real decoding (final reports), else teacher forcing (search)."""
    return {k: (gen_accuracy(model, v) if generate else teacher_forced(model, v)[0]) for k, v in sets.items()}


def eval_nll(model, sets: Dict[str, Sequence[Pair]]) -> Dict[str, float]:
    return {k: teacher_forced(model, v)[1] for k, v in sets.items()}
