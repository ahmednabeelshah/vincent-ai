"""Which examples to train on, and in what order: difficulty curriculum and pool-based active learning.

Curriculum (easy -> hard by operand size): difficulty(a op b) = max(a, b). Uses the existing pacing schedule
`vincent.training.curriculum.curriculum_batch_fn`: at step t sample from the easiest g(t) fraction of the data,
g(t) = min(1, g0 + (1-g0) t / T_ramp), plus a 10% replay of the full set. Baseline: uniform random batches.

Active learning (pool-based, batch mode, equal label budget): start from `init` random labelled examples, then for
each round score the unlabelled pool with an acquisition function, label the top-`per_round`, and continue training on
all labels so far. Acquisition functions (higher = more informative), all on the greedy answer y_hat = (y_1..y_L):
  entropy       mean_t H(p(. | x, y_<t))                                  (predictive token entropy)
  margin        -min_t [p_(1)(t) - p_(2)(t)]                              (smallest top-1/top-2 gap; Scheffer et al. 2001)
  disagreement  vote entropy  -sum_a c_a/k log(c_a/k)  over k sampled answers at T=1  (query-by-committee with MC
                samples as the committee; Seung et al. 1992)
  random        uniform (the baseline)
"""
from __future__ import annotations

import math
import random
from collections import Counter
from typing import Callable, Dict, List, Sequence, Tuple

import torch

from .. import algos
from ..curriculum import curriculum_batch_fn
from ..tinylm import collate, generate
from .core import train_loop

ACQUISITIONS = ("random", "entropy", "margin", "disagreement")


def difficulty(prompt: str) -> float:
    for o in "+*-":
        i = prompt.find(o, 1)
        if i > 0:
            return float(max(int(prompt[:i]), int(prompt[i + 1:-1])))
    raise ValueError(prompt)


def train_order(model, data: Sequence[Tuple[str, str]], order: str, steps: int, lr: float = 3e-3, bs: int = 64, seed: int = 0,
                g0: float = 0.2, ramp_frac: float = 0.6) -> None:
    """order: 'random' | 'curriculum' (easy-first) | 'anti' (hard-first, same pacing on reversed difficulty)."""
    data = list(data)
    if order == "random":
        def bf(s):
            return collate(random.Random(seed * 1_000_003 + s).sample(data, bs))
    else:
        sign = 1.0 if order == "curriculum" else -1.0
        bf = curriculum_batch_fn([(e, sign * difficulty(e[0])) for e in data], bs, int(steps * ramp_frac), collate, seed=seed)
    train_loop(model, lambda s: algos.sft_loss(model, *bf(s)), steps, lr)


@torch.no_grad()
def acquisition_scores(model, prompts: Sequence[str], kind: str, seed: int = 0, k: int = 6, max_new: int = 6) -> List[float]:
    if kind == "random":
        rng = random.Random(seed)
        return [rng.random() for _ in prompts]
    if kind == "disagreement":
        outs = generate(model, prompts, max_new, 1.0, k, torch.Generator().manual_seed(seed))
        sc = []
        for cs in outs:
            cnt = Counter(c.strip() for c in cs)
            sc.append(-sum(v / k * math.log(v / k) for v in cnt.values()))
        return sc
    greedy = [o[0] for o in generate(model, prompts, max_new, 0.0, 1)]
    ids, mask = collate(list(zip(prompts, greedy)))
    was = model.training
    model.eval()
    probs = torch.softmax(model(ids)[:, :-1].float(), -1)
    model.train(was)
    m = mask[:, 1:]
    if kind == "entropy":
        H = -(probs * torch.log(probs.clamp_min(1e-12))).sum(-1)
        return ((H * m).sum(-1) / m.sum(-1).clamp_min(1)).tolist()
    if kind == "margin":
        top2 = probs.topk(2, -1).values
        gap = (top2[..., 0] - top2[..., 1]).masked_fill(m == 0, float("inf"))
        return (-gap.min(-1).values).tolist()
    raise ValueError(kind)


def active_learning(model, pool: Sequence[Tuple[str, str]], kind: str, init: int, per_round: int, rounds: int,
                    steps_per_round: int, lr: float = 3e-3, bs: int = 64, seed: int = 0,
                    eval_fn: Callable[[torch.nn.Module], float] | None = None) -> Dict[str, object]:
    """Trains `model` in place. Total labels = init + rounds*per_round; total steps = (rounds+1)*steps_per_round for
    every acquisition function (equal budget and compute). Returns labelled prompts and the per-round eval curve."""
    pool = list(pool)
    rng = random.Random(seed)
    idx = list(range(len(pool)))
    rng.shuffle(idx)
    labelled = set(idx[:init])
    curve = []
    for r in range(rounds + 1):
        lab = [pool[i] for i in sorted(labelled)]
        def fn(s, lab=lab, r=r):
            rr = random.Random(seed * 1_000_003 + r * 10_007 + s)
            return algos.sft_loss(model, *collate(rr.sample(lab, min(bs, len(lab)))))
        train_loop(model, fn, steps_per_round, lr, warmup=10 if r == 0 else 1)
        if eval_fn:
            curve.append(eval_fn(model))
        if r == rounds:
            break
        cand = [i for i in range(len(pool)) if i not in labelled]
        sc = acquisition_scores(model, [pool[i][0] for i in cand], kind, seed=seed * 31 + r)
        order = sorted(range(len(cand)), key=lambda j: -sc[j])
        labelled.update(cand[j] for j in order[:per_round])
    return {"labelled": [pool[i] for i in sorted(labelled)], "curve": curve}
