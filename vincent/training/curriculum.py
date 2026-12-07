"""Automated curriculum + iterative weakness-targeted training.

Difficulty curriculum: pacing function g(t) in (0,1] = min(1, g0 + (1-g0) t/T_ramp); at step t sample only from items whose
difficulty rank percentile <= g(t) (easy-first), mixed with a replay fraction of the hard tail.
Weakness targeting: after each round measure per-domain error e_d (verifier-based); next round's sampling distribution is
p_d ∝ (e_d + floor)^gamma, i.e. spend compute where the model is weakest (a softmax-free, bounded variant of hard-example mining).
"""
from __future__ import annotations

import random
from typing import Callable, Dict, List, Sequence, Tuple


def pacing(step: int, ramp: int, g0: float = 0.3) -> float:
    return min(1.0, g0 + (1 - g0) * step / max(1, ramp))


def curriculum_batch_fn(items: Sequence[Tuple[object, float]], bs: int, ramp: int, collate: Callable, seed: int = 0, replay: float = 0.1):
    """items: (example, difficulty). Returns a pure function step -> batch."""
    order = sorted(items, key=lambda t: t[1])
    ex = [e for e, _ in order]

    def f(step: int):
        rng = random.Random(seed * 7919 + step)
        hi = max(bs, int(len(ex) * pacing(step, ramp)))
        pool = ex[:hi]
        k_replay = int(bs * replay)
        batch = rng.sample(pool, min(bs - k_replay, len(pool))) + rng.sample(ex, k_replay)
        return collate(batch)
    return f


def weakness_weights(errors: Dict[str, float], gamma: float = 1.0, floor: float = 0.05) -> Dict[str, float]:
    raw = {d: (e + floor) ** gamma for d, e in errors.items()}
    z = sum(raw.values())
    return {d: v / z for d, v in raw.items()}


def mix_sample(pools: Dict[str, Sequence], weights: Dict[str, float], n: int, seed: int) -> List:
    rng = random.Random(seed)
    doms = list(pools)
    out = []
    for d, c in zip(doms, _largest_remainder([weights[d] for d in doms], n)):
        out += rng.sample(list(pools[d]), min(c, len(pools[d])))
    rng.shuffle(out)
    return out


def _largest_remainder(ws: Sequence[float], n: int) -> List[int]:
    raw = [w * n for w in ws]
    base = [int(r) for r in raw]
    for i in sorted(range(len(ws)), key=lambda i: raw[i] - base[i], reverse=True)[: n - sum(base)]:
        base[i] += 1
    return base


def weakness_loop(train_round: Callable[[Dict[str, float], int], None], evaluate: Callable[[], Dict[str, float]], rounds: int,
                  gamma: float = 1.0, log: Callable = print) -> List[Dict[str, object]]:
    """train_round(domain_weights, round_idx) trains one round; evaluate() -> per-domain accuracy."""
    hist = []
    accs = evaluate()
    for r in range(rounds):
        w = weakness_weights({d: 1 - a for d, a in accs.items()}, gamma)
        train_round(w, r)
        accs = evaluate()
        hist.append({"round": r, "weights": w, "acc": dict(accs), "min_acc": min(accs.values())})
        log(hist[-1])
    return hist
