"""Cross-model error correction and iterative collaborative learning.

Each round r = 1..R over an unlabeled prompt pool U:
  1. Candidates: every peer samples n completions per prompt (temperature tau).
  2. Selection via `vincent.training.distill.cross_verify`: candidates ranked by (verifier OK, mean peer
     length-normalised log-likelihood). Two acceptance criteria:
       'verifier'  : programmatic checker (tasks.correct). Accepted labels are correct by construction.
       'consensus' : no checker; the "verifier" is agreement — a candidate is accepted iff it is the most frequent of
                     the pooled samples with frequency >= min_agree. Labels can be wrong (measured: precision).
  3. Each peer k fine-tunes on L ∪ A_r (labeled set + accepted pseudo-labels). A "correction" for k is an accepted
     label that k's own greedy answer got wrong (k learns a fix found by a peer).
Self-training baselines use the identical sample budget (one model, K*n samples per prompt) and acceptance rule, so
the only difference is *who* proposes and scores candidates. A plain baseline keeps fine-tuning on L only.
"""
from __future__ import annotations

from collections import Counter
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch.nn as nn

from vincent.training import tasks
from vincent.training.distill import cross_verify
from vincent.training.tinylm import generate

Pair = Tuple[str, str]


def accept(models: Sequence[nn.Module], prompts: Sequence[str], mode: str, n: int = 4, temperature: float = 0.8,
           min_agree: float = 0.5, seed: int = 0) -> Tuple[List[Pair], Dict[str, float]]:
    """Returns accepted (prompt, label) pairs and stats (accepted, precision vs ground truth)."""
    import torch
    torch.manual_seed(seed)
    if mode == "verifier":
        verify: Callable[[str, str], bool] = tasks.correct
    elif mode == "consensus":
        pooled: Dict[str, Counter] = {p: Counter() for p in prompts}
        for m in models:
            for p, cs in zip(prompts, generate(m, prompts, 6, temperature, n)):
                pooled[p].update(c.strip() for c in cs if c.strip())
        total = len(models) * n
        maj = {p: (c.most_common(1)[0] if c else ("", 0)) for p, c in pooled.items()}
        verify = lambda p, c: bool(maj[p][0]) and c.strip() == maj[p][0] and maj[p][1] / total >= min_agree  # noqa: E731
    else:
        raise ValueError(mode)
    torch.manual_seed(seed + 1)
    recs = cross_verify(models, prompts, verify=verify, n=n, temperature=temperature, max_new=6)
    acc = [(r["prompt"], str(r["chosen"]).strip()) for r in recs if r["verified"]]
    prec = sum(tasks.correct(p, c) for p, c in acc) / max(1, len(acc))
    return acc, {"accepted": len(acc), "precision": round(prec, 4), "coverage": round(len(acc) / max(1, len(prompts)), 4)}


def corrections(model: nn.Module, accepted: Sequence[Pair]) -> int:
    if not accepted:
        return 0
    outs = generate(model, [p for p, _ in accepted], 6, 0.0, 1)
    return sum(o[0].strip() != c for (_, c), o in zip(accepted, outs))


def run_rounds(peers: Sequence[nn.Module], labeled: Sequence[Pair], pool: Sequence[str], test: Sequence[Pair],
               finetune: Callable[[nn.Module, Sequence[Pair], int], None], evaluate: Callable[[nn.Module, Sequence[Pair]], List[int]],
               mode: Optional[str], collaborative: bool, rounds: int = 3, n: int = 4, seed: int = 0) -> Dict[str, object]:
    """mode=None -> plain fine-tuning on `labeled`. collaborative=False -> each peer self-trains alone with K*n samples.
    Returns per-round mean accuracy, per-round per-item scores, and acceptance stats."""
    K = len(peers)
    hist: List[Dict[str, object]] = []
    items0 = [evaluate(m, test) for m in peers]
    hist.append({"round": 0, "acc": sum(map(sum, items0)) / (K * len(test)), "items": [sum(c) / K for c in zip(*items0)]})
    for r in range(1, rounds + 1):
        rs = seed * 1000 + r
        stats: Dict[str, float] = {}
        if mode is None:
            per_peer = [list(labeled)] * K
        elif collaborative:
            acc, stats = accept(peers, pool, mode, n=n, seed=rs)
            stats["corrections"] = sum(corrections(m, acc) for m in peers) / K
            per_peer = [list(labeled) + acc] * K
        else:
            per_peer, agg = [], Counter()
            for k, m in enumerate(peers):
                acc, st = accept([m], pool, mode, n=n * K, seed=rs + 7 * k)
                st["corrections"] = corrections(m, acc)
                agg.update(st)
                per_peer.append(list(labeled) + acc)
            stats = {k: round(v / K, 4) for k, v in agg.items()}
        for k, m in enumerate(peers):
            finetune(m, per_peer[k], rs + k)
        items = [evaluate(m, test) for m in peers]
        hist.append({"round": r, "acc": sum(map(sum, items)) / (K * len(test)), "items": [sum(c) / K for c in zip(*items)], **stats})
    return {"rounds": hist}
