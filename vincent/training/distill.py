"""Multi-teacher distillation & collaborative learning.

Two teacher classes:
  LocalTeacher  - trainable-or-frozen torch model exposing logits (token-level KD possible).
  APITeacher    - FROZEN black-box (Databricks/other endpoint): only text. Used for sequence-level distillation; gated by
                  vincent.licensing (fail-closed). Calls run in parallel threads; answers are cross-verified by (a) the
                  objective verifier when available, (b) otherwise agreement among >= `min_agree` independent teachers.
Collaborative answer generation among TRAINABLE models (`cross_verify`): each peer proposes; every peer scores every
candidate by length-normalised log-likelihood; the winner maximises (verifier OK, mean peer score). Winners become labels
for mutual training (co-training), losers become DPO rejected samples.
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch

from .. import licensing
from . import algos
from .tinylm import collate, generate, seq_logprob


@dataclass
class APITeacher:
    name: str                                 # key in licenses.yaml
    fn: Callable[[str], str]                  # prompt -> completion text (frozen endpoint)


def collect_api_data(teachers: Sequence[APITeacher], prompts: Sequence[str], verify: Optional[Callable[[str, str], bool]] = None,
                     min_agree: int = 2, strict_license: bool = False, registry=None, workers: int = 8) -> Dict[str, object]:
    """Parallel teacher inference + cross-verification. Returns records and stats. Raises LicenseError before any call."""
    licensing.require_teachers([t.name for t in teachers], strict=strict_license, registry=registry)
    jobs = [(t, p) for p in prompts for t in teachers]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        outs = list(ex.map(lambda tp: tp[0].fn(tp[1]), jobs))
    by_prompt: Dict[str, List[Tuple[str, str]]] = {}
    for (t, p), o in zip(jobs, outs):
        by_prompt.setdefault(p, []).append((t.name, o))
    recs, stats = [], Counter()
    for p, answers in by_prompt.items():
        texts = [o.strip() for _, o in answers]
        if verify:
            good = [(n, o) for n, o in answers if verify(p, o.strip())]
            if good:
                recs.append({"prompt": p, "response": good[0][1].strip(), "teacher": good[0][0], "evidence": "verifier"})
                stats["verified"] += 1
            else:
                stats["rejected_unverified"] += 1
            continue
        top, cnt = Counter(texts).most_common(1)[0]
        if cnt >= min_agree:
            recs.append({"prompt": p, "response": top, "teacher": "consensus", "evidence": f"agree={cnt}/{len(texts)}"})
            stats["consensus"] += 1
        else:
            stats["rejected_no_agreement"] += 1
    return {"records": recs, "stats": dict(stats), "calls": len(jobs)}


def kd_loss_fn(teachers: Sequence[torch.nn.Module], T: float = 2.0, mode: str = "entropy", ce_weight: float = 0.0, static=None, tau: float = 1.0):
    """Trainer-compatible loss for token-level multi-teacher KD (teachers frozen, no grad)."""
    for t in teachers:
        t.eval()
        for p in t.parameters():
            p.requires_grad = False

    def fn(model, batch):
        ids, mask = batch
        sl = model(ids)[:, :-1]
        with torch.no_grad():
            tl = [t(ids)[:, :-1] for t in teachers]
        loss = algos.multi_teacher_kd_loss(sl, tl, mask[:, 1:], ids[:, 1:], T=T, mode=mode, tau=tau, static=static, ce_weight=ce_weight)
        return loss, {"kd": float(loss.detach())}
    return fn


def cross_verify(models: Sequence[torch.nn.Module], prompts: Sequence[str], verify: Optional[Callable[[str, str], bool]] = None,
                 n: int = 4, temperature: float = 0.8, max_new: int = 8) -> List[Dict[str, object]]:
    """Collaborative generation + cross-verification among trainable peers (see module docstring)."""
    cands: Dict[str, List[str]] = {p: [] for p in prompts}
    for m in models:
        for p, cs in zip(prompts, generate(m, prompts, max_new, temperature, n)):
            cands[p].extend(cs)
    out = []
    for p, cs in cands.items():
        uniq = sorted({c for c in cs if c.strip()})
        if not uniq:
            continue
        ids, mask = collate([(p, c) for c in uniq])
        with torch.no_grad():
            scores = torch.stack([seq_logprob(m, ids, mask) / mask[:, 1:].sum(-1).clamp_min(1) for m in models]).mean(0)
        ok = [bool(verify(p, c)) if verify else True for c in uniq]
        rank = sorted(range(len(uniq)), key=lambda i: (ok[i], float(scores[i])), reverse=True)
        best = rank[0]
        out.append({"prompt": p, "chosen": uniq[best], "verified": ok[best], "peer_score": float(scores[best]),
                    "rejected": next((uniq[i] for i in rank[::-1] if not ok[i] or i != best), None), "n_candidates": len(uniq),
                    "agreement": Counter(cs).most_common(1)[0][1] / len(cs)})
    return out
