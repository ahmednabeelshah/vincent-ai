"""Sampling, process-level verification and verified-experience selection for the stand-in testbed.

Key finding that motivates `process_verified`: the learning-core `verify` checks only the final
answer, so a generation with a wrong scratchpad but a lucky final number passes. Anything that
re-enters training must pass the strict process check instead.
"""
from __future__ import annotations

import random
from typing import Dict, List, Sequence

import torch

from vincent.learning_core import tasks as T
from vincent.learning_core.encoding import Encoder, encode_text
from vincent.learning_core.train import max_new_for


def process_verified(task: T.Task, text: str, mode: str) -> bool:
    """Strict check: final answer AND the full audited scratchpad must equal the canonical rendering."""
    return text.strip() == T.render_response(task, mode).strip()


@torch.no_grad()
def sample_generate(model, enc: Encoder, tasks: Sequence[T.Task], max_new: int, *, temperature: float,
                    seed: int, batch: int = 96, prefixes: Sequence[str] | None = None) -> List[str]:
    """Batched temperature sampling; rows grouped by prompt length so no padding is needed.

    `prefixes` forces an already verified response prefix (backtracking): the model continues from it and the
    returned text is prefix + continuation."""
    model.eval()
    gen_rng = torch.Generator().manual_seed(seed)
    prompts = [enc.prompt_ids(t) for t in tasks]
    if prefixes is not None:
        prompts = [p + (encode_text(enc.tok, px, enc.enc) if px else []) for p, px in zip(prompts, prefixes)]
    order = sorted(range(len(tasks)), key=lambda i: len(prompts[i]))
    out: List[str] = [""] * len(tasks)
    i = 0
    while i < len(order):
        j = i
        while j < len(order) and j - i < batch and len(prompts[order[j]]) == len(prompts[order[i]]):
            j += 1
        idx = order[i:j]
        cur = torch.tensor([prompts[k] for k in idx])
        gen = [[] for _ in idx]
        done = [False] * len(idx)
        for _ in range(max_new):
            if cur.shape[1] >= model.max_seq_len:
                break
            probs = torch.softmax(model(cur)["logits"][:, -1] / temperature, -1)
            nxt = torch.multinomial(probs, 1, generator=gen_rng)[:, 0]
            for r, tok_id in enumerate(nxt.tolist()):
                if not done[r]:
                    gen[r].append(tok_id)
                    done[r] = tok_id in enc.stop
            cur = torch.cat([cur, nxt[:, None]], 1)
            if all(done):
                break
        for r, k in enumerate(idx):
            out[k] = ((prefixes[k] if prefixes is not None else "") + enc.tok.decode(gen[r], skip_special_tokens=True))
        i = j
    return out


def pass_at_k(model, enc: Encoder, tasks: Sequence[T.Task], k: int, *, temperature: float, seed: int,
              greedy_texts: Sequence[str]) -> Dict[str, float]:
    """Verify-and-resample capability: greedy first, then up to k-1 samples, accepted only if the strict
    process verifier passes. This is agentic (verifier-assisted) accuracy, reported separately from
    neural greedy accuracy."""
    mn = max_new_for(enc, tasks)
    solved = [process_verified(t, g, enc.resp_mode) for t, g in zip(tasks, greedy_texts)]
    final_only = [T.verify(t, g, enc.resp_mode) for t, g in zip(tasks, greedy_texts)]
    for s in range(k - 1):
        todo = [i for i, ok in enumerate(solved) if not ok]
        if not todo:
            break
        texts = sample_generate(model, enc, [tasks[i] for i in todo], mn, temperature=temperature, seed=seed + s)
        for i, x in zip(todo, texts):
            if process_verified(tasks[i], x, enc.resp_mode):
                solved[i] = True
    n = len(tasks)
    return {"greedy_process_em": sum(process_verified(t, g, enc.resp_mode) for t, g in zip(tasks, greedy_texts)) / n,
            "greedy_final_only_em": sum(final_only) / n,
            f"verified_pass_at_{k}": sum(solved) / n, "n": n}


def mine_pool(model, enc: Encoder, pool: Sequence[T.Task], greedy_texts: Sequence[str], k: int, *,
              temperature: float, seed: int) -> Dict[str, List[int]]:
    """Index sets over `pool`: greedy failures, and frontier tasks whose sampled pass rate is strictly between 0 and 1."""
    mn = max_new_for(enc, pool)
    greedy_ok = [process_verified(t, g, enc.resp_mode) for t, g in zip(pool, greedy_texts)]
    hits = [int(o) for o in greedy_ok]
    for s in range(k):
        texts = sample_generate(model, enc, pool, mn, temperature=temperature, seed=seed + s)
        for i, x in enumerate(texts):
            hits[i] += int(process_verified(pool[i], x, enc.resp_mode))
    total = k + 1
    return {"failed": [i for i, o in enumerate(greedy_ok) if not o],
            "frontier": [i for i, h in enumerate(hits) if 0 < h < total],
            "mastered": [i for i, h in enumerate(hits) if h == total],
            "never": [i for i, h in enumerate(hits) if h == 0]}


def backtrack_pass(model, enc: Encoder, tasks: Sequence[T.Task], greedy_texts: Sequence[str], k: int, *,
                   temperature: float, seed: int, mode: str) -> Dict[str, float]:
    """Compare two verifier-assisted correction strategies at the same number of extra samples per failure:
    `restart` resamples the whole response; `backtrack` keeps the verified step-aligned prefix of the failed
    response and resamples only from the first unverified step. Both accept only the strict process check."""
    from .verification import first_divergence
    mn = max_new_for(enc, tasks)
    failed = [i for i, (t, g) in enumerate(zip(tasks, greedy_texts)) if not process_verified(t, g, mode)]
    res = {"n": len(tasks), "greedy_failures": len(failed)}
    for name in ("restart", "backtrack"):
        solved = set()
        for s in range(k):
            todo = [i for i in failed if i not in solved]
            if not todo:
                break
            pre = None
            if name == "backtrack":
                pre = [greedy_texts[i][:first_divergence(tasks[i], greedy_texts[i], mode)] for i in todo]
            texts = sample_generate(model, enc, [tasks[i] for i in todo], mn, temperature=temperature,
                                    seed=seed + 1000 * s, prefixes=pre)
            for i, x in zip(todo, texts):
                if process_verified(tasks[i], x, mode):
                    solved.add(i)
        res[name + "_recovered"] = len(solved)
        res[name + "_pass"] = (len(tasks) - len(failed) + len(solved)) / len(tasks)
    return res
