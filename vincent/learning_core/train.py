"""Trainer, exact-match evaluator and per-arm runner. CPU only, deterministic given the seed."""
from __future__ import annotations

import copy
import json
import math
import random
import time
from collections import defaultdict
from typing import Any, Callable, Dict, List, Optional, Sequence

import torch

from .encoding import Encoder
from .tasks import Task, verify


@torch.no_grad()
def greedy_generate(model, enc: Encoder, tasks: Sequence[Task], max_new: int, batch: int = 96) -> List[str]:
    """Batched greedy decoding. Rows are grouped by prompt length so no padding is needed."""
    model.eval()
    prompts = [enc.prompt_ids(t) for t in tasks]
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
            nxt = model(cur)["logits"][:, -1].argmax(-1)
            for r, tok_id in enumerate(nxt.tolist()):
                if not done[r]:
                    gen[r].append(tok_id)
                    done[r] = tok_id in enc.stop
            cur = torch.cat([cur, nxt[:, None]], 1)
            if all(done):
                break
        for r, k in enumerate(idx):
            out[k] = enc.tok.decode(gen[r], skip_special_tokens=True)
        i = j
    return out


def max_new_for(enc: Encoder, tasks: Sequence[Task]) -> int:
    exs = [e for e in (enc.example(t) for t in tasks) if e is not None]
    return max(len(e["input_ids"]) - e["prompt_tokens"] for e in exs) + 3


def evaluate(model, enc: Encoder, tasks: Sequence[Task], *, batch: int = 96) -> Dict[str, Any]:
    texts = greedy_generate(model, enc, tasks, max_new_for(enc, tasks), batch)
    ok = [verify(t, x, enc.resp_mode) for t, x in zip(tasks, texts)]
    by_f, by_l = defaultdict(list), defaultdict(list)
    for t, o in zip(tasks, ok):
        by_f[t.family].append(o)
        by_l[t.level].append(o)
    return {"em": sum(ok) / len(ok), "n": len(ok),
            "by_family": {k: sum(v) / len(v) for k, v in sorted(by_f.items())},
            "by_level": {str(k): sum(v) / len(v) for k, v in sorted(by_l.items())}}


@torch.no_grad()
def teacher_forced(model, enc: Encoder, tasks: Sequence[Task], bs: int = 128) -> Dict[str, float]:
    """Dense progress signal: response-token accuracy and CE under teacher forcing."""
    model.eval()
    tot_ce, tot_n, hit = 0.0, 0, 0
    for s in range(0, len(tasks), bs):
        x, y = enc.batch(tasks[s:s + bs])
        logits = model(x)["logits"][:, :-1]
        tgt = y[:, 1:]
        m = tgt != -100
        ce = torch.nn.functional.cross_entropy(logits[m], tgt[m], reduction="sum")
        tot_ce += float(ce)
        tot_n += int(m.sum())
        hit += int((logits.argmax(-1)[m] == tgt[m]).sum())
    return {"response_ce": tot_ce / tot_n, "response_token_acc": hit / tot_n}


def cosine_lr(step: int, total: int, base: float, warmup: int = 50, floor: float = 0.1) -> float:
    if step < warmup:
        return base * (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return base * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * p)))


class Trainer:
    def __init__(self, model, enc: Encoder, *, lr: float = 2e-3, wd: float = 0.01, bs: int = 32, clip: float = 1.0,
                 anchor_lambda: float = 0.0, seed: int = 0):
        self.model, self.enc, self.bs, self.clip, self.base_lr = model, enc, bs, clip, lr
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.opt = torch.optim.AdamW(self.params, lr=lr, weight_decay=wd)
        self.rng = random.Random(seed)
        self.anchor_lambda = anchor_lambda
        self.anchor: Optional[List[torch.Tensor]] = None
        self.fisher: Optional[List[torch.Tensor]] = None
        self.step_count = 0
        self.history: List[Dict[str, float]] = []

    def set_anchor(self, tasks: Sequence[Task], fisher_batches: int = 8) -> None:
        """Snapshot parameters and a diagonal Fisher estimate on tasks to protect (EWC-style retention)."""
        self.anchor = [p.detach().clone() for p in self.params]
        fisher = [torch.zeros_like(p) for p in self.params]
        self.model.eval()
        for b in range(fisher_batches):
            batch = [tasks[self.rng.randrange(len(tasks))] for _ in range(self.bs)]
            x, y = self.enc.batch(batch)
            self.model.zero_grad(set_to_none=True)
            self.model(x, labels=y)["ce_loss"].backward()
            for f, p in zip(fisher, self.params):
                if p.grad is not None:
                    f += p.grad.detach().square() / fisher_batches
        self.model.zero_grad(set_to_none=True)
        mean = sum(float(f.mean()) for f in fisher) / len(fisher)
        self.fisher = [f / (mean + 1e-12) for f in fisher]

    def step(self, batch_tasks: Sequence[Task], total_steps: int, lr_scale: float = 1.0) -> float:
        self.model.train()
        x, y = self.enc.batch(batch_tasks)
        lr = cosine_lr(self.step_count, total_steps, self.base_lr) * lr_scale
        for g in self.opt.param_groups:
            g["lr"] = lr
        self.opt.zero_grad(set_to_none=True)
        loss = self.model(x, labels=y)["loss"]
        if self.anchor is not None and self.anchor_lambda > 0:
            pen = sum((f * (p - a).square()).sum() for f, p, a in zip(self.fisher, self.params, self.anchor))
            loss = loss + self.anchor_lambda * pen
        if not torch.isfinite(loss):
            raise ValueError("Non-finite training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.params, self.clip)
        self.opt.step()
        self.step_count += 1
        return float(loss.detach())

    def run(self, steps: int, sampler: Callable[[int, random.Random], List[Task]], *, total_steps: Optional[int] = None,
            log_every: int = 100, probe: Optional[Callable[[], Dict[str, float]]] = None, probe_every: int = 0,
            on_step: Optional[Callable[[int], None]] = None) -> None:
        total = total_steps or steps
        t0, acc = time.time(), 0.0
        for s in range(steps):
            acc += self.step(sampler(self.step_count, self.rng), total)
            if on_step:
                on_step(self.step_count)
            if (s + 1) % log_every == 0:
                rec = {"step": self.step_count, "train_loss": acc / log_every, "sec": time.time() - t0}
                acc = 0.0
                if probe and probe_every and (s + 1) % probe_every == 0:
                    rec.update(probe())
                self.history.append(rec)
