"""Exact head-scope training on cached frozen-body features.

When only the output head (lm_head, head_bias, head_tie) is trainable, the loss depends on the body only through the final normalized
hidden state h at each response position. The frozen body is therefore run ONCE per (task, rotation) and every arm, seed and step after
that costs a few small matrix products instead of a full forward and backward through the (quantized) peer banks. This is mathematically
identical to full-model training of the same parameters (tested bitwise-close against ControlTrainer), so it is not a proxy.
"""
from __future__ import annotations

import math
import random
import time
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F

from . import control as C
from . import traces

HEAD_MECHS = ("head_bias", "head_tie")


@torch.no_grad()
def extract(model, enc: C.ControlEncoder, tasks: Sequence[Dict], rotations: Sequence[int] = (0, 1, 2, 3), bs: int = 8, log=None):
    """Run the frozen body once. Returns {(task_index, rotation): features}; features hold only response positions."""
    model.eval()
    jobs = [(i, r) for i in range(len(tasks)) for r in rotations]
    out: Dict = {}
    t0 = time.time()
    for s in range(0, len(jobs), bs):
        chunk = jobs[s:s + bs]
        rows = [enc.example(tasks[i], r) for i, r in chunk]
        keep = [(j, row) for j, row in zip(chunk, rows) if row is not None]
        if not keep:
            continue
        n = max(len(row["input_ids"]) for _, row in keep)
        x = torch.full((len(keep), n), enc.pad, dtype=torch.long)
        for k, (_, row) in enumerate(keep):
            x[k, :len(row["input_ids"])] = torch.tensor(row["input_ids"])
        h = model(x)["hidden"]
        for k, (key, row) in enumerate(keep):
            labels = row["labels"]
            pos = [p for p in range(len(labels) - 1) if labels[p + 1] != -100]
            lp = row["letter_pos"]
            out[key] = {"h": h[k, pos].clone(), "tgt": torch.tensor([labels[p + 1] for p in pos]),
                        "w": torch.tensor([row["weights"][p + 1] for p in pos]),
                        "letter_idx": None if lp is None else pos.index(lp - 1),
                        "letter_tok": None if lp is None else row["input_ids"][lp]}
        if log and (s // bs) % 25 == 0:
            log(f"features {s + len(chunk)}/{len(jobs)} {time.time() - t0:.0f}s")
    return out


class HeadModel(torch.nn.Module):
    """Same arithmetic as ControlLM's output stage, from cached hidden states."""

    def __init__(self, base, mechs: Sequence[str], train_head: bool = True):
        super().__init__()
        bad = set(mechs) - set(HEAD_MECHS)
        if bad:
            raise ValueError(f"not head scope mechanisms: {sorted(bad)}")
        self.head = torch.nn.Parameter(base.lm_head.weight.detach().clone(), requires_grad=train_head)
        self.register_buffer("embed", base.embed.weight.detach().clone())
        self.bias = torch.nn.Parameter(torch.zeros(base.vocab_size)) if "head_bias" in mechs else None
        self.tie = torch.nn.Parameter(torch.zeros(())) if "head_tie" in mechs else None

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        logits = h @ self.head.t()
        if self.tie is not None:
            logits = logits + self.tie * (h @ self.embed.t()) / math.sqrt(h.shape[-1])
        if self.bias is not None:
            logits = logits + self.bias
        return logits


class CachedHeadTrainer:
    def __init__(self, hm: HeadModel, feats: Dict, tasks: Sequence[Dict], letter_ids: Sequence[int], *, lr: float = 2e-3, wd: float = 0.01,
                 bs: int = 32, clip: float = 1.0, choice_aux: float = 0.0, answer_weight: bool = False, pcgrad_groups: int = 0, seed: int = 0):
        self.hm, self.feats, self.tasks, self.letter_ids = hm, feats, tasks, list(letter_ids)
        self.params = [p for p in hm.parameters() if p.requires_grad]
        self.opt = torch.optim.AdamW(self.params, lr=lr, weight_decay=wd)
        self.lr, self.bs, self.clip, self.choice_aux = lr, bs, clip, choice_aux
        self.answer_weight, self.pcgrad_groups = answer_weight, pcgrad_groups
        self.rng = random.Random(seed * 7919 + 1)
        self.pc_rng = random.Random(seed * 104729 + 3)
        self.step_count = 0
        self.pc_stats: Dict[str, int] = {}

    def _loss(self, keys):
        rows = [self.feats[k] for k in keys if k in self.feats]
        h = torch.cat([r["h"] for r in rows])
        tgt = torch.cat([r["tgt"] for r in rows])
        logits = self.hm(h)
        if self.answer_weight:
            w = torch.cat([r["w"] for r in rows])
            ce = (F.cross_entropy(logits, tgt, reduction="none") * w).sum() / w.sum().clamp_min(1e-8)
        else:
            ce = F.cross_entropy(logits, tgt)
        loss = ce
        if self.choice_aux > 0:
            offs, idx, pick = 0, [], []
            for r in rows:
                if r["letter_idx"] is not None:
                    idx.append(offs + r["letter_idx"])
                    pick.append(self.letter_ids.index(r["letter_tok"]))
                offs += r["h"].shape[0]
            if idx:
                loss = loss + self.choice_aux * F.cross_entropy(logits[idx][:, self.letter_ids], torch.tensor(pick))
        return loss

    def step(self, batch_tasks: Sequence[int], total: int) -> float:
        rots = [self.rng.randrange(4) for _ in batch_tasks]
        lr = C.cosine_lr(self.step_count, total, self.lr)
        for g in self.opt.param_groups:
            g["lr"] = lr
        keys = list(zip(batch_tasks, rots))
        self.opt.zero_grad(set_to_none=True)
        if self.pcgrad_groups > 1:
            groups = [[k for k in keys if traces.FAMILIES.index(self.tasks[k[0]]["family"]) % self.pcgrad_groups == g] for g in range(self.pcgrad_groups)]
            grads, losses = [], []
            for ks in groups:
                if not ks:
                    continue
                self.opt.zero_grad(set_to_none=True)
                loss = self._loss(ks) * (len(ks) / len(keys))
                loss.backward()
                grads.append(torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1) for p in self.params]))
                losses.append(float(loss.detach()))
            flat = C.pcgrad(grads, self.pc_rng, self.pc_stats) if len(grads) > 1 else grads[0]
            off = 0
            for p in self.params:
                p.grad = flat[off:off + p.numel()].view_as(p).clone()
                off += p.numel()
            total_loss = sum(losses)
        else:
            loss = self._loss(keys)
            if not torch.isfinite(loss):
                raise ValueError("non-finite training loss")
            loss.backward()
            total_loss = float(loss.detach())
        torch.nn.utils.clip_grad_norm_(self.params, self.clip)
        self.opt.step()
        self.step_count += 1
        return total_loss

    def run(self, steps: int) -> List[float]:
        losses = []
        for _ in range(steps):
            batch = [self.rng.randrange(len(self.tasks)) for _ in range(self.bs)]
            losses.append(self.step(batch, steps))
        return losses


@torch.no_grad()
def forced_choice(hm: HeadModel, feats: Dict, tasks: Sequence[Dict], letter_ids: Sequence[int]) -> Dict:
    """v2 forced choice (4 rotations, unit = task) from cached features of PROMPT end positions: needs letter_idx, so tasks must be extracted
    with the same encoder; scores are the four option-letter logits at the answer position."""
    from experiments.native_diagnostic_v2 import scoring
    per_task, picks = [], [0, 0, 0, 0]
    for i, t in enumerate(tasks):
        ok = 0
        for r in range(4):
            f = feats[(i, r)]
            s = hm(f["h"][f["letter_idx"]][None])[0][list(letter_ids)]
            k = int(s.argmax())
            picks[k] += 1
            _, ans = C.rotated(t, r)
            ok += int(k == ans)
        per_task.append(ok / 4)
    mean = sum(per_task) / len(per_task)
    lo, hi = scoring.bootstrap_ci(per_task)
    return {"forced_choice_mean": round(mean, 4), "per_task": per_task, "ci95": [round(lo, 4), round(hi, 4)],
            "letter_pick_counts": dict(zip("ABCD", picks)),
            "evidence_above_chance": bool(lo > scoring.LOWER_BOUND_REQUIRED and mean - scoring.CHANCE >= scoring.MIN_EFFECT)}
