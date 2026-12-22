"""Data encoding, objectives, trainer (with optional PCGrad) and v2-compatible evaluation for the learning control. CPU only."""
from __future__ import annotations

import math
import random
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from experiments.native_diagnostic_v2 import scoring
from experiments.native_diagnostic_v2.tasks import LETTERS, render_prompt, rotated
from vincent.learning_core.encoding import encode_text

from . import traces


class ControlEncoder:
    """Chat-templated, optionally digit-atomic encoding with exact prompt/response boundaries and per-example loss weights."""

    def __init__(self, tok, enc: str = "digit", resp: str = "letter", max_len: int = 256, answer_weight: float = 1.0):
        self.tok, self.enc, self.resp, self.max_len, self.answer_weight = tok, enc, resp, max_len, answer_weight
        self.pad = tok.pad_token_id
        self.end_id = tok.special_to_id["<|vincent_end|>"]
        self.stop = {tok.eos_token_id, self.end_id}
        self.letter_ids = [tok.encode(c)[0] for c in LETTERS]
        if any(len(tok.encode(c)) != 1 for c in LETTERS):
            raise ValueError("option letters must be single tokens")

    def prompt_ids(self, prompt: str) -> List[int]:
        text = self.tok.render_chat([{"role": "user", "content": prompt}], add_generation_prompt=True)
        return encode_text(self.tok, text, self.enc)

    def example(self, task: Dict, rotation: int) -> Optional[Dict[str, Any]]:
        opts, ans = rotated(task, rotation)
        prompt = render_prompt(task, opts)
        response = traces.response_text(task, self.resp, ans)
        p = self.prompt_ids(prompt)
        msgs = [{"role": "user", "content": prompt}, {"role": "assistant", "content": response}]
        full = encode_text(self.tok, self.tok.render_chat(msgs), self.enc)
        if full[:len(p)] != p or len(full) <= len(p):
            raise ValueError("prompt/response boundary is not exact")
        if len(full) > self.max_len:
            return None
        labels = [-100] * len(p) + full[len(p):]
        w = [1.0] * len(full)
        pos = None
        for i in range(len(full) - 2, len(p) - 1, -1):          # the response-final option letter, just before the end token
            if full[i] in self.letter_ids and full[i + 1] in self.stop:
                pos = i
                break
        if pos is not None:
            w[pos] = self.answer_weight
        return {"input_ids": full, "labels": labels, "weights": w, "letter_pos": pos, "prompt_len": len(p)}

    def batch(self, tasks: Sequence[Dict], rotations: Sequence[int]):
        rows = [self.example(t, r) for t, r in zip(tasks, rotations)]
        rows = [r for r in rows if r is not None]
        if not rows:
            raise ValueError("empty batch after length filtering")
        n = max(len(r["input_ids"]) for r in rows)
        x = torch.full((len(rows), n), self.pad, dtype=torch.long)
        y = torch.full((len(rows), n), -100, dtype=torch.long)
        w = torch.zeros((len(rows), n))
        lp = torch.full((len(rows),), -1, dtype=torch.long)
        for i, r in enumerate(rows):
            m = len(r["input_ids"])
            x[i, :m] = torch.tensor(r["input_ids"])
            y[i, :m] = torch.tensor(r["labels"])
            w[i, :m] = torch.tensor(r["weights"])
            lp[i] = -1 if r["letter_pos"] is None else r["letter_pos"]
        return x, y, w, lp


def choice_loss(logits: torch.Tensor, x: torch.Tensor, lp: torch.Tensor, letter_ids: Sequence[int]) -> torch.Tensor:
    """Cross entropy restricted to the four option letters at the position that predicts the answer letter (the forced-choice readout)."""
    rows = (lp > 0).nonzero(as_tuple=True)[0]
    if rows.numel() == 0:
        return logits.new_zeros(())
    pred = logits[rows, lp[rows] - 1][:, list(letter_ids)]        # logits at the position before the letter
    tgt = torch.tensor([list(letter_ids).index(int(x[r, lp[r]])) for r in rows.tolist()])
    return F.cross_entropy(pred, tgt)


def cosine_lr(step: int, total: int, base: float, warmup: int = 50, floor: float = 0.1) -> float:
    if step < warmup:
        return base * (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return base * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * p)))


def pcgrad(grads: List[torch.Tensor], rng: random.Random, stats: Optional[Dict[str, int]] = None) -> torch.Tensor:
    """Project each task gradient off the others it conflicts with (Yu et al. 2020). Returns the summed projected gradient."""
    proj = [g.clone() for g in grads]
    for i in range(len(proj)):
        order = [j for j in range(len(grads)) if j != i]
        rng.shuffle(order)
        for j in order:
            dot = torch.dot(proj[i], grads[j])
            if stats is not None:
                stats["pairs"] = stats.get("pairs", 0) + 1
            if dot < 0:
                if stats is not None:
                    stats["conflicts"] = stats.get("conflicts", 0) + 1
                proj[i] = proj[i] - dot / grads[j].pow(2).sum().clamp_min(1e-12) * grads[j]
    return torch.stack(proj).sum(0)


class ControlTrainer:
    def __init__(self, model, enc: ControlEncoder, *, lr: float = 2e-3, wd: float = 0.01, bs: int = 32, clip: float = 1.0,
                 choice_aux: float = 0.0, pcgrad_groups: int = 0, seed: int = 0):
        self.model, self.enc, self.bs, self.clip, self.lr = model, enc, bs, clip, lr
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.opt = torch.optim.AdamW(self.params, lr=lr, weight_decay=wd)
        self.choice_aux, self.pcgrad_groups = choice_aux, pcgrad_groups
        self.rng = random.Random(seed * 7919 + 1)          # batch order and option rotations: identical for every arm of a seed
        self.pc_rng = random.Random(seed * 104729 + 3)      # PCGrad tie-breaking only
        self.step_count = 0
        self.history: List[Dict[str, float]] = []
        self.pc_stats: Dict[str, int] = {}

    def _loss(self, tasks, rots):
        x, y, w, lp = self.enc.batch(tasks, rots)
        out = self.model(x, labels=y, token_weights=w if self.enc.answer_weight != 1.0 else None)
        loss = out["loss"]
        if self.choice_aux > 0:
            loss = loss + self.choice_aux * choice_loss(out["logits"], x, lp, self.enc.letter_ids)
        return loss

    def _backward(self, tasks, rots) -> float:
        """Full batch forward and backward; leaves the summed gradient in .grad and returns the loss. Overridden by the low memory trainer."""
        loss = self._loss(tasks, rots)
        if not torch.isfinite(loss):
            raise ValueError("non-finite training loss")
        loss.backward()
        return float(loss.detach())

    def step(self, tasks: Sequence[Dict], total: int) -> float:
        self.model.train()
        rots = [self.rng.randrange(4) for _ in tasks]
        lr = cosine_lr(self.step_count, total, self.lr)
        for g in self.opt.param_groups:
            g["lr"] = lr
        self.opt.zero_grad(set_to_none=True)
        if self.pcgrad_groups > 1:
            groups = [[i for i, t in enumerate(tasks) if traces.FAMILIES.index(t["family"]) % self.pcgrad_groups == k] for k in range(self.pcgrad_groups)]
            grads, losses = [], []
            for idx in groups:
                if not idx:
                    continue
                self.opt.zero_grad(set_to_none=True)
                loss = self._loss([tasks[i] for i in idx], [rots[i] for i in idx]) * (len(idx) / len(tasks))
                loss.backward()
                grads.append(torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1) for p in self.params]))
                losses.append(float(loss.detach()))
            flat = pcgrad(grads, self.pc_rng, self.pc_stats) if len(grads) > 1 else grads[0]
            off = 0
            for p in self.params:
                p.grad = flat[off:off + p.numel()].view_as(p).clone()
                off += p.numel()
            total_loss = sum(losses)
        else:
            total_loss = self._backward(tasks, rots)
        torch.nn.utils.clip_grad_norm_(self.params, self.clip)
        self.opt.step()
        self.step_count += 1
        return total_loss

    def run(self, steps: int, pool: Sequence[Dict], *, log_every: int = 100, probe: Optional[Callable[[], Dict[str, float]]] = None,
            probe_every: int = 0) -> None:
        acc, t0 = 0.0, time.time()
        for s in range(steps):
            batch = [pool[self.rng.randrange(len(pool))] for _ in range(self.bs)]
            acc += self.step(batch, steps)
            if (s + 1) % log_every == 0:
                rec = {"step": self.step_count, "train_loss": acc / log_every, "sec": round(time.time() - t0, 1)}
                acc = 0.0
                if probe and probe_every and (s + 1) % probe_every == 0:
                    rec.update(probe())
                self.history.append(rec)


# ---------------------------------------------------------------------------------------------- evaluation
@torch.no_grad()
def letter_scores_fn(model, enc: ControlEncoder) -> Callable[[str], List[float]]:
    model.eval()

    def f(prompt: str) -> List[float]:
        ids = torch.tensor([enc.prompt_ids(prompt)])
        lg = model(ids)["logits"][0, -1]
        return [float(lg[i]) for i in enc.letter_ids]
    return f


@torch.no_grad()
def forced_choice(model, enc: ControlEncoder, tasks: Sequence[Dict]) -> Dict:
    """The exact native diagnostic v2 metric, computed on this model."""
    return scoring.evaluate(list(tasks), letter_scores_fn(model, enc))


@torch.no_grad()
def generate_rotated(model, enc: ControlEncoder, tasks: Sequence[Dict], max_new: int, batch: int = 128) -> List[List[str]]:
    """Greedy generation for every task under all 4 rotations; rows grouped by prompt length so no padding is needed."""
    model.eval()
    jobs = []
    for ti, t in enumerate(tasks):
        for r in range(4):
            opts, ans = rotated(t, r)
            jobs.append((ti, r, enc.prompt_ids(render_prompt(t, opts)), ans))
    order = sorted(range(len(jobs)), key=lambda i: len(jobs[i][2]))
    texts: List[List[str]] = [[""] * 4 for _ in tasks]
    i = 0
    while i < len(order):
        j = i
        while j < len(order) and j - i < batch and len(jobs[order[j]][2]) == len(jobs[order[i]][2]):
            j += 1
        idx = order[i:j]
        cur = torch.tensor([jobs[k][2] for k in idx])
        gen = [[] for _ in idx]
        done = [False] * len(idx)
        for _ in range(max_new):
            if cur.shape[1] >= model.max_seq_len:
                break
            nxt = model(cur)["logits"][:, -1].argmax(-1)
            for r_, tok_id in enumerate(nxt.tolist()):
                if not done[r_]:
                    gen[r_].append(tok_id)
                    done[r_] = tok_id in enc.stop
            cur = torch.cat([cur, nxt[:, None]], 1)
            if all(done):
                break
        for r_, k in enumerate(idx):
            ti, rot, _, _ = jobs[k]
            texts[ti][rot] = enc.tok.decode(gen[r_], skip_special_tokens=True)
        i = j
    return texts


def parse_letter(text: str, resp: str) -> Optional[int]:
    t = text.strip()
    if resp == "trace":
        t = t.rsplit("|", 1)[-1].strip() if "|" in t else ""
    return LETTERS.index(t) if t in tuple(LETTERS) else None


def generation_accuracy(model, enc: ControlEncoder, tasks: Sequence[Dict], max_new: int) -> Dict:
    texts = generate_rotated(model, enc, tasks, max_new)
    per_task, picks, valid, total = [], [0, 0, 0, 0], 0, 0
    for t, row in zip(tasks, texts):
        ok = 0
        for r in range(4):
            _, ans = rotated(t, r)
            k = parse_letter(row[r], enc.resp)
            total += 1
            if k is not None:
                valid += 1
                picks[k] += 1
            ok += int(k == ans)
        per_task.append(ok / 4)
    mean = sum(per_task) / len(per_task)
    lo, hi = scoring.bootstrap_ci(per_task)
    fam: Dict[str, List[float]] = {}
    for t, x in zip(tasks, per_task):
        fam.setdefault(t["family"], []).append(x)
    return {"task_accuracy": round(mean, 4), "per_task": per_task, "ci95": [round(lo, 4), round(hi, 4)], "valid_format_rate": round(valid / total, 4),
            "letter_pick_counts": dict(zip(LETTERS, picks)),
            "evidence_above_chance": bool(lo > scoring.LOWER_BOUND_REQUIRED and mean - scoring.CHANCE >= scoring.MIN_EFFECT),
            "per_family": {k: round(sum(v) / len(v), 4) for k, v in sorted(fam.items())}}


@torch.no_grad()
def teacher_forced(model, enc: ControlEncoder, tasks: Sequence[Dict], bs: int = 64) -> Dict[str, float]:
    model.eval()
    tot, n, hit, lt, ln = 0.0, 0, 0, 0.0, 0
    for s in range(0, len(tasks), bs):
        chunk = list(tasks[s:s + bs])
        x, y, _, lp = enc.batch(chunk, [0] * len(chunk))
        lg = model(x)["logits"][:, :-1]
        tgt = y[:, 1:]
        m = tgt != -100
        tot += float(F.cross_entropy(lg[m], tgt[m], reduction="sum"))
        n += int(m.sum())
        hit += int((lg.argmax(-1)[m] == tgt[m]).sum())
    return {"response_ce": round(tot / n, 4), "response_token_acc": round(hit / n, 4)}
