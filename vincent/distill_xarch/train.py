"""Progressive joint learning: a staged mixture of gold CE, verified-response SFT, span-aligned KD (binary-KL
and top-k ULD) and representation alignment, with weights interpolated between stages; plus evaluation."""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import IGNORE, StudentExample, collate
from .kd import span_binary_kl, span_sums, uld_topk_distance

LOSSES = ("ce_gold", "sft_verified", "kd_span", "kd_uld", "repr")
TEACHER_LOSSES = ("sft_verified", "kd_span", "kd_uld", "repr")


# ------------------------------------------------------------------ schedule
@dataclass
class Stage:
    name: str
    start: float                                   # fraction of total steps in [0, 1)
    weights: Dict[str, float]


class ProgressiveSchedule:
    """Piecewise-constant stage weights with a linear ramp of ``ramp`` (fraction of total) after each stage start."""

    def __init__(self, stages: Sequence[Stage], total_steps: int, ramp: float = 0.1):
        if not stages or stages[0].start != 0:
            raise ValueError("first stage must start at 0")
        if any(b.start <= a.start for a, b in zip(stages, stages[1:])):
            raise ValueError("stage starts must increase")
        for s in stages:
            bad = set(s.weights) - set(LOSSES)
            if bad or any(v < 0 for v in s.weights.values()):
                raise ValueError(f"bad weights in stage {s.name}: {bad or s.weights}")
        self.stages, self.total, self.ramp = list(stages), max(1, total_steps), ramp

    def stage_index(self, step: int) -> int:
        f = step / self.total
        return max(i for i, s in enumerate(self.stages) if s.start <= f)

    def weights(self, step: int) -> Dict[str, float]:
        k = self.stage_index(step)
        cur = {n: self.stages[k].weights.get(n, 0.0) for n in LOSSES}
        if k == 0 or self.ramp <= 0:
            return cur
        prev = {n: self.stages[k - 1].weights.get(n, 0.0) for n in LOSSES}
        a = min(1.0, (step / self.total - self.stages[k].start) / self.ramp)
        return {n: prev[n] + a * (cur[n] - prev[n]) for n in LOSSES}

    def describe(self) -> List[Dict[str, Any]]:
        return [{"name": s.name, "start_step": int(s.start * self.total), "weights": dict(s.weights)} for s in self.stages]


def default_schedule(total_steps: int) -> ProgressiveSchedule:
    """Stage 1 learns the response format from gold + verified teacher working; stage 2 adds distribution matching
    and representation alignment; stage 3 anneals back toward gold so teacher idiosyncrasies are not over-fitted."""
    return ProgressiveSchedule([
        Stage("format", 0.0, {"ce_gold": 1.0, "sft_verified": 1.0, "repr": 0.2}),
        Stage("distill", 0.25, {"ce_gold": 0.5, "sft_verified": 0.5, "kd_span": 1.0, "kd_uld": 0.5, "repr": 0.5}),
        Stage("consolidate", 0.75, {"ce_gold": 1.0, "sft_verified": 0.25, "kd_span": 0.5, "kd_uld": 0.25, "repr": 0.1}),
    ], total_steps)


def restrict(schedule: ProgressiveSchedule, keep: Sequence[str]) -> ProgressiveSchedule:
    """The same stages with every loss outside ``keep`` zeroed (ablation arms)."""
    return ProgressiveSchedule([Stage(s.name, s.start, {k: v for k, v in s.weights.items() if k in keep}) for s in schedule.stages],
                               schedule.total, schedule.ramp)


def control_schedule(total_steps: int) -> ProgressiveSchedule:
    return ProgressiveSchedule([Stage("gold_only", 0.0, {"ce_gold": 1.0})], total_steps)


# ------------------------------------------------------------------ representation alignment
class RepresentationAligner(nn.Module):
    """Per-teacher learned linear map student_hidden -> teacher_hidden; loss = 1 - cosine (+ optional MSE)."""

    def __init__(self, student_dim: int, teacher_dims: Dict[str, int], mse_weight: float = 0.0):
        super().__init__()
        self.proj = nn.ModuleDict({t: nn.Linear(student_dim, d) for t, d in teacher_dims.items()})
        self.mse_weight = mse_weight

    def loss(self, teacher_id: str, h_s: torch.Tensor, h_t: torch.Tensor) -> torch.Tensor:
        z = self.proj[teacher_id](h_s)
        cos = F.cosine_similarity(z, h_t, dim=-1)
        out = (1 - cos).mean()
        if self.mse_weight:
            out = out + self.mse_weight * F.mse_loss(F.layer_norm(z, z.shape[-1:]), F.layer_norm(h_t, h_t.shape[-1:]))
        return out

    @torch.no_grad()
    def cosine(self, teacher_id: str, h_s: torch.Tensor, h_t: torch.Tensor) -> torch.Tensor:
        return F.cosine_similarity(self.proj[teacher_id](h_s), h_t, dim=-1)


# ------------------------------------------------------------------ losses
def _forward(model, batch, hidden: bool):
    out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], output_hidden_states=hidden)
    return out.logits.float(), (out.hidden_states[-1] if hidden else None)


def weighted_ce(logits: torch.Tensor, labels: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    tl = F.cross_entropy(logits[:, :-1].transpose(1, 2), labels[:, 1:], ignore_index=IGNORE, reduction="none")
    m = (labels[:, 1:] != IGNORE).float()
    per = (tl * m).sum(1) / m.sum(1).clamp_min(1)
    return (per * weight).sum() / weight.sum().clamp_min(1e-8)


def teacher_terms(examples: Sequence[StudentExample], logits: torch.Tensor, hidden: Optional[torch.Tensor],
                  aligner: Optional[RepresentationAligner], need: Sequence[str]) -> Dict[str, torch.Tensor]:
    """Span binary-KL, ULD and representation losses (span-weighted means across the batch)."""
    kl, uld, rep = [], [], []
    logp = torch.log_softmax(logits, -1)
    for i, e in enumerate(examples):
        if not e.spans:
            continue
        P, r = e.prompt_len, e.resp_ids
        pos = torch.arange(P - 1, P - 1 + len(r))
        s_tok = logp[i, pos].gather(-1, torch.tensor(r).view(-1, 1)).squeeze(-1)
        if "kd_span" in need:
            s_span = span_sums(s_tok, [s.s for s in e.spans])
            kl.append(span_binary_kl(torch.tensor(e.teacher_span_lp), s_span) * e.weight)
        if "kd_uld" in need:
            first = torch.tensor([P + s.s[0] - 1 for s in e.spans])
            uld.append(uld_topk_distance(torch.tensor(e.teacher_topk_lp), logits[i, first]) * e.weight)
        if "repr" in need and aligner is not None and hidden is not None and e.teacher_hidden is not None:
            last = torch.tensor([P + s.s[1] - 1 for s in e.spans])
            rep.append(aligner.loss(e.teacher_id, hidden[i, last].float(), e.teacher_hidden) * torch.ones(len(e.spans)))
    out = {}
    if kl:
        out["kd_span"] = torch.cat(kl).mean()
    if uld:
        out["kd_uld"] = torch.cat(uld).mean()
    if rep:
        out["repr"] = torch.cat(rep).mean()
    return out


# ------------------------------------------------------------------ training
@dataclass
class TrainResult:
    history: List[Dict[str, Any]] = field(default_factory=list)
    evals: List[Dict[str, Any]] = field(default_factory=list)


def train_student(student: nn.Module, pad_id: int, gold: Sequence[StudentExample], teacher_ex: Sequence[StudentExample],
                  schedule: ProgressiveSchedule, steps: int, *, lr: float = 3e-3, batch_size: int = 16, seed: int = 0,
                  aligner: Optional[RepresentationAligner] = None, eval_fn: Optional[Callable[[int], Dict[str, Any]]] = None,
                  eval_every: int = 0) -> TrainResult:
    """Gold batches are drawn from their own RNG, so runs with different schedules see identical gold batches."""
    rg, rt = random.Random(seed), random.Random(seed + 1)
    params = list(student.parameters()) + (list(aligner.parameters()) if aligner is not None else [])
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    res = TrainResult()
    if eval_fn and eval_every:
        res.evals.append({"step": 0, **eval_fn(0)})
    for step in range(steps):
        student.train()
        w = schedule.weights(step)
        gb = [gold[rg.randrange(len(gold))] for _ in range(batch_size)] if gold else []
        tb = [teacher_ex[rt.randrange(len(teacher_ex))] for _ in range(batch_size)] if teacher_ex else []
        parts: Dict[str, torch.Tensor] = {}
        if w["ce_gold"] > 0 and gb:
            b = collate(gb, pad_id)
            logits, _ = _forward(student, b, False)
            parts["ce_gold"] = weighted_ce(logits, b["labels"], torch.ones(len(gb)))
        need = [n for n in TEACHER_LOSSES if w[n] > 0]
        if need and tb:
            b = collate(tb, pad_id)
            logits, hidden = _forward(student, b, "repr" in need)
            if "sft_verified" in need:
                parts["sft_verified"] = weighted_ce(logits, b["labels"], b["weight"])
            parts.update(teacher_terms(tb, logits, hidden, aligner, need))
        if not parts:
            continue
        total = sum(w[k] * v for k, v in parts.items())
        opt.zero_grad()
        total.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        res.history.append({"step": step, "total": float(total.detach()), **{k: float(v.detach()) for k, v in parts.items()},
                            "weights": {k: round(v, 4) for k, v in w.items() if v}})
        if eval_fn and eval_every and ((step + 1) % eval_every == 0 or step + 1 == steps):
            res.evals.append({"step": step + 1, **eval_fn(step + 1)})
    return res


# ------------------------------------------------------------------ evaluation
@torch.no_grad()
def evaluate(student: nn.Module, pad_id: int, gold: Sequence[StudentExample], teacher_ex: Sequence[StudentExample],
             aligner: Optional[RepresentationAligner] = None, batch_size: int = 32) -> Dict[str, float]:
    student.eval()
    out: Dict[str, float] = {}
    if gold:
        tot = n = 0.0
        for b0 in range(0, len(gold), batch_size):
            b = collate(gold[b0:b0 + batch_size], pad_id)
            logits, _ = _forward(student, b, False)
            tl = F.cross_entropy(logits[:, :-1].transpose(1, 2), b["labels"][:, 1:], ignore_index=IGNORE, reduction="sum")
            tot += float(tl)
            n += float((b["labels"][:, 1:] != IGNORE).sum())
        out["gold_nll_per_token"] = tot / max(1, n)
    if teacher_ex:
        kl, uld, cos, nll, ntok = [], [], [], 0.0, 0
        for b0 in range(0, len(teacher_ex), batch_size):
            ex = list(teacher_ex[b0:b0 + batch_size])
            b = collate(ex, pad_id)
            logits, hidden = _forward(student, b, aligner is not None)
            logp = torch.log_softmax(logits, -1)
            for i, e in enumerate(ex):
                if not e.spans:
                    continue
                P, r = e.prompt_len, e.resp_ids
                pos = torch.arange(P - 1, P - 1 + len(r))
                s_tok = logp[i, pos].gather(-1, torch.tensor(r).view(-1, 1)).squeeze(-1)
                nll -= float(s_tok.sum())
                ntok += len(r)
                kl.append(span_binary_kl(torch.tensor(e.teacher_span_lp), span_sums(s_tok, [s.s for s in e.spans])))
                first = torch.tensor([P + s.s[0] - 1 for s in e.spans])
                uld.append(uld_topk_distance(torch.tensor(e.teacher_topk_lp), logits[i, first]))
                if aligner is not None and e.teacher_hidden is not None:
                    last = torch.tensor([P + s.s[1] - 1 for s in e.spans])
                    cos.append(aligner.cosine(e.teacher_id, hidden[i, last].float(), e.teacher_hidden))
        if kl:
            out["span_kl"] = float(torch.cat(kl).mean())
            out["uld"] = float(torch.cat(uld).mean())
            out["teacher_response_nll_per_token"] = nll / max(1, ntok)
        if cos:
            out["repr_cosine"] = float(torch.cat(cos).mean())
    return out


@torch.no_grad()
def aligned_hidden(student: nn.Module, pad_id: int, examples: Sequence[StudentExample]):
    """Stack (student_hidden, teacher_hidden) at aligned span ends."""
    student.eval()
    hs, ht = [], []
    for e in examples:
        if not e.spans or e.teacher_hidden is None:
            continue
        b = collate([e], pad_id)
        _, h = _forward(student, b, True)
        last = torch.tensor([e.prompt_len + s.s[1] - 1 for s in e.spans])
        hs.append(h[0, last].float())
        ht.append(e.teacher_hidden.float())
    return torch.cat(hs), torch.cat(ht)


def probe_cosine(student: nn.Module, pad_id: int, train_ex: Sequence[StudentExample], test_ex: Sequence[StudentExample],
                 ridge: float = 1e-2) -> float:
    """Held-out mean cosine of a ridge-regression linear probe student_hidden -> teacher_hidden (a representation
    similarity measure that does not depend on any aligner trained during distillation)."""
    xs, ys = aligned_hidden(student, pad_id, train_ex)
    xt, yt = aligned_hidden(student, pad_id, test_ex)
    X = torch.cat([xs, torch.ones(len(xs), 1)], 1).double()
    W = torch.linalg.solve(X.T @ X + ridge * torch.eye(X.shape[1], dtype=X.dtype), X.T @ ys.double())
    pred = torch.cat([xt, torch.ones(len(xt), 1)], 1).double() @ W
    return float(F.cosine_similarity(pred, yt.double(), dim=-1).mean())


@torch.no_grad()
def greedy_accuracy(model: nn.Module, tok: Any, items: Sequence[Any], verifier: Callable, *, max_new_tokens: int = 16,
                    render: Optional[Callable[[str], str]] = None, batch_size: int = 32) -> float:
    from .teacher import render_chat_prompt
    from .verify import as_verdict
    model.eval()
    pad = tok.pad_token_id
    ok = 0
    for b0 in range(0, len(items), batch_size):
        batch = items[b0:b0 + batch_size]
        pids = [tok((render or (lambda p: render_chat_prompt(tok, p)))(it.prompt), add_special_tokens=False).input_ids for it in batch]
        L = max(map(len, pids))
        ids = torch.full((len(batch), L), pad, dtype=torch.long)
        att = torch.zeros_like(ids)
        for i, p in enumerate(pids):
            ids[i, L - len(p):] = torch.tensor(p)
            att[i, L - len(p):] = 1
        g = model.generate(input_ids=ids, attention_mask=att, max_new_tokens=max_new_tokens, do_sample=False,
                           pad_token_id=pad, eos_token_id=tok.eos_token_id)
        for it, row in zip(batch, g[:, L:].tolist()):
            ok += as_verdict(verifier(it, tok.decode(row, skip_special_tokens=True))).correct
    return ok / max(1, len(items))
