"""Joint training of fused networks with stability, gradient-flow and interference diagnostics.

Each step draws one sub-batch per capability, so per-capability losses and gradients are
available separately. Logged per step (every ``log_every``): per-capability loss, total
and per-group gradient norms (receiver / donor / fusion / transplanted copies), cosine
between the two capability gradients over the shared trainable parameters, gate
magnitudes, and non-finite events (the step is skipped, never applied).

Mitigations:
* ``pcgrad`` — when capability gradients conflict (cos < 0), project each onto the normal
  plane of the other before summing (Yu et al., 2020).
* ``freeze_sources`` — only parameters that did not exist in a source model train.
* ``gate_l2`` — L2 penalty on gate openings, ``lambda * sum tanh(g)^2``.
"""
from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn

from vincent.fusion.tasks import TaskBatch, answer_loss, build_batch, exact_match

ModelFn = Callable[[Sequence[str]], Tuple[torch.Tensor, TaskBatch]]


def lm_fn(model: nn.Module, tokenizer) -> ModelFn:
    def fn(texts):
        b = build_batch(tokenizer, texts)
        return model(b.ids).logits, b
    return fn


def fused_fn(fused) -> ModelFn:
    tok = fused.tokenizers[fused.spec.receiver]

    def fn(texts):
        inp = fused.encode(texts)
        return fused(inp), build_batch(tok, texts)
    return fn


@torch.no_grad()
def evaluate(fn: ModelFn, texts: Sequence[str], batch_size: int = 256) -> Dict[str, float]:
    accs, losses = [], []
    for i in range(0, len(texts), batch_size):
        lg, b = fn(texts[i:i + batch_size])
        accs.append(exact_match(lg, b))
        losses.append(answer_loss(lg, b, reduction="per_example"))
    return {"accuracy": round(float(torch.cat(accs).mean()), 4), "loss": round(float(torch.cat(losses).mean()), 4),
            "n": len(texts)}


@dataclass
class JointConfig:
    steps: int = 300
    lr: float = 1e-3
    fusion_lr: Optional[float] = None
    batch_per_task: int = 32
    mitigation: str = "none"          # none | pcgrad | freeze_sources | gate_l2
    gate_l2: float = 0.0
    aux_coef: float = 0.0
    conflict_every: int = 10
    log_every: int = 10
    eval_every: int = 50
    clip: float = 1.0
    seed: int = 0


def _flat(grads: Sequence[Optional[torch.Tensor]], params: Sequence[nn.Parameter]) -> torch.Tensor:
    return torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1) for g, p in zip(grads, params)])


def pcgrad(g1: torch.Tensor, g2: torch.Tensor) -> Tuple[torch.Tensor, bool]:
    """Projecting conflicting gradients; returns (combined, conflicted)."""
    dot = torch.dot(g1, g2)
    if dot >= 0:
        return g1 + g2, False
    p1 = g1 - dot / g2.pow(2).sum().clamp(min=1e-20) * g2
    p2 = g2 - dot / g1.pow(2).sum().clamp(min=1e-20) * g1
    return p1 + p2, True


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    na, nb = a.norm(), b.norm()
    return float(torch.dot(a, b) / (na * nb)) if na > 0 and nb > 0 else 0.0


@dataclass
class InterferenceMonitor:
    """Flags a capability whose loss rose / accuracy fell beyond tolerance vs a reference."""

    reference: Dict[str, Dict[str, float]]
    loss_rel_tol: float = 0.5
    loss_abs_tol: float = 0.05
    acc_drop_tol: float = 0.05

    def check(self, current: Dict[str, Dict[str, float]]) -> Dict[str, Any]:
        flags = {}
        for task, ref in self.reference.items():
            cur = current[task]
            dloss = cur["loss"] - ref["loss"]
            dacc = cur["accuracy"] - ref["accuracy"]
            loss_flag = dloss > max(self.loss_abs_tol, self.loss_rel_tol * ref["loss"])
            acc_flag = dacc < -self.acc_drop_tol
            flags[task] = {"loss_change": round(dloss, 4), "accuracy_change": round(dacc, 4),
                           "interference": bool(loss_flag or acc_flag)}
        return {"per_task": flags, "any_interference": any(v["interference"] for v in flags.values())}


def joint_train(fn: ModelFn, groups: Dict[str, List[nn.Parameter]], data: Dict[str, Sequence[str]],
                cfg: JointConfig, probe: Optional[Dict[str, Sequence[str]]] = None,
                gates_fn: Optional[Callable[[], Dict[str, float]]] = None,
                gate_params: Optional[List[nn.Parameter]] = None,
                aux_fn: Optional[Callable[[], torch.Tensor]] = None) -> Dict[str, Any]:
    """Train on the union of capabilities in ``data`` (exactly two tasks for conflict measures)."""
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    tasks = sorted(data)
    if cfg.mitigation == "freeze_sources":
        train_groups = {"fusion": groups.get("fusion", [])}
    else:
        train_groups = {k: v for k, v in groups.items() if v}
    all_groups = {k: v for k, v in groups.items() if v}
    for ps in all_groups.values():
        for p in ps:
            p.requires_grad_(False)
    params, names = [], []
    seen = set()
    for gname, ps in train_groups.items():
        for p in ps:
            if id(p) not in seen:
                seen.add(id(p))
                p.requires_grad_(True)
                params.append(p)
                names.append(gname)
    if not params:
        raise ValueError("no trainable parameters")
    fusion_ids = {id(p) for p in groups.get("fusion", [])}
    pg = [{"params": [p for p in params if id(p) not in fusion_ids], "lr": cfg.lr},
          {"params": [p for p in params if id(p) in fusion_ids], "lr": cfg.fusion_lr or cfg.lr}]
    opt = torch.optim.AdamW([g for g in pg if g["params"]], weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 20) * max(0.1, 1 - s / max(1, cfg.steps)))
    group_slices: Dict[str, List[int]] = {}
    for i, n in enumerate(names):
        group_slices.setdefault(n, []).append(i)

    log: List[Dict[str, Any]] = []
    evals: List[Dict[str, Any]] = []
    cosines, nonfinite, conflicts = [], 0, 0
    for step in range(cfg.steps):
        batches = {t: rng.sample(list(data[t]), min(cfg.batch_per_task, len(data[t]))) for t in tasks}
        separate = cfg.mitigation == "pcgrad" or (cfg.conflict_every and step % cfg.conflict_every == 0)
        losses: Dict[str, torch.Tensor] = {}
        extra = torch.zeros(())
        if separate:
            flat = {}
            for t in tasks:
                lg, b = fn(batches[t])
                losses[t] = answer_loss(lg, b)
                reg = torch.zeros(())
                if aux_fn is not None and cfg.aux_coef:
                    reg = reg + cfg.aux_coef * aux_fn()
                gr = torch.autograd.grad(losses[t] + reg / len(tasks), params, allow_unused=True)
                flat[t] = _flat(gr, params)
            g1, g2 = flat[tasks[0]], flat[tasks[-1]]
            c = cosine(g1, g2)
            cosines.append({"step": step, "cos_all": round(c, 4),
                            **{f"cos_{gname}": round(cosine(_sel(g1, params, idx), _sel(g2, params, idx)), 4)
                               for gname, idx in group_slices.items()}})
            if cfg.mitigation == "pcgrad":
                total, conf = pcgrad(g1, g2)
                conflicts += int(conf)
            else:
                total = sum(flat.values())
            total = total / len(tasks)
            if cfg.mitigation == "gate_l2" and gate_params:
                gl = cfg.gate_l2 * sum(torch.tanh(gp).pow(2).sum() for gp in gate_params)
                gg = _flat(torch.autograd.grad(gl, params, allow_unused=True), params)
                total = total + gg
            _assign(total, params)
        else:
            tot = 0
            for t in tasks:
                lg, b = fn(batches[t])
                losses[t] = answer_loss(lg, b)
                tot = tot + losses[t]
            tot = tot / len(tasks)
            if aux_fn is not None and cfg.aux_coef:
                tot = tot + cfg.aux_coef * aux_fn()
            if cfg.mitigation == "gate_l2" and gate_params:
                tot = tot + cfg.gate_l2 * sum(torch.tanh(gp).pow(2).sum() for gp in gate_params)
            opt.zero_grad(set_to_none=True)
            tot.backward()
        finite = all(torch.isfinite(l).item() for l in losses.values()) and all(
            p.grad is None or torch.isfinite(p.grad).all() for p in params)
        gnorms = {gname: float(torch.sqrt(sum((params[i].grad.pow(2).sum() if params[i].grad is not None else torch.zeros(()))
                                             for i in idx))) for gname, idx in group_slices.items()}
        if not finite:
            nonfinite += 1
            opt.zero_grad(set_to_none=True)
            continue
        gn = float(torch.nn.utils.clip_grad_norm_(params, cfg.clip))
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        if step % cfg.log_every == 0 or step == cfg.steps - 1:
            rec = {"step": step, **{f"loss_{t}": round(float(l.detach()), 4) for t, l in losses.items()},
                   "grad_norm": round(gn, 4), **{f"grad_norm_{k}": round(v, 5) for k, v in gnorms.items()}}
            if gates_fn is not None:
                rec["gates"] = {k: round(v, 4) for k, v in gates_fn().items()}
            log.append(rec)
        if probe is not None and cfg.eval_every and (step % cfg.eval_every == 0 or step == cfg.steps - 1):
            evals.append({"step": step, **{t: evaluate(fn, probe[t]) for t in sorted(probe)}})
    for ps in all_groups.values():
        for p in ps:
            p.requires_grad_(True)
    cos_vals = [c["cos_all"] for c in cosines]
    return {
        "config": asdict(cfg), "trainable_groups": sorted(train_groups),
        "trainable_parameters": int(sum(p.numel() for p in params)),
        "log": log, "probe_curve": evals, "gradient_cosines": cosines,
        "summary": {
            "nonfinite_steps": nonfinite,
            "final_losses": {k: v for k, v in log[-1].items() if k.startswith("loss_")} if log else {},
            "max_grad_norm": max(r["grad_norm"] for r in log) if log else None,
            "mean_grad_cosine": round(sum(cos_vals) / len(cos_vals), 4) if cos_vals else None,
            "fraction_conflicting_steps": round(sum(c < 0 for c in cos_vals) / len(cos_vals), 4) if cos_vals else None,
            "pcgrad_projections": conflicts,
            "min_group_grad_norm_seen": {g: min(r.get(f"grad_norm_{g}", 0.0) for r in log) for g in group_slices} if log else {},
            "max_group_grad_norm_seen": {g: max(r.get(f"grad_norm_{g}", 0.0) for r in log) for g in group_slices} if log else {},
        },
    }


def _sel(flat: torch.Tensor, params: Sequence[nn.Parameter], idx: List[int]) -> torch.Tensor:
    offs, o = [], 0
    for p in params:
        offs.append(o)
        o += p.numel()
    return torch.cat([flat[offs[i]:offs[i] + params[i].numel()] for i in idx])


def _assign(flat: torch.Tensor, params: Sequence[nn.Parameter]) -> None:
    o = 0
    for p in params:
        n = p.numel()
        p.grad = flat[o:o + n].view_as(p).clone()
        o += n


# ---------------------------------------------------------------------------
# Overhead measurement
# ---------------------------------------------------------------------------

def count_parameters(module: nn.Module) -> int:
    seen, n = set(), 0
    for p in module.parameters():
        if id(p) not in seen:
            seen.add(id(p))
            n += p.numel()
    return n


@torch.no_grad()
def measure_flops(module: nn.Module, call: Callable[[], Any]) -> int:
    """Forward FLOPs counted by torch's FlopCounterMode. MoE experts are switched to the
    eager per-expert path while counting (the grouped-mm kernel is not counted), so the
    figure reflects routed (active) expert compute only."""
    from torch.utils.flop_counter import FlopCounterMode
    cfgs = []
    for m in module.modules():
        c = getattr(m, "config", None)
        if c is not None and getattr(c, "model_type", None) == "gpt_oss" and all(c is not x for x, _ in cfgs):
            cfgs.append((c, getattr(c, "_experts_implementation", None)))
            c._experts_implementation = "eager"
    was = module.training
    module.eval()
    try:
        with FlopCounterMode(display=False) as fc:
            call()
        return int(fc.get_total_flops())
    finally:
        module.train(was)
        for c, old in cfgs:
            c._experts_implementation = old
