"""Training-quality controls for the A10G 32B rank-64 run: V5 diagnosis, warmup+cosine LR schedule, LR grid and an LR
range test, validation-based early stopping with best-adapter restore, a selection log proving the test split was not
consulted, small-data guard, and regularisation (LoRA dropout, decoupled weight decay).

V5 diagnosis (runs/gpu_smoke/quant_32b_a10_v5_all_20261209.json; see diagnose_v5):
  * the base model already scored 6/8 with mean holdout loss 0.097 on a 32-item synthetic pool: little headroom, and any
    update that is not strictly helpful shows up as a loss increase;
  * 24 optimizer updates at a CONSTANT lr 1e-4 with no warmup, micro-batch 1, accumulation 1 (per-example gradient
    noise) on 536,870,912 trainable parameters and only 1,444 input tokens (~2.7e-6 tokens per trainable parameter),
    i.e. ~0.75 epochs of 32 near-duplicate templates;
  * holdout loss worsened 0.097 -> 0.254 (x2.6) with accuracy unchanged and one answer emitting a stray "</think>":
    consistent with destabilisation/overfitting to the answer format of a tiny pool, not with learning.
  -> lower peak LR (grid 1e-5, 2e-5, 5e-5), warmup + cosine decay, selection on a validation split distinct from the test
     split with early stopping and best-adapter restore, and refuse to train on so few tokens (small_data_guard).

LR grid justification: V5 showed 1e-4 constant is too aggressive for batch-1 updates of a 536M-parameter rank-64 adapter
with alpha/r = 2 (effective update scale doubles). 5e-5 is half of it; 2e-5 and 1e-5 are the usual range for small-data
LoRA/full fine-tunes where the base is already competent. The range test below gives an empirical upper bound on the
same data; the chosen value is whichever grid point gives the best VALIDATION loss, never the test split.
"""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

LR_GRID = (1e-5, 2e-5, 5e-5)
LR_GRID_JUSTIFICATION = ("V5 used constant 1e-4 (no warmup) with batch 1 and holdout loss rose 0.097 -> 0.254; grid spans "
                         "2x-10x lower peaks (5e-5, 2e-5, 1e-5) with 10% warmup and cosine decay to 10%; selection by "
                         "validation loss only.")


# ------------------------------------------------------------------ V5 diagnosis
def diagnose_v5(report: Dict[str, Any] | str | Path) -> Dict[str, Any]:
    r = json.loads(Path(report).read_text()) if isinstance(report, (str, Path)) else report
    tr, opt, b, a = r["training"], r["optimizer"], r["before"], r["after"]
    tokens, params = tr["input_tokens"], r["trainable_parameters"]
    findings = []
    if b["loss"] < 0.2:
        findings.append(f"base holdout loss already low ({b['loss']:.3f}); {b['correct']}/{b['n']} correct before training "
                        f"on a {tr['synthetic_pool']}-item synthetic pool: little headroom")
    findings.append(f"constant lr {opt['lr']:g} without warmup, micro {opt['micro_batch']} x accum {opt['accumulation']}: "
                    "per-example gradient noise at full step size from step 0")
    findings.append(f"{opt['updates']} updates on {tokens} input tokens for {params:,} trainable parameters "
                    f"({tokens / params:.2e} tokens/parameter): far too little data, overfit/destabilisation expected")
    ratio = a["loss"] / b["loss"]
    findings.append(f"holdout loss worsened {b['loss']:.3f} -> {a['loss']:.3f} (x{ratio:.1f}); accuracy "
                    f"{b['correct']}/{b['n']} -> {a['correct']}/{a['n']} unchanged")
    fund = r.get("funding", {})
    if any("</think>" in x for x in fund.get("after", [])):
        findings.append("a post-training answer contains a stray '</think>': answer-format destabilisation")
    return {"verdict": "quality_not_improved_overfit_or_destabilised", "loss_ratio": ratio,
            "tokens_per_trainable_param": tokens / params, "findings": findings,
            "remedies": ["peak lr grid 1e-5/2e-5/5e-5 with warmup + cosine", "validation split distinct from test, early "
                         "stopping + best-adapter restore", "small-data guard (refuse below threshold)",
                         "assistant-only loss, LoRA dropout, weight decay", "family-balanced easy->hard curriculum",
                         "larger approved source-grounded dataset"]}


# ------------------------------------------------------------------ LR schedule
@dataclass(frozen=True)
class LRSchedule:
    """Linear warmup from peak/warmup_steps to peak, then cosine decay to min_lr_fraction * peak at total_steps."""
    peak_lr: float
    total_steps: int
    warmup_steps: int
    min_lr_fraction: float = 0.1

    @classmethod
    def from_fraction(cls, peak_lr: float, total_steps: int, warmup_fraction: float = 0.1,
                      min_lr_fraction: float = 0.1) -> "LRSchedule":
        return cls(peak_lr, total_steps, max(1, math.ceil(warmup_fraction * total_steps)), min_lr_fraction)

    def __post_init__(self):
        if not (self.peak_lr > 0 and self.total_steps >= 1 and 0 <= self.warmup_steps <= self.total_steps
                and 0 <= self.min_lr_fraction <= 1):
            raise ValueError(f"invalid LR schedule {self}")

    def lr_at(self, step: int) -> float:
        """LR used for optimizer update number `step` (0-based)."""
        if step < self.warmup_steps:
            return self.peak_lr * (step + 1) / self.warmup_steps
        span = max(1, self.total_steps - self.warmup_steps)
        p = min(1.0, (step - self.warmup_steps) / span)
        return self.peak_lr * (self.min_lr_fraction + (1 - self.min_lr_fraction) * 0.5 * (1 + math.cos(math.pi * p)))

    def apply(self, optimizer, step: int) -> float:
        """Set every param group's lr (works with any torch optimizer, including the V5 CPU AdamW)."""
        lr = self.lr_at(step)
        for g in optimizer.param_groups:
            g["lr"] = lr
        return lr

    def preview(self, points: int = 6) -> List[Dict[str, float]]:
        steps = sorted({0, self.warmup_steps - 1, self.warmup_steps, self.total_steps - 1}
                       | {round(i * (self.total_steps - 1) / max(1, points - 1)) for i in range(points)})
        return [{"step": s, "lr": self.lr_at(s)} for s in steps if 0 <= s < self.total_steps]


# ------------------------------------------------------------------ LR range test (method; run on CPU tiny model here)
def lr_range_test(params: Sequence, step_loss: Callable[[int], Any], make_optimizer: Callable[[Sequence, float], Any],
                  lr_min: float = 1e-7, lr_max: float = 1e-1, steps: int = 40, smooth: float = 0.6,
                  diverge_factor: float = 4.0) -> Dict[str, Any]:
    """Smith-style range test: lr grows geometrically lr_min -> lr_max over `steps` updates; step_loss(i) returns the
    (differentiable) training loss of batch i. Stops when the smoothed loss exceeds diverge_factor x its minimum or is
    non-finite. The trainable parameters are restored afterwards (the test never leaves a trained adapter behind).
    Suggestion: lr at the minimum smoothed loss / 10 (conservative), capped by the steepest-descent lr."""
    import torch
    snapshot = [p.detach().clone() for p in params]
    opt = make_optimizer(params, lr_min)
    mult = (lr_max / lr_min) ** (1 / max(1, steps - 1))
    lrs, raw, sm = [], [], []
    best, avg, diverged = math.inf, None, False
    try:
        for i in range(steps):
            lr = lr_min * mult ** i
            for g in opt.param_groups:
                g["lr"] = lr
            opt.zero_grad(set_to_none=True)
            loss = step_loss(i)
            val = float(loss.detach())
            if not math.isfinite(val):
                diverged = True
                break
            loss.backward()
            opt.step()
            avg = val if avg is None else smooth * avg + (1 - smooth) * val
            lrs.append(lr)
            raw.append(val)
            sm.append(avg)
            best = min(best, avg)
            if avg > diverge_factor * best:
                diverged = True
                break
    finally:
        with torch.no_grad():
            for p, s in zip(params, snapshot):
                p.copy_(s)
    if not sm:
        return {"lrs": [], "losses": [], "suggested_lr": None, "diverged": diverged}
    i_min = min(range(len(sm)), key=sm.__getitem__)
    slopes = [(sm[i + 1] - sm[i]) / (math.log(lrs[i + 1]) - math.log(lrs[i])) for i in range(len(sm) - 1)]
    i_steep = min(range(len(slopes)), key=slopes.__getitem__) if slopes else 0
    suggested = min(lrs[i_min] / 10, lrs[i_steep])
    return {"lrs": lrs, "losses": raw, "smoothed": sm, "lr_at_min_loss": lrs[i_min], "steepest_lr": lrs[i_steep],
            "suggested_lr": suggested, "diverged": diverged, "diverged_at_lr": lrs[-1] if diverged else None,
            "note": "method only; on the 32B model run it with the V5 offload path on train batches, never test"}


def pick_from_grid(suggested_lr: Optional[float], grid: Sequence[float] = LR_GRID) -> List[float]:
    """Grid points not above the range-test suggestion (all of them if there is no suggestion)."""
    if suggested_lr is None:
        return list(grid)
    keep = [g for g in grid if g <= suggested_lr]
    return keep or [min(grid)]


# ------------------------------------------------------------------ early stopping + selection log
@dataclass
class EarlyStopper:
    """Validation-based early stopping. update() returns True when patience is exhausted. `best_ref` is whatever the
    caller used to persist the best adapter (e.g. an adapter_store checkpoint id); restore it with restore_best()."""
    patience: int = 3
    min_delta: float = 0.0
    mode: str = "min"
    best: Optional[float] = None
    best_step: Optional[int] = None
    best_ref: Any = None
    bad_rounds: int = 0
    stopped: bool = False
    history: List[Dict[str, Any]] = field(default_factory=list)

    def __post_init__(self):
        if self.mode not in ("min", "max") or self.patience < 1 or self.min_delta < 0:
            raise ValueError("mode min|max, patience >= 1, min_delta >= 0")

    def improved(self, value: float) -> bool:
        if self.best is None:
            return True
        return value < self.best - self.min_delta if self.mode == "min" else value > self.best + self.min_delta

    def update(self, step: int, value: float, ref: Any = None) -> bool:
        if not math.isfinite(value):
            self.history.append({"step": step, "value": value, "improved": False, "nonfinite": True})
            self.stopped = True
            return True
        imp = self.improved(value)
        if imp:
            self.best, self.best_step, self.best_ref, self.bad_rounds = value, step, ref, 0
        else:
            self.bad_rounds += 1
        self.history.append({"step": step, "value": value, "improved": imp, "ref": ref})
        self.stopped = self.bad_rounds >= self.patience
        return self.stopped

    def state(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_state(cls, st: Dict[str, Any]) -> "EarlyStopper":
        return cls(**st)


class SelectionLog:
    """selection_log.json consumed by the quality gates. test_accessed comes from the SplitGuard (not the caller)."""

    def __init__(self, guard, metric: str = "validation_loss", mode: str = "min", run: Optional[Dict[str, Any]] = None):
        self.guard, self.metric, self.mode, self.run = guard, metric, mode, dict(run or {})
        self.considered: List[Dict[str, Any]] = []

    def consider(self, step: int, value: float, checkpoint: Optional[Dict[str, Any]] = None, **metrics: Any) -> None:
        self.considered.append({"step": step, self.metric: value, "checkpoint": checkpoint or {}, **metrics})

    def to_dict(self, stopper: EarlyStopper) -> Dict[str, Any]:
        """Training-side fields plus the quality-gate schema (vincent.quant.evaluation.gates): every selection
        decision names the dataset it used (the validation split), validation prompt hashes let the gate prove
        disjointness from the frozen test set, and log_sha256 makes edits detectable."""
        from vincent.datafactory.corpus.guard import prompt_hash
        from vincent.quant.evaluation.gates import SELECTION_SCHEMA
        from vincent.quant.evaluation.protocol import sha256_json
        # Match the checkpoint id too: an LR grid considers the same step numbers once per learning rate.
        chosen = next((c for c in self.considered if c["step"] == stopper.best_step and stopper.best_ref is not None
                       and (c.get("checkpoint") or {}).get("id") == stopper.best_ref), None)
        if chosen is None:
            chosen = next((c for c in self.considered if c["step"] == stopper.best_step), None)
        val_id = self.guard.validation_sha256
        decisions = [{"kind": "early_stopping", "dataset_sha256": val_id, "split": "validation",
                      "step": c["step"], "metric": self.metric, "value": c.get(self.metric)} for c in self.considered]
        if chosen is not None:
            decisions.append({"kind": "checkpoint_selection", "dataset_sha256": val_id, "split": "validation",
                              "step": chosen["step"], "metric": self.metric, "value": chosen.get(self.metric)})
        for extra in self.run.get("selection_decisions", []):   # e.g. LR grid choice, also made on validation
            decisions.append({"dataset_sha256": val_id, "split": "validation", **extra})
        val_prompts = []
        for row in self.guard.validation:
            users = [m["content"] for m in row.get("messages", []) if m.get("role") == "user"]
            text = row.get("prompt") or (users[-1] if users else "")
            if text:
                val_prompts.append(prompt_hash(text))
        d = {"schema": SELECTION_SCHEMA, "validation_set_id": val_id, "validation_prompt_hashes": val_prompts,
             "validation_item_hashes": [], "decisions": decisions,
             "split_used_for_selection": "validation", "test_accessed": bool(self.guard.test_accessed_before_selection),
                "test_accesses_after_selection": sum(1 for a in self.guard.test_access_log if a["after_selection"]),
                "selection_metric": self.metric, "mode": self.mode, "patience": stopper.patience,
                "min_delta": stopper.min_delta, "stopped_early": stopper.stopped,
                "checkpoints_considered": self.considered, "chosen": chosen,
                "validation_sha256": self.guard.validation_sha256, "train_sha256": self.guard.train_sha256,
                "test_sha256_commitment": self.guard.test_sha256, "split_sizes": self.guard.sizes(),
                "run": self.run, "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        d = json.loads(json.dumps(d, sort_keys=True, default=str))   # hash exactly what is written
        d["log_sha256"] = sha256_json(d)
        return d

    def write(self, path: Path | str, stopper: EarlyStopper) -> Dict[str, Any]:
        """Atomic write. Finalizes the guard: from now on test reads are post-selection (final evaluation only)."""
        d = self.to_dict(stopper)
        if d["chosen"] is None:
            raise RuntimeError("no checkpoint chosen: nothing was evaluated on the validation split")
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(json.dumps(d, indent=2, sort_keys=True, default=str))
        os.replace(tmp, p)
        self.guard.finalize_selection()
        return d


# ------------------------------------------------------------------ small-data guard
class SmallDataRefused(RuntimeError):
    pass


def small_data_guard(train_tokens: int, trainable_params: int, *, refuse_ratio: float = 1e-4, warn_ratio: float = 1e-3,
                     planned_token_passes: Optional[float] = None, allow_feasibility_only: bool = False) -> Dict[str, Any]:
    """Refuse when unique supervised (assistant) train tokens < refuse_ratio x trainable params (32B rank 64: 53,687
    tokens); warn below warn_ratio (536,871 tokens). V5 had 1,444 input tokens = 2.7e-6 per parameter. Also warns when
    the plan repeats the data more than 3 times (planned_token_passes = tokens processed / unique tokens).
    allow_feasibility_only=True downgrades the refusal to a recorded warning: such a run may not claim quality."""
    ratio = train_tokens / max(1, trainable_params)
    warnings = []
    verdict = "ok"
    if ratio < refuse_ratio:
        msg = (f"{train_tokens:,} train tokens for {trainable_params:,} trainable parameters (ratio {ratio:.2e} < "
               f"{refuse_ratio:.0e}): overfitting near-certain")
        if not allow_feasibility_only:
            raise SmallDataRefused(msg + "; expand the approved dataset (or set allow_feasibility_only for a "
                                         "feasibility-only run that claims nothing about quality)")
        verdict = "feasibility_only"
        warnings.append(msg)
    elif ratio < warn_ratio:
        verdict = "warn"
        warnings.append(f"token/parameter ratio {ratio:.2e} < {warn_ratio:.0e}: high overfit risk; rely on validation "
                        "early stopping")
    if planned_token_passes is not None and planned_token_passes > 3:
        warnings.append(f"plan repeats the training tokens {planned_token_passes:.1f}x (> 3 epochs): overfit risk")
        verdict = "warn" if verdict == "ok" else verdict
    return {"verdict": verdict, "train_tokens": train_tokens, "trainable_params": trainable_params,
            "tokens_per_param": ratio, "refuse_below": math.ceil(refuse_ratio * trainable_params),
            "warn_below": math.ceil(warn_ratio * trainable_params), "warnings": warnings,
            "quality_claim_allowed": verdict != "feasibility_only"}


# ------------------------------------------------------------------ regularisation
def lora_config(rank: int = 64, alpha: int = 128, dropout: float = 0.05, target_modules: Any = "all-linear"):
    """peft LoraConfig with the locked rank/alpha/targets; dropout is the only regularisation knob here."""
    from peft import LoraConfig
    return LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=dropout, target_modules=target_modules,
                      task_type="CAUSAL_LM")


def param_groups(model, weight_decay: float) -> List[Dict[str, Any]]:
    """Decoupled weight decay on LoRA matrices; none on any 1-D trainable tensor (biases / norms, if trainable)."""
    decay, no_decay = [], []
    for p in model.parameters():
        if p.requires_grad:
            (decay if p.ndim >= 2 else no_decay).append(p)
    groups = [{"params": decay, "weight_decay": weight_decay}]
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    return groups


def make_adamw(model, lr: float, weight_decay: float, betas=(0.9, 0.95)):
    """CPU-test stand-in for the V5 CPU AdamW (same torch.optim.AdamW algorithm; V5's device placement is not here)."""
    import torch
    return torch.optim.AdamW(param_groups(model, weight_decay), lr=lr, betas=betas)
