"""Generic, resumable trainer.

Features: gradient accumulation, bf16/fp16 autocast (GPU) , gradient checkpointing (model-side flag), cosine LR with
warmup, global-norm clipping, atomic checkpoints (tmp + os.replace) with keep-last-k, automatic recovery
(resume='auto' picks the newest loadable checkpoint, skipping corrupted ones), early stopping with best-weights
restore, SIGTERM-safe emergency checkpoint (spot/pre-emption), JSONL metrics.
Determinism contract: `batch_fn(step)` must be a pure function of `step` -> resuming reproduces the uninterrupted
run bit-for-bit on CPU (tested).
"""
from __future__ import annotations

import json
import math
import os
import signal
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch


@dataclass
class TrainerConfig:
    steps: int = 1000
    lr: float = 2e-3
    min_lr_frac: float = 0.1
    warmup: int = 50
    weight_decay: float = 0.0
    betas: Tuple[float, float] = (0.9, 0.95)
    grad_clip: float = 1.0
    accum: int = 1
    precision: str = "fp32"          # fp32 | bf16 | fp16
    ckpt_every: int = 200
    keep_last: int = 2
    eval_every: int = 0
    patience: int = 0                # 0 = disabled; counts eval rounds without improvement
    min_delta: float = 1e-4
    mode: str = "max"                # eval metric direction
    seed: int = 0
    log_every: int = 50


def lr_at(step: int, c: TrainerConfig) -> float:
    if step < c.warmup:
        return c.lr * (step + 1) / c.warmup
    p = (step - c.warmup) / max(1, c.steps - c.warmup)
    return c.lr * (c.min_lr_frac + (1 - c.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * min(1.0, p))))


class Trainer:
    def __init__(self, model: torch.nn.Module, loss_fn: Callable[[torch.nn.Module, Any], Tuple[torch.Tensor, Dict[str, float]]],
                 batch_fn: Callable[[int], Any], cfg: TrainerConfig, ckpt_dir: Optional[Path] = None,
                 eval_fn: Optional[Callable[[torch.nn.Module], float]] = None, params: Optional[List[torch.nn.Parameter]] = None,
                 extra_state: Optional[Dict[str, Any]] = None):
        self.model, self.loss_fn, self.batch_fn, self.cfg, self.eval_fn = model, loss_fn, batch_fn, cfg, eval_fn
        self.dir = Path(ckpt_dir) if ckpt_dir else None
        self.params = params or [p for p in model.parameters() if p.requires_grad]
        self.opt = torch.optim.AdamW(self.params, lr=cfg.lr, betas=cfg.betas, weight_decay=cfg.weight_decay)
        self.step, self.best, self.bad_rounds, self.history = 0, None, 0, []
        self.stopped_early, self._term = False, False
        self._best_mem: Optional[Dict[str, torch.Tensor]] = None   # in-memory best weights when no ckpt_dir
        self.extra = extra_state if extra_state is not None else {}
        if self.dir:
            self.dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ checkpointing
    def _trainable_state(self) -> Dict[str, torch.Tensor]:
        names = {n for n, p in self.model.named_parameters() if p.requires_grad}
        return {k: v for k, v in self.model.state_dict().items() if k in names or k in self._buffers()}

    def _buffers(self):
        return {n for n, _ in self.model.named_buffers()}

    def save(self, tag: Optional[str] = None) -> Optional[Path]:
        if not self.dir:
            return None
        tag = tag or f"step_{self.step:08d}"
        tmp, final = self.dir / f".{tag}.tmp", self.dir / f"{tag}.pt"
        torch.save({"step": self.step, "model": self._trainable_state(), "opt": self.opt.state_dict(), "best": self.best,
                    "bad_rounds": self.bad_rounds, "history": self.history, "cfg": asdict(self.cfg), "extra": self.extra}, tmp)
        os.replace(tmp, final)
        if tag.startswith("step_"):
            for old in sorted(self.dir.glob("step_*.pt"))[:-self.cfg.keep_last]:
                old.unlink(missing_ok=True)
        return final

    def resume(self) -> bool:
        """Load the newest loadable checkpoint (corrupted/partial files are skipped). Returns True if resumed."""
        if not self.dir:
            return False
        for p in sorted(self.dir.glob("step_*.pt"), reverse=True):
            try:
                ck = torch.load(p, map_location="cpu", weights_only=True)   # no pickle code execution (ws_security)
                self.model.load_state_dict(ck["model"], strict=False)
                self.opt.load_state_dict(ck["opt"])
                self.step, self.best, self.bad_rounds, self.history = ck["step"], ck["best"], ck["bad_rounds"], ck["history"]
                self.extra.update(ck.get("extra", {}))
                return True
            except Exception:  # noqa: BLE001 - corrupted checkpoint: fall back to the previous one
                continue
        return False

    def _install_sigterm(self):
        try:
            signal.signal(signal.SIGTERM, lambda *_: setattr(self, "_term", True))
        except ValueError:      # not in main thread
            pass

    # ------------------------------------------------------------------ loop
    def train(self, resume: str = "auto", stop_at: Optional[int] = None, log_path: Optional[Path] = None) -> Dict[str, Any]:
        c = self.cfg
        if resume == "auto":
            self.resume()
        self._install_sigterm()
        self.model.train()
        end = min(c.steps, stop_at) if stop_at else c.steps
        amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(c.precision)
        scaler = self._make_scaler()
        dev = next(self.model.parameters()).device.type
        t0 = time.time()
        while self.step < end and not self.stopped_early:
            for g in self.opt.param_groups:
                g["lr"] = lr_at(self.step, c)
            tot, mets = 0.0, {}
            for micro in range(c.accum):
                batch = self.batch_fn(self.step * c.accum + micro)
                with torch.autocast(device_type=dev, dtype=amp_dtype, enabled=amp_dtype is not None):
                    loss, m = self.loss_fn(self.model, batch)
                (scaler.scale(loss / c.accum) if scaler else loss / c.accum).backward()
                tot += float(loss.detach()) / c.accum
                for k, v in m.items():
                    mets[k] = mets.get(k, 0.0) + v / c.accum
            if scaler:
                scaler.unscale_(self.opt)
            gn = float(torch.nn.utils.clip_grad_norm_(self.params, c.grad_clip)) if c.grad_clip else 0.0
            if not math.isfinite(gn):                     # skip a poisoned step (inf/nan) instead of corrupting weights
                if scaler:      # unscale_ recorded found_inf: update() backs off the scale and resets the per-step state
                    scaler.update()     # (without it the next unscale_ raises and the scale never shrinks)
                self.opt.zero_grad(set_to_none=True)
                self.step += 1
                continue
            (scaler.step(self.opt), scaler.update()) if scaler else self.opt.step()
            self.opt.zero_grad(set_to_none=True)
            self.step += 1
            if c.log_every and self.step % c.log_every == 0 or self.step == end:
                rec = {"step": self.step, "loss": tot, "lr": self.opt.param_groups[0]["lr"], "gnorm": gn, "s": round(time.time() - t0, 2), **mets}
                self.history.append(rec)
                if log_path:
                    with open(log_path, "a") as f:
                        f.write(json.dumps(rec) + "\n")
            if c.eval_every and self.eval_fn and self.step % c.eval_every == 0:
                self._eval_round()
            if self.dir and (self.step % c.ckpt_every == 0 or self._term):
                self.save()
            if self._term:
                break
        if self.dir and self.step % c.ckpt_every:
            self.save()
        if self.stopped_early:
            if self.dir and (self.dir / "best.pt").exists():
                self.model.load_state_dict(torch.load(self.dir / "best.pt", weights_only=True)["model"], strict=False)
            elif self._best_mem is not None:
                self.model.load_state_dict(self._best_mem, strict=False)
        return {"step": self.step, "stopped_early": self.stopped_early, "best": self.best, "final_loss": next((h["loss"] for h in reversed(self.history) if "loss" in h), None)}

    def _make_scaler(self) -> Optional["torch.amp.GradScaler"]:
        """Loss scaler for fp16 on CUDA (bf16/fp32 need none). Overridable (tests use a CPU scaler)."""
        return torch.amp.GradScaler("cuda") if self.cfg.precision == "fp16" and torch.cuda.is_available() else None

    def _eval_round(self) -> None:
        c = self.cfg
        was = self.model.training
        self.model.eval()
        with torch.no_grad():
            v = float(self.eval_fn(self.model))
        self.model.train(was)
        better = self.best is None or (v > self.best + c.min_delta if c.mode == "max" else v < self.best - c.min_delta)
        self.history.append({"step": self.step, "eval": v})
        if better:
            self.best, self.bad_rounds = v, 0
            if self.dir:
                torch.save({"model": self._trainable_state(), "step": self.step}, self.dir / "best.pt")
            else:
                self._best_mem = {k: v.detach().clone() for k, v in self._trainable_state().items()}
        else:
            self.bad_rounds += 1
            if c.patience and self.bad_rounds >= c.patience:
                self.stopped_early = True
