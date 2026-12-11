"""Small, deterministic training loop for GPT-OSS adapters (CPU-testable, GPU-agnostic).

Loss = mean token CE over supervised labels (assistant-only; -100 ignored)
       + aux_coef * Switch balancing loss over router logits (optional; only useful when
         the router or anything upstream of it is trainable).
Schedule: linear warmup then cosine decay to ``min_lr_ratio``.
Early stopping on validation loss with patience; the best adapter state is kept in
memory (and through ``on_checkpoint`` on disk) and restored at the end, so the result
is the validation-selected model, not the last step.
"""
from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, Iterable, Iterator, List, Optional

import torch
from torch.nn import functional as F

from vincent.gptoss.adapters import adapter_state_dict, load_adapter_state_dict


@dataclass(frozen=True)
class MicroBatchStream:
    """Re-iterable lazy device transfer with precomputed CPU supervision counts."""
    token_counts: List[int]
    factory: Callable[[], Iterable[Dict[str, torch.Tensor]]]

    def __iter__(self):
        return iter(self.factory())


@dataclass
class TrainConfig:
    steps: int = 100
    lr: float = 1e-3
    warmup: int = 10
    min_lr_ratio: float = 0.1
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    aux_coef: float = 0.0
    eval_every: int = 20
    patience: int = 3              # evaluations without improvement before stopping
    min_delta: float = 0.0
    seed: int = 0

    def to_json(self):
        return asdict(self)


def lr_at(step: int, cfg: TrainConfig) -> float:
    if step < cfg.warmup:
        return cfg.lr * (step + 1) / cfg.warmup
    t = (step - cfg.warmup) / max(1, cfg.steps - cfg.warmup)
    return cfg.lr * (cfg.min_lr_ratio + (1 - cfg.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * min(t, 1.0))))


def token_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    lg = logits[:, :-1].reshape(-1, logits.shape[-1]).float()
    lb = labels[:, 1:].reshape(-1)
    if not (lb != -100).any():
        raise ValueError("batch has no supervised tokens")
    return F.cross_entropy(lg, lb, ignore_index=-100)


def batch_loss(model, batch: Dict[str, torch.Tensor], aux_coef: float = 0.0) -> Dict[str, torch.Tensor]:
    want_aux = aux_coef > 0
    kw = {k: batch[k] for k in ("input_ids", "attention_mask", "position_ids") if k in batch}
    chunk = getattr(model, "_vincent_ce_chunk", None)       # set by memsave.apply_profile (A10G quality profile)
    if chunk is not None:
        if want_aux:
            raise ValueError("chunked loss does not compute the router auxiliary loss (profiles use aux_coef 0)")
        from vincent.gptoss.memsave import chunked_token_loss
        hidden = model.model(**kw).last_hidden_state
        ce = chunked_token_loss(hidden, batch["labels"], model.lm_head, chunk)
        return {"loss": ce, "ce": ce.detach(), "aux": torch.zeros(())}
    out = model(**kw, output_router_logits=want_aux)
    ce = token_loss(out.logits, batch["labels"])
    loss = ce
    aux = torch.zeros(())
    if want_aux:
        from transformers.models.gpt_oss.modeling_gpt_oss import load_balancing_loss_func
        am = batch.get("attention_mask")
        am = am if isinstance(am, torch.Tensor) and am.dim() == 2 else None
        aux = load_balancing_loss_func(out.router_logits, model.config.num_local_experts,
                                       model.config.num_experts_per_tok, am)
        loss = ce + aux_coef * aux
    return {"loss": loss, "ce": ce.detach(), "aux": aux.detach() if torch.is_tensor(aux) else torch.tensor(aux)}


@torch.no_grad()
def evaluate(model, batches: Iterable[Dict[str, torch.Tensor]]) -> float:
    was = model.training
    model.eval()
    tot, n = 0.0, 0
    for b in batches:
        lb = b["labels"][:, 1:]
        k = int((lb != -100).sum())
        tot += float(batch_loss(model, b)["ce"]) * k
        n += k
    model.train(was)
    return tot / max(n, 1)


def train(model, train_batches: Callable[[int], Dict[str, torch.Tensor]], cfg: TrainConfig,
          val_batches: Optional[Iterable[Dict[str, torch.Tensor]]] = None,
          on_checkpoint: Optional[Callable[[int, Dict], None]] = None,
          start_step: int = 0, optimizer: Optional[torch.optim.Optimizer] = None,
          stop_after: Optional[int] = None, trainer_state: Optional[Dict] = None) -> Dict:
    """``train_batches(step)`` must be a pure function of the step (deterministic resume)."""
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError("no trainable parameters")
    opt = optimizer or torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay, betas=(0.9, 0.999))
    model.train()
    hist: List[Dict] = []
    ts = trainer_state or {}
    best = {"val": ts.get("best_val", float("inf")), "step": ts.get("best_step"), "state": ts.get("best_state")}
    bad_evals = int(ts.get("bad_evals", 0))
    stopped_early = False
    t0 = time.perf_counter()
    step = start_step
    for step in range(start_step, cfg.steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, cfg)
        b = train_batches(step)
        if isinstance(b, MicroBatchStream):
            micro, ntok = b, b.token_counts
        else:
            micro = b if isinstance(b, list) else [b]
            ntok = [int((m["labels"][:, 1:] != -100).sum()) for m in micro]
        tot_tok = max(sum(ntok), 1)
        opt.zero_grad(set_to_none=True)
        agg = {"loss": 0.0, "ce": 0.0, "aux": 0.0}
        for mb, k in zip(micro, ntok, strict=True):
            o = batch_loss(model, mb, cfg.aux_coef)
            if not torch.isfinite(o["loss"]):
                raise FloatingPointError(f"non-finite loss at step {step}")
            (o["loss"] * (k / tot_tok)).backward()
            for key in agg:
                agg[key] += float(o[key].detach()) * k / tot_tok
        out = {key: torch.tensor(v) for key, v in agg.items()}
        gn = torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip) if cfg.grad_clip else torch.tensor(0.0)
        opt.step()
        rec = {"step": step, "loss": float(out["loss"].detach()), "ce": float(out["ce"]), "aux": float(out["aux"]),
               "grad_norm": float(gn), "lr": opt.param_groups[0]["lr"]}
        last = step == cfg.steps - 1
        if val_batches is not None and ((step + 1) % cfg.eval_every == 0 or last):
            v = evaluate(model, val_batches)
            rec["val"] = v
            if v < best["val"] - cfg.min_delta:
                best = {"val": v, "step": step, "state": adapter_state_dict(model)}
                bad_evals = 0
            else:
                bad_evals += 1
            if on_checkpoint is not None:
                on_checkpoint(step, {"optimizer": opt, "val": v, "trainer_state": {
                    "best_val": best["val"], "best_step": best["step"], "best_state": best["state"], "bad_evals": bad_evals}})
            if bad_evals >= cfg.patience:
                hist.append(rec)
                stopped_early = True
                break
        hist.append(rec)
        if stop_after is not None and step + 1 - start_step >= stop_after:
            break
    final_state = {"best_val": best["val"], "best_step": best["step"], "best_state": best["state"], "bad_evals": bad_evals}
    if best["state"] is not None and not (stop_after is not None and not stopped_early and step + 1 < cfg.steps):
        load_adapter_state_dict(model, best["state"])
    return {"trainer_state": final_state, "history": hist, "best_val": best["val"], "best_step": best["step"], "stopped_early": stopped_early,
            "last_step": step, "seconds": time.perf_counter() - t0, "optimizer": opt, "config": cfg.to_json()}
