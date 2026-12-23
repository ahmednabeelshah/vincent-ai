"""Read only check of bridge folding on a loaded model: the production low memory trainer (recompute) against the folded trainer, from identical
parameters, on identical verified program batches. Compares loss, every clipped gradient, the parameters after one AdamW step and step time.
The model's parameters are restored afterwards; nothing is written anywhere."""
from __future__ import annotations

import statistics
import time
from typing import Callable, Dict, List, Optional

import torch

from . import control as C
from . import folded
from . import lowmem as LM
from . import mechanisms as M
from . import native_job as NJ
from . import traces

GRAD_LIMIT, UPDATE_LIMIT, LOSS_LIMIT = 1e-4, 1e-2, 1e-4


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30))


def run_parity(model, tok, cfg: Dict, *, guard: Optional[Callable[[], None]] = None, log: Callable[[str], None] = lambda s: None) -> Dict:
    """cfg: seed, lr, max_len, micro_bs, batches (list of batch sizes), timed_steps."""
    enc = C.ControlEncoder(tok, "digit", "trace", max_len=cfg["max_len"])
    params: List[torch.nn.Parameter] = NJ.make_trainable(model)
    wrapped = M.ControlLM(model, ())
    keys = list(model.state_dict())
    snap, frozen = NJ.snapshot(wrapped), NJ.frozen_fingerprint(wrapped)
    tasks = [t for t in traces.generate(4 * max(cfg["batches"]) + 16, cfg["seed"] + 11) if enc.example(t, 0) is not None]
    out: Dict = {"trainable_params": int(sum(p.numel() for p in params)), "batches": {}}
    for bs in cfg["batches"]:
        batch = tasks[:bs]
        if len(batch) != bs:
            raise ValueError("not enough encodable tasks")
        row: Dict = {"batch": bs, "tokens": int(enc.batch(batch, [0] * bs)[0].numel())}
        ref = None
        for mode in ("recompute", "fold"):
            if guard:
                guard()
            NJ.restore(wrapped, snap)
            kw = dict(lr=cfg["lr"], bs=bs, seed=cfg["seed"], micro_bs=cfg["micro_bs"])
            tr = (folded.FoldedTrainer if mode == "fold" else LM.LowMemTrainer)(wrapped, enc, **kw)
            try:
                t = time.perf_counter()
                loss = tr.step(batch, 100)
                first = time.perf_counter() - t
                grad = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1) for p in params]).float()
                delta = torch.cat([(p.detach() - snap[n]).reshape(-1) for n, p in wrapped.named_parameters()]).float()
                seconds = []
                for _ in range(cfg["timed_steps"]):
                    if guard:
                        guard()
                    t = time.perf_counter()
                    tr.step(batch, 100)
                    seconds.append(time.perf_counter() - t)
            finally:
                if mode == "fold":
                    tr.close()
                else:
                    LM.disable(wrapped)
            row[mode] = {"loss": loss, "first_step_s": round(first, 3), "step_s": round(statistics.median(seconds), 3)}
            log(f"batch {bs} {mode} done")
            if ref is None:
                ref = (loss, grad, delta)
            else:
                row.update(loss_abs_diff=abs(loss - ref[0]), grad_rel_l2=_rel(grad, ref[1]), update_rel_l2=_rel(delta, ref[2]),
                           speedup=round(row["recompute"]["step_s"] / row["fold"]["step_s"], 3))
            del grad, delta
        out["batches"][str(bs)] = row
    NJ.restore(wrapped, snap)
    out["state_keys_unchanged"] = list(model.state_dict()) == keys
    out["frozen_unchanged"] = NJ.frozen_fingerprint(wrapped) == frozen
    out["parameters_restored"] = all(torch.equal(p, snap[n]) for n, p in wrapped.named_parameters())
    rows = out["batches"].values()
    out["exact"] = all(r["grad_rel_l2"] <= GRAD_LIMIT and r["update_rel_l2"] <= UPDATE_LIMIT and r["loss_abs_diff"] <= LOSS_LIMIT for r in rows)
    return out
