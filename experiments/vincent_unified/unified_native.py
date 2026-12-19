"""Actual-model learning-core experiment: read-only baseline and lm_head-scoped matched acquisition.

Engine free on purpose. Everything here works on any VincentNativeLM compatible module plus its tokenizer, so the same
code is tested offline on the stand-in testbed and run on the private parent. No checkpoint is saved, the parent volume is
only read, the only output is a small receipt in private scratch, and promotion is never allowed. The matched comparison asks one question:

    With the body frozen and only lm_head.weight trainable, does verified step supervision on digit-atomic tokens
    (resp=scratch2, enc=digit) acquire more of the verified task families than plain answer supervision (resp=direct,
    enc=bpe, the native format) at identical optimizer steps, batch size, learning rate and preservation term?

Training uses cached final hidden states of the frozen body. That is exact for a causal body whose only trainable
parameter is the output projection, and readout_parity recomputes it on a real row before every arm.
"""
from __future__ import annotations

import contextlib
import math
import time
from typing import Callable, Dict, List, Sequence

import torch
import torch.nn.functional as F

from vincent.learning_core import tasks as T
from vincent.learning_core.cycle import decide
from vincent.learning_core.encoding import Encoder
from vincent.learning_core.train import greedy_generate, max_new_for, teacher_forced

PANEL_SEED = 20261219
NATIVE = {"enc": "bpe", "resp": "direct"}
CANDIDATE = {"enc": "digit", "resp": "scratch2"}
ARMS = {"direct": NATIVE, "scratch2": CANDIDATE}
FLAGS = {"actual_model_claim_allowed": False, "promotion_allowed": False, "remote_bytes_written": 0}


def require(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError(msg)


def build_panel(per_family: int, seed: int = PANEL_SEED) -> List[T.Task]:
    """Held-out test tasks, exactly per_family per family, in a fixed order."""
    pool = T.generate(per_family * len(T.FAMILIES) * 6, split="test", seed=seed, strict=False)
    by = {f: [] for f in T.FAMILIES}
    for t in pool:
        if len(by[t.family]) < per_family:
            by[t.family].append(t)
    require(all(len(v) == per_family for v in by.values()), "panel could not be balanced")
    return [t for f in T.FAMILIES for t in by[f]]


def build_train(n: int, seed: int) -> List[T.Task]:
    return T.generate(n, split="train", seed=seed, strict=False)


def encoder(tok, fmt: Dict[str, str], max_len: int) -> Encoder:
    return Encoder(tok, fmt["enc"], fmt["resp"], max_len=max_len)


def evaluate_panel(model, enc: Encoder, tasks: Sequence[T.Task], guard: Callable[[], None], chunk: int = 8) -> dict:
    """Greedy exact match under the verified checker, with a resource guard between chunks."""
    texts: List[str] = []
    for i in range(0, len(tasks), chunk):
        guard()
        part = list(tasks[i:i + chunk])
        texts += greedy_generate(model, enc, part, max_new_for(enc, part), batch=chunk)
    ok = [T.verify(t, x, enc.resp_mode) for t, x in zip(tasks, texts)]
    fam: Dict[str, List[bool]] = {}
    for t, o in zip(tasks, ok):
        fam.setdefault(t.family, []).append(o)
    return {"em": sum(ok) / len(ok), "n": len(ok), "by_family": {k: sum(v) / len(v) for k, v in sorted(fam.items())}}


def head_feature_rows(model, enc: Encoder, tasks: Sequence[T.Task], guard: Callable[[], None], batch: int = 8):
    """Frozen-body final hidden states and next-token targets at every supervised position."""
    model.eval()
    hs, ys = [], []
    with torch.no_grad():
        for i in range(0, len(tasks), batch):
            guard()
            x, y = enc.batch(tasks[i:i + batch])
            h = model(x)["hidden"][:, :-1]
            tgt = y[:, 1:]
            m = tgt != -100
            hs.append(h[m].detach().clone())
            ys.append(tgt[m].detach().clone())
    h, y = torch.cat(hs), torch.cat(ys)
    require(bool(torch.isfinite(h).all()) and len(y) > 0, "invalid cached features")
    return h, y


def readout_parity(model, enc: Encoder, tasks: Sequence[T.Task], h: torch.Tensor, atol: float = 2e-4) -> None:
    """Cached rows must reproduce the model's own logits for the first task, otherwise caching is not exact."""
    first = next(t for t in tasks if enc.example(t) is not None)
    x, y = enc.batch([first])
    with torch.no_grad():
        out = model(x)
        m = (y[:, 1:] != -100)[0]
        native = out["logits"][0, :-1][m]
        cached = model.lm_head(h[: int(m.sum())])
    require(native.shape == cached.shape and torch.allclose(native, cached, atol=atol, rtol=atol), "cached readout parity")


def cosine(step: int, total: int, base: float, warmup: int = 20, floor: float = 0.1) -> float:
    if step < warmup:
        return base * (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return base * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * p)))


def train_head(weight: torch.Tensor, h: torch.Tensor, y: torch.Tensor, *, steps: int, lr: float, bs: int, seed: int,
               ref_h: torch.Tensor = None, ref_p: torch.Tensor = None, kl: float = 0.0, clip: float = 1.0) -> torch.Tensor:
    """AdamW on a detached copy of the output projection. ref_h/ref_p: parent distributions to stay close to (KL)."""
    require(steps >= 1 and bs >= 1 and h.shape[0] == y.shape[0], "head training arguments")
    w = weight.detach().clone().requires_grad_(True)
    opt = torch.optim.AdamW([w], lr=lr, weight_decay=0.0)
    gen = torch.Generator().manual_seed(seed)
    for s in range(steps):
        for g in opt.param_groups:
            g["lr"] = cosine(s, steps, lr)
        idx = torch.randint(0, h.shape[0], (bs,), generator=gen)
        loss = F.cross_entropy(h[idx] @ w.T, y[idx])
        if kl > 0 and ref_h is not None:
            j = torch.randint(0, ref_h.shape[0], (min(bs, ref_h.shape[0]),), generator=gen)
            loss = loss + kl * F.kl_div(F.log_softmax(ref_h[j] @ w.T, -1), ref_p[j], reduction="batchmean")
        require(bool(torch.isfinite(loss)), "non-finite head loss")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([w], clip)
        opt.step()
    return w.detach()


@contextlib.contextmanager
def head_swapped(model, w: torch.Tensor):
    """Temporarily install a trained output projection, then restore the parent bytes exactly."""
    original = model.lm_head.weight.detach().clone()
    try:
        with torch.no_grad():
            model.lm_head.weight.copy_(w)
        yield
    finally:
        with torch.no_grad():
            model.lm_head.weight.copy_(original)
        require(torch.equal(model.lm_head.weight, original), "parent head not restored")


def response_ce(model, enc: Encoder, tasks: Sequence[T.Task]) -> dict:
    return teacher_forced(model, enc, list(tasks), bs=8)


def measure_latency(model, tok, tasks: Sequence[T.Task], max_len: int) -> dict:
    """Seconds for one teacher-forced forward at batch 8, so the next run can be budgeted from a measured number."""
    enc = encoder(tok, NATIVE, max_len)
    x, _ = enc.batch(tasks[:8])
    model.eval()
    with torch.no_grad():
        t0 = time.monotonic()
        model(x)
        fwd = time.monotonic() - t0
    return {"batch": int(x.shape[0]), "seq": int(x.shape[1]), "forward_seconds": fwd}


def run_baseline(model, tok, cfg: dict, guard: Callable[[], None]) -> dict:
    """Read-only parent evaluation in its native format. Zero optimizer steps."""
    panel = build_panel(cfg["per_family"])
    enc = encoder(tok, NATIVE, cfg["max_len"])
    t0 = time.monotonic()
    res = evaluate_panel(model, enc, panel, guard)
    return {"optimizer_steps": 0, "format": NATIVE, "panel_n": len(panel), "native": res,
            "native_tf": response_ce(model, enc, panel), "eval_seconds": time.monotonic() - t0,
            "latency": measure_latency(model, tok, panel, cfg["max_len"]), **FLAGS}


def run_scoped(model, tok, cfg: dict, guard: Callable[[], None], emit: Callable[[dict], None] = lambda doc: None) -> dict:
    """Matched lm_head-only acquisition. Arms share steps, batch, lr, preservation term, seeds and the held-out panel."""
    panel = build_panel(cfg["per_family"])
    replay = build_train(cfg["n_replay"], PANEL_SEED + 7)
    native_enc = encoder(tok, NATIVE, cfg["max_len"])
    w0 = model.lm_head.weight.detach().clone()
    ref_h, _ = head_feature_rows(model, native_enc, replay, guard)
    ref_p = F.softmax(ref_h @ w0.T, -1)
    base_native = evaluate_panel(model, native_enc, panel, guard)
    emit({"stage": "BASELINE_DONE", "baseline_native": base_native})
    arms: Dict[str, Dict[int, dict]] = {a: {} for a in ARMS}
    steps = 0
    for name, fmt in ARMS.items():
        enc = encoder(tok, fmt, cfg["max_len"])
        train = build_train(cfg["n_train"], PANEL_SEED + 100)
        h, y = head_feature_rows(model, enc, train, guard)
        readout_parity(model, enc, train, h)
        for seed in cfg["seeds"]:
            guard()
            w = train_head(w0, h, y, steps=cfg["steps"], lr=cfg["lr"], bs=cfg["bs"], seed=seed, ref_h=ref_h, ref_p=ref_p, kl=cfg["kl"])
            steps += cfg["steps"]
            with head_swapped(model, w):
                own = evaluate_panel(model, enc, panel, guard)
                native = evaluate_panel(model, native_enc, panel, guard)
                tf = response_ce(model, enc, panel)
            require(torch.equal(model.lm_head.weight, w0), "parent head changed")
            arms[name][seed] = {"test": own, "ret": native["em"], "native": native, "tf": tf,
                                "head_delta_norm": float((w - w0).norm()), "head_norm": float(w0.norm())}
            emit({"stage": "ARM_DONE", "arm": name, "seed": seed, "result": arms[name][seed], "optimizer_steps": steps})
    out = {"optimizer_steps": steps, "formats": ARMS, "panel_n": len(panel), "baseline_native": base_native,
           "arms": {a: {str(s): r for s, r in v.items()} for a, v in arms.items()}, "decisions": {}, **FLAGS}
    seeds = list(cfg["seeds"])
    pair = lambda a, b: ([arms[a][s] for s in seeds], [arms[b][s] for s in seeds])
    base_rows = [{"test": base_native, "ret": base_native["em"]} for _ in seeds]
    for name in ARMS:
        out["decisions"][name + "_vs_untrained_parent"] = decide(base_rows, [arms[name][s] for s in seeds], retention_key="ret")
    b, c = pair("direct", "scratch2")
    out["decisions"]["scratch2_vs_direct"] = decide(b, c, retention_key="ret")
    out["verdict"] = "exploratory_only"
    return out
