"""RTX evaluation-only resume. No changes to trained tensors or frozen generation recipe.

Old and new replies use the identical scalar CPU-head decoder. Both loss arms use
one pinned mode, selected using validation-only parity and measured speed. Never
switch loss arithmetic after writing any row. CPU fallback is allowed only before
the first loss is written. The original checkpoint and gate remain authoritative.
"""
from __future__ import annotations
from collections import defaultdict
from contextlib import contextmanager
import hashlib
import json
import math
import os
import time
from pathlib import Path

import torch
from vincent.quant.training.v5_offload import supervised_head_loss

BATCH = 4
TOL = 1e-4
SCHEMA = "vincent-rtx-loss-resume-v1"


def rows(path, ids, kind):
    """Fail closed on corruption, duplicate IDs or unrelated evaluation rows."""
    out = {}
    if Path(path).exists():
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            i = r["item"]
            if i not in ids or i in out:
                raise RuntimeError("duplicate or unknown frozen evaluation item")
            v = r[kind]
            if kind == "loss":
                if type(v) not in (float, int) or not math.isfinite(v):
                    raise RuntimeError("invalid loss record")
            elif not isinstance(v, str):
                raise RuntimeError("invalid reply record")
            out[i] = v
    return out


def validate_existing_reply(path, ids, minimum):
    done = rows(path, ids, "text")
    if len(done) < minimum:
        raise RuntimeError("previously preserved reply rows missing")
    return len(done)


@contextmanager
def full_fp32():
    """No TF32 or reduced precision for the accelerated head."""
    old = torch.get_float32_matmul_precision()
    old_matmul = torch.backends.cuda.matmul.allow_tf32
    old_cudnn = torch.backends.cudnn.allow_tf32
    try:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        yield
    finally:
        torch.set_float32_matmul_precision(old)
        torch.backends.cuda.matmul.allow_tf32 = old_matmul
        torch.backends.cudnn.allow_tf32 = old_cudnn


def batch_groups(encoded, size=BATCH):
    if type(size) is not int or not 1 <= size <= BATCH:
        raise ValueError("invalid bounded batch size")
    groups = defaultdict(list)
    for i, (x, y) in enumerate(encoded):
        if not x or len(x) != len(y) or not any(t != -100 for t in y[1:]):
            raise ValueError("invalid assistant-only loss input")
        groups[len(x)].append(i)
    return [g[j:j+size] for g in groups.values() for j in range(0, len(g), size)]


def resident_losses(rt, model, encoded, weight, size=BATCH):
    """Identical per-document supervised loss, unpadded equal-length batches."""
    rt._same_model(model)
    if rt.loss_impl != "chunked":
        raise RuntimeError("only original chunked loss supported")
    if weight.dtype != torch.float32 or weight.device != rt.device or weight.requires_grad:
        raise RuntimeError("FP32 resident frozen head required")
    if any(len(x) > rt.max_gen_seq for x, _ in encoded):
        raise RuntimeError("original evaluation context limit exceeded")
    model.eval()
    out = [None] * len(encoded)
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    with torch.no_grad(), full_fp32():
        for group in batch_groups(encoded, size):
            rt.guard()
            rt.host_check(2 * 1024**3)
            started = time.perf_counter()
            x = torch.tensor([encoded[i][0] for i in group], dtype=torch.long, device=rt.device)
            y = torch.tensor([encoded[i][1] for i in group], dtype=torch.long, device=rt.device)
            result = base.get_decoder()(input_ids=x, use_cache=False, return_dict=True)
            hidden = result.last_hidden_state
            del result
            for j, i in enumerate(group):
                rt.guard()
                value = float(supervised_head_loss(hidden[j:j+1], y[j:j+1], weight, rt.loss_chunk_tokens))
                if not math.isfinite(value):
                    raise RuntimeError("nonfinite resident loss")
                out[i] = value
            del x, y, hidden
            rt.guard()
            if time.perf_counter() - started > rt.step_timeout_s:
                raise RuntimeError("resident loss batch exceeded original per-call timeout")
    return out


def select_probes(encoded, limit=24):
    """Predeclared deterministic validation sample; no test data or scores."""
    groups = batch_groups(encoded, BATCH)
    selected = []
    # Prefer actual batches, then singleton lengths spread across the range.
    for g in sorted(groups, key=lambda g: (-len(g), len(encoded[g[0]][0]), g[0])):
        if len(selected) + len(g) <= limit:
            selected.extend(g)
    if len(selected) < min(8, len(encoded)):
        raise RuntimeError("insufficient validation probes")
    return [encoded[i] for i in selected]


def benchmark(rt, model, probes, weight):
    def timed(fn):
        rt.guard()
        torch.cuda.synchronize(rt.device)
        start = time.perf_counter()
        vals = fn()
        torch.cuda.synchronize(rt.device)
        rt.guard()
        return vals, time.perf_counter() - start
    old, old_s = timed(lambda: [rt.v5_eval_loss(model, x, y) for x, y in probes])
    new, new_s = timed(lambda: resident_losses(rt, model, probes, weight))
    finite = len(old) == len(new) and all(math.isfinite(v) for v in old+new)
    error = max((abs(a-b) for a,b in zip(old,new)), default=math.inf) if finite else math.inf
    return {"n":len(probes),"max_abs_loss_error":error,"scalar_seconds":old_s,
            "resident_seconds":new_s,"passed":finite and error <= TOL and new_s < old_s}


def choose_mode(path, binding, existing_count, evidence, atomic_write):
    """One immutable loss mode across both arms and across interruptions."""
    path = Path(path)
    passed = all(evidence.get(a, {}).get("passed") is True for a in ("candidate","base"))
    if path.exists():
        r = json.loads(path.read_text())
        if r.get("schema") != SCHEMA or r.get("binding") != binding or r.get("mode") not in ("resident_fp32_batch4","scalar_cpu"):
            raise RuntimeError("evaluation mode binding mismatch")
        if r["mode"] == "resident_fp32_batch4" and not passed:
            raise RuntimeError("previous resident mode failed current parity/speed validation; refusing to mix modes")
        return r["mode"]
    if existing_count:
        raise RuntimeError("existing losses have no acceleration mode receipt; refusing to mix modes")
    mode = "resident_fp32_batch4" if passed else "scalar_cpu"
    atomic_write(path, {"schema":SCHEMA,"binding":binding,"mode":mode,"initial_validation":evidence})
    return mode


def record_losses(rt, model, tokenizer, eval_set, path, *, encode, messages_for, weight, mode):
    """Bounded batches; original item IDs, reference messages and per-item loss.
    Completed rows are never replaced; each batch is flushed and fsynced.
    """
    items = list(eval_set.items())
    ids = {it.id for it in items}
    if len(ids) != len(items):
        raise RuntimeError("duplicate frozen IDs")
    done = rows(path, ids, "loss")
    pending = [it for it in items if it.id not in done]
    if not pending:
        return done
    # Tokenize in bounded windows; no changes to original chat template.
    with Path(path).open("a", encoding="utf-8") as f:
        for start in range(0, len(pending), 64):
            chunk = pending[start:start+64]
            encoded = [encode(tokenizer, messages_for(it)) for it in chunk]
            groups = batch_groups(encoded) if mode == "resident_fp32_batch4" else [[i] for i in range(len(chunk))]
            for group in groups:
                rt.guard()
                e = [encoded[i] for i in group]
                values = (resident_losses(rt, model, e, weight) if mode == "resident_fp32_batch4"
                          else [rt.v5_eval_loss(model, *e[0])])
                if len(values) != len(group) or not all(math.isfinite(v) for v in values):
                    raise RuntimeError("incomplete loss batch")
                for i, v in zip(group, values):
                    item = chunk[i].id
                    f.write(json.dumps({"item":item,"loss":v})+"\n")
                    done[item] = v
                f.flush()
                os.fsync(f.fileno())
    return done
