"""Interruption-safe training of one LR candidate on the V5 offload runtime (persistent checkpoints + exact resume).

What a candidate checkpoint holds (vincent.quant.training.adapter_store layout, written to a .tmp directory, every file
fsynced, SHA-256 manifest + COMMITTED marker written last, then renamed; readers trust only directories whose marker
matches the manifest and whose files re-hash to it):
  * the adapter (all LoRA tensors, FP32, sharded safetensors streamed in 2 MiB chunks);
  * the CPU AdamW state of the V5 CPU FP32 masters: exp_avg, exp_avg_sq and step per tensor + the param groups;
  * trainer_state.json: python + torch (+ CUDA) RNG states, the data cursor (`next_step`, the SHA-256 of the packed
    training sequences, so a different data order is refused), the LR schedule parameters (the schedule is a pure
    function of the step), the early stopper (best / best_ref / bad rounds / history), the losses and LRs so far and
    the validation decisions made so far (`considered`, the candidate's part of selection_log.json).

Checkpoint ids are fixed in advance (`ckpt-<step>-<sha256(config|tag|step)[:12]>`) so the stopper can name the
checkpoint it is written into, and a resumed run reproduces the same ids. A checkpoint is written at every validation
step and, when the cooperative time budget runs out, at the step where training stops (no validation metric: never a
selection candidate). Retention (adapter_store): the last `keep_last` + the best by validation loss + the stopper's
best are kept.

Resume = newest valid checkpoint WITH optimizer state: adapter -> model, fresh CPU masters from it, AdamW state
loaded, RNG restored, cursor / stopper / logs restored; training continues at `next_step`. On CPU this is bit-for-bit
identical to an uninterrupted run (tests/test_quant_training_persistence.py: weights, exp_avg, exp_avg_sq, step, losses,
stopper). With no valid checkpoint the candidate restarts from the shared initial adapter.

Size for the locked 32B run: adapter 2,147,483,648 B + AdamW moments 4,294,967,296 B (+ 448 x 4 B steps) ~ 6.44 GB
per checkpoint; with keep_last=1 at most 2-3 such checkpoints per LR candidate exist at once.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import shutil
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import torch

from vincent.quant.training import adapter_store as AS
from vincent.quant.training import quality as Q

SCHEMA = "vincent.quant.v6.candidate_state/1"


def atomic_write_json(path: str | Path, obj: Any) -> str:
    """tmp file in the same directory + flush + fsync + rename + directory fsync. Returns the SHA-256 of the bytes."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(obj, indent=1, sort_keys=True, default=str).encode()
    tmp = p.with_name(f".{p.name}.tmp-{uuid.uuid4().hex[:8]}")
    try:
        with open(tmp, "wb") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, p)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    AS._fsync_dir(p.parent)
    return hashlib.sha256(raw).hexdigest()


def candidate_cid(config_hash: str, tag: str, step: int) -> str:
    return hashlib.sha256(f"{config_hash}|{tag}|{int(step)}".encode()).hexdigest()[:12]


def candidate_ckpt_id(config_hash: str, tag: str, step: int) -> str:
    return f"ckpt-{int(step):08d}-{candidate_cid(config_hash, tag, step)}"


def candidate_seed(seed: int, tag: str) -> int:
    """Per-candidate seed: a candidate's RNG stream does not depend on which candidates ran before it in this job."""
    return int(hashlib.sha256(f"{int(seed)}|{tag}".encode()).hexdigest()[:8], 16)


def seed_all(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)          # also seeds every CUDA device


def packs_sha256(packs: Sequence[Sequence[Any]]) -> str:
    h = hashlib.sha256()
    for p in packs:
        h.update(json.dumps([list(p[0]), list(p[1]), None if p[2] is None else list(p[2])],
                            separators=(",", ":")).encode())
        h.update(b"\n")
    return h.hexdigest()


class ResumeMismatch(RuntimeError):
    pass


def train_candidate(rt, model, *, store: AS.AdapterCheckpointStore, init_store: AS.AdapterCheckpointStore,
                    init_entry: Dict[str, Any], init_validation_loss: float, lr: float, weight_decay: float,
                    packs: Sequence[Sequence[Any]], steps: int, schedule: Q.LRSchedule,
                    val_loss: Callable[[], float], eval_every: int, patience: int, min_delta: float,
                    save_meta: Dict[str, Any], tag: str, seed: int, resume: bool = True,
                    minutes_left: Callable[[], float] = lambda: math.inf, reserve_minutes: float = 3.0,
                    on_step: Optional[Callable[[int, float], None]] = None,
                    log: Callable[[str], None] = print) -> Dict[str, Any]:
    """Train one LR candidate from `init_entry` (or resume it from `store`), checkpointing as described above.

    `rt` is a V5OffloadRuntime (v5_make_optimizer / v5_optimizer_param_keys / v5_train_step / release_optimizer /
    last_step). `save_meta` carries the AdapterCheckpointStore.save metadata: config_hash, dataset_sha256 and optional
    spec_sha256, lineage, adapter_config. Returns the candidate record (finished=False when the time budget stopped
    it; a later call with resume=True continues exactly where it stopped)."""
    if steps < 1 or eval_every < 1 or not packs:
        raise ValueError("steps >= 1, eval_every >= 1 and at least one packed sequence are required")
    config_hash = save_meta["config_hash"]
    expect = {"schema": SCHEMA, "tag": tag, "lr": lr, "weight_decay": weight_decay, "steps": int(steps),
              "schedule": asdict(schedule), "packs_sha256": packs_sha256(packs), "eval_every": int(eval_every),
              "patience": int(patience), "min_delta": float(min_delta), "config_hash": config_hash,
              "init_id": init_entry["id"], "seed": int(seed)}
    expect = json.loads(json.dumps(expect))          # exactly what a JSON round trip gives back
    resumed_from = None
    m = None
    if store.root.exists():
        if not resume:
            raise ResumeMismatch(f"{store.root} already holds checkpoints of this candidate; resume or use a new root")
        m = store.latest_valid(require_optimizer=True)
        if m is None:                                 # nothing usable (crash before the first checkpoint): restart
            shutil.rmtree(store.root)
            store.root.mkdir(parents=True)
    t_opt = time.perf_counter()
    if m is not None:
        ts = json.loads((Path(m["_path"]) / "trainer_state.json").read_text())
        st = ts.get("candidate") or {}
        if st.get("expect") != expect:
            diff = sorted(k for k in set(expect) | set(st.get("expect") or {})
                          if (st.get("expect") or {}).get(k) != expect.get(k))
            raise ResumeMismatch(f"{m['id']}: candidate settings/data differ from this run ({diff}); use a fresh root")
        store.load_adapter(m, model, verify=False)                  # verified by latest_valid
        opt = rt.v5_make_optimizer(model, lr, weight_decay)          # CPU masters = the restored adapter
        keys = rt.v5_optimizer_param_keys(model, opt)
        store.load_optimizer(m, opt, model, param_keys=keys)
        AS._set_rng_state(ts["rng"])
        stopper = Q.EarlyStopper.from_state(st["stopper"])
        losses, lrs, considered = list(st["losses"]), list(st["lrs"]), list(st["considered"])
        if st.get("pending_considered"):                            # this checkpoint's own decision (its sha is
            considered.append({**st["pending_considered"],          # known only after it was written)
                               "checkpoint": {"id": m["id"], "manifest_sha256": m["_manifest_sha256"]}})
        step = int(st["next_step"])
        if step != m["step"] or len(losses) != step:
            raise AS.CheckpointCorrupt(f"{m['id']}: data cursor {step} inconsistent with the checkpoint")
        resumed_from = {"id": m["id"], "step": step, "kind": st.get("kind")}
        log(f"{tag}: resumed at step {step} from {m['id']} (optimizer state + RNG restored)")
    else:
        init_store.load_adapter(init_entry, model, verify=False)
        seed_all(candidate_seed(seed, tag))
        opt = rt.v5_make_optimizer(model, lr, weight_decay)
        keys = rt.v5_optimizer_param_keys(model, opt)
        stopper = Q.EarlyStopper(patience=patience, min_delta=min_delta)
        stopper.update(0, init_validation_loss, init_entry["id"])
        losses, lrs, considered, step = [], [], [], 0
    restore_s = time.perf_counter() - t_opt
    store.protected = {stopper.best_ref}
    saved_at = step if resumed_from else None
    save_seconds: List[float] = []

    def save(at: int, metrics: Dict[str, float], kind: str, pending: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        state = {"expect": expect, "kind": kind, "next_step": at, "losses": losses, "lrs": lrs,
                 "considered": considered, "pending_considered": pending, "stopper": stopper.state()}
        t = time.perf_counter()
        e = store.save(model, step=at, metrics=metrics, optimizer=opt, param_keys=keys, tag=f"lr={tag}",
                       cid=candidate_cid(config_hash, tag, at),
                       trainer_state={"candidate": state, "lr": lr, "config_hash": config_hash,
                                      "stopper": stopper.state()},
                       **save_meta)
        save_seconds.append(time.perf_counter() - t)
        return e

    finished, reason = True, "completed"
    while step < steps and not stopper.stopped:
        need = max(reserve_minutes, 1.5 * max(save_seconds, default=0.0) / 60 + 1)
        if minutes_left() < need:
            if saved_at != step:
                save(step, {}, "time_budget", None)
                saved_at = step
            finished, reason = False, f"time budget reached at step {step} of {steps} (resumable)"
            break
        cur = schedule.apply(opt, step)
        ids, labels, seg = packs[step % len(packs)]
        loss = float(rt.v5_train_step(model, opt, ids, labels, seg))
        if not math.isfinite(loss):
            raise RuntimeError(f"non-finite training loss at step {step}")
        losses.append(loss)
        lrs.append(cur)
        step += 1
        if on_step is not None:
            on_step(step, loss)
        if step % eval_every == 0 or step == steps:
            vl = float(val_loss())
            ref = candidate_ckpt_id(config_hash, tag, step)
            halt = stopper.update(step, vl, ref)
            store.protected = {stopper.best_ref}
            pending = {"step": step, "validation_loss": vl, "lr": lr}
            e = save(step, {"validation_loss": vl}, "validation", pending)
            if e["id"] != ref:
                raise RuntimeError("checkpoint id differs from the precomputed one")
            saved_at = step
            considered.append({**pending, "checkpoint": {"id": e["id"], "manifest_sha256": e["manifest_sha256"]}})
            log(f"{tag} step {step}: lr_now {cur:.2e} train {loss:.4f} validation {vl:.4f} best@{stopper.best_step}")
            if halt:
                reason = "early_stopped"
    if stopper.stopped:
        reason = "early_stopped"
    last_step = dict(rt.last_step) if rt.last_step else None
    rt.release_optimizer()
    out = {"lr": lr, "finished": finished, "reason": reason, "resumed_from": resumed_from, "steps_run": len(losses),
           "next_step": step, "losses": losses, "lrs": lrs, "considered": considered, "stopper": stopper.state(),
           "best_step": stopper.best_step, "best_validation_loss": stopper.best, "best_ref": stopper.best_ref,
           "stopped_early": stopper.stopped, "last_step": last_step, "save_seconds": save_seconds,
           "restore_seconds": restore_s}
    if finished:
        store.keep_last = 1
        store.apply_retention()
    return out
