"""One progressive native training campaign (single job): startup gates, adapter stage, all trainable parameters, matched arms, candidates.

Design (docs/research_intelligence/A10G_PROGRESSIVE_CAMPAIGN_20261222.md): the earlier plan stages A1 (device parity and memory), A2 (adapter run) and A3
(all currently trainable parameters) are one job. Startup gates run first and fail closed; when they pass, training starts without a restart:

  stage "adapter": the last transformer layer, final norm and lm_head train (scope top1) until SWITCH steps
  stage "full":    every currently trainable fp32 parameter trains (73,586,059 on the actual parent) until the horizon H
  one AdamW and one cosine schedule over H steps, the same batch order and rotations in every arm (seeded), evaluation at milestones, no restart.

Arms (matched exposure, optimizer, schedule, data): control (plain trace cross entropy), cdr (copy and derive token weights 3 plus true response
rehearsal) and cdr_null (the same weight multiset shuffled over the response positions plus response swapped rehearsal). choice_aux is never used.
The parent is restored in memory after every arm and verified after the campaign. Candidate checkpoints and resume states are written only when an
authorized custodian's marker names this campaign (the marker may live in a read only location), never inside the protected parent location, atomically,
and candidates are never overwritten. With resume_every set, a later job continues from the newest intact state: same parameters, optimizer moments,
random generators, horizon and progress.

CPU contracts run on the stand-in testbed; the device is a parameter, so the same code is exercised without a GPU."""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import torch

from . import control as C
from . import device_runtime as D
from . import gap as G
from . import gapb as B
from . import lowmem as LM
from . import mechanisms as M
from . import resume as R
from . import scope as S

MILESTONES = (100, 250, 500, 1000)
SWITCH = 250
MIN_HORIZON = 500
ARMS = ("control", "cdr", "cdr_null")
WEIGHTS = {1: 3.0, 2: 3.0}                        # token classes number_copy and number_derived (gapB arms C and D)
MARKER = "CUSTODY_AUTHORIZED.json"
TOL = {"loss": 1e-3, "logits": 1e-3, "grad": 1e-2, "update": 1e-2}
CORE = ("content_acc", "copy_acc", "derive_acc", "letter_gold", "template_acc", "format_exact", "content_exact", "full_exact", "tf_ce", "tf_acc",
        "ret_ce", "ret_acc", "gen_acc", "gen_valid")


# ---------------------------------------------------------------------------------------------- objective: class weights and rehearsal
class ClassWeightedEncoder(C.ControlEncoder):
    """ControlEncoder whose per token loss weights follow the token class map (digit atomic trace responses). null=True keeps the same weight multiset
    of every example but shuffles it over the response positions (matched null: same total weight, no information about which token is content)."""

    def __init__(self, tok, *, wmap: Dict[int, float], null: bool = False, seed: int = 0, max_len: int = 192):
        super().__init__(tok, "digit", "trace", max_len=max_len, answer_weight=2.0)      # a non unit value makes the trainers use the weight tensor
        self._base = C.ControlEncoder(tok, "digit", "trace", max_len=max_len)
        self.cm = G.ClassMap(self._base)
        self.wmap, self.null = dict(wmap), bool(null)
        self.rng = random.Random(seed * 6151 + 9)

    def example(self, task: Dict, rotation: int):
        e = self.cm.get(task, rotation)
        if e is None:
            return None
        pos = [p for p, c in enumerate(e["cls"]) if c >= 0]
        vals = [self.wmap.get(e["cls"][p], 1.0) for p in pos]
        if self.null:
            self.rng.shuffle(vals)
        w = [1.0] * len(e["input_ids"])
        for p, v in zip(pos, vals):
            w[p] = v
        out = {k: v for k, v in e.items() if k != "cls"}
        out["weights"] = w
        return out


class CampaignTrainer(D.DeviceLowMemTrainer):
    """Device low memory trainer plus optional true (or response swapped) rehearsal examples per step. Same optimizer, clipping and schedule."""

    def __init__(self, model, enc, *, rehearse_pool: Optional[Sequence[Dict]] = None, rehearse_enc=None, rehearse_n: int = 0,
                 null_rehearse: bool = False, seed: int = 0, **kw):
        super().__init__(model, enc, seed=seed, **kw)
        if rehearse_n and (not rehearse_pool or rehearse_enc is None):
            raise ValueError("rehearsal needs a pool and an encoder")
        self.r_pool, self.r_n, self.r_null = list(rehearse_pool or []), int(rehearse_n), bool(null_rehearse)
        self.r_enc = D.DeviceEncoder(rehearse_enc, self.device) if rehearse_enc is not None else None
        self.aux_rng = random.Random(seed * 6151 + 9)
        self.extra_examples = 0

    def _backward(self, tasks, rots):
        loss = super()._backward(tasks, rots)
        if self.r_n:
            pick = [self.r_pool[self.aux_rng.randrange(len(self.r_pool))] for _ in range(self.r_n)]
            if self.r_null:
                pick = [G.shuffled_label_task(t, self.aux_rng) for t in pick]
            rr = [self.aux_rng.randrange(4) for _ in pick]
            main = self.enc
            self.enc = self.r_enc
            try:
                loss += LM.LowMemTrainer._backward(self, pick, rr)           # gradients accumulate on top of the main batch
            finally:
                self.enc = main
            self.extra_examples += len(pick)
        return loss


def set_stage(model, stage: str) -> Dict[str, int]:
    if stage == "full":
        for p in model.parameters():
            p.requires_grad_(True)
        return M.trainable_report(model)
    if stage == "adapter":
        return S.apply_scope(model, "top1")
    raise ValueError(stage)


# ---------------------------------------------------------------------------------------------- startup gates
def group_key(name: str) -> str:
    parts = name.split(".")
    return ".".join(parts[:3]) if len(parts) > 2 and parts[1] == "layers" else ".".join(parts[:2])


@torch.no_grad()
def _snapshot(model) -> Dict[str, torch.Tensor]:
    return {n: p.detach().clone() for n, p in model.named_parameters()}


@torch.no_grad()
def _restore(model, snap) -> None:
    for n, p in model.named_parameters():
        p.copy_(snap[n])


@torch.no_grad()
def fingerprint(model, stride: int = 4093) -> Dict[str, List[float]]:
    """Strided checksum of every frozen buffer (int8 banks), computed on the host so that it is device independent."""
    out = {}
    for n, b in model.named_buffers():
        v = b.detach().reshape(-1)[::stride].cpu().double()
        out[n] = [float(b.numel()), float(v.sum())]
    return out


def parity_probe(model, enc, tasks: Sequence[Dict], *, micro_bs: int, seed: int = 0) -> Dict[str, Any]:
    """One real training step on a fixed batch from the current weights, then the weights are put back. Returns loss, logits statistics, per group
    gradient norms (after clipping) and per group update norms, all computed on the host so CPU and device values are comparable."""
    snap = _snapshot(model)
    set_stage(model, "full")
    tr = D.DeviceLowMemTrainer(model, enc, bs=len(tasks), micro_bs=micro_bs, lr=5e-4, seed=seed, branch_mode="recompute")
    dev = tr.device
    rots = [0, 1, 2, 3][:len(tasks)]
    x = D.DeviceEncoder(enc, dev).batch(list(tasks), rots)[0]
    model.eval()
    with torch.no_grad():
        logits = model(x)["logits"].float().cpu()
    model.train()
    loss = tr.step(list(tasks), 3)
    grads: Dict[str, float] = {}
    delta: Dict[str, float] = {}
    for n, p in model.named_parameters():
        k = group_key(n)
        if p.grad is not None:
            grads[k] = grads.get(k, 0.0) + float(p.grad.detach().float().pow(2).sum().cpu())
        delta[k] = delta.get(k, 0.0) + float((p.detach() - snap[n]).float().pow(2).sum().cpu())
    _restore(model, snap)
    for p in model.parameters():
        p.grad = None
    return {"loss": float(loss), "logits_l2": float(logits.pow(2).sum().sqrt()), "logits_mean": float(logits.mean()),
            "grad": {k: math.sqrt(v) for k, v in grads.items()}, "update": {k: math.sqrt(v) for k, v in delta.items()}}


def _rel(a: float, b: float) -> float:
    return abs(a - b) / max(abs(a), abs(b), 1e-12)


def compare_parity(ref: Dict[str, Any], got: Dict[str, Any], tol: Dict[str, float] = TOL) -> Dict[str, Any]:
    """Relative differences between the host reference and the device probe. Groups whose reference norm is negligible are compared absolutely."""
    out = {"loss_rel": _rel(ref["loss"], got["loss"]), "logits_rel": max(_rel(ref["logits_l2"], got["logits_l2"]), _rel(ref["logits_mean"], got["logits_mean"]) if abs(ref["logits_mean"]) > 1e-3 else 0.0)}
    for key in ("grad", "update"):
        worst = 0.0
        for k in set(ref[key]) | set(got[key]):
            a, b = ref[key].get(k, 0.0), got[key].get(k, 0.0)
            worst = max(worst, abs(a - b) if max(a, b) < 1e-8 else _rel(a, b))
        out[key + "_rel"] = worst
    out["groups"] = len(ref["grad"])
    out["ok"] = bool(out["loss_rel"] <= tol["loss"] and out["logits_rel"] <= tol["logits"] and out["grad_rel"] <= tol["grad"] and out["update_rel"] <= tol["update"]
                     and all(math.isfinite(v) for v in (out["loss_rel"], out["logits_rel"], out["grad_rel"], out["update_rel"])))
    return out


def choose_horizon(step_s: float, eval_s: float, gen_s: float, remaining_s: float, *, arms: int = len(ARMS), milestones: Sequence[int] = MILESTONES,
                   margin: float = 1.15, min_horizon: int = MIN_HORIZON) -> int:
    """Largest milestone H such that all arms fit the remaining wall clock; 0 means even the minimum horizon does not fit (no training)."""
    best = 0
    for h in milestones:
        if h < min_horizon:
            continue
        n_eval = sum(1 for m in milestones if m <= h)
        total = arms * (h * step_s * margin + n_eval * eval_s + gen_s)
        if total <= remaining_s:
            best = h
    return best


# ---------------------------------------------------------------------------------------------- candidates (custody)
def candidate_allowed(root: Optional[Path], campaign_id: str) -> bool:
    """A namespace root is writable only if an authorized custodian created it with a marker naming this campaign. The job never creates the root."""
    if root is None:
        return False
    root = Path(root)
    try:
        marker = root / MARKER
        if not root.is_dir() or root.is_symlink() or not marker.is_file() or marker.is_symlink() or marker.stat().st_size > 4096:
            return False
        doc = json.loads(marker.read_text())
        return doc.get("campaign_id") == campaign_id and doc.get("scope") == "candidates" and doc.get("parent_writes") is False
    except (OSError, ValueError):
        return False


def save_candidate(model, root: Path, campaign_id: str, arm: str, step: int, meta: Dict[str, Any], *, marker_root: Optional[Path] = None,
                   protected: Optional[Path] = None) -> Dict[str, Any]:
    """Atomic, never overwriting: trainable fp32 tensors (safetensors) plus a manifest with the file digest, read back and verified."""
    from safetensors.torch import load_file, save_file
    if not candidate_allowed(root if marker_root is None else marker_root, campaign_id):
        raise PermissionError("candidate namespace not authorized")
    R.outside(root, protected)
    if not Path(root).is_dir() or Path(root).is_symlink():
        raise PermissionError("candidate root does not exist")
    d = Path(root) / arm / f"step_{int(step):05d}"
    if d.exists():
        raise FileExistsError("candidate exists")
    d.mkdir(parents=True)
    tensors = {n: p.detach().cpu().contiguous() for n, p in model.named_parameters()}
    f = d / "trainable.safetensors"
    tmp = d / "trainable.tmp"
    save_file(tensors, str(tmp))
    with tmp.open("rb") as fh:
        os.fsync(fh.fileno())
    tmp.replace(f)
    digest = hashlib.sha256(f.read_bytes()).hexdigest()
    back = load_file(str(f))
    ok = all(torch.equal(back[n], t) for n, t in tensors.items())
    man = {"campaign_id": campaign_id, "arm": arm, "step": int(step), "sha256": digest, "bytes": f.stat().st_size, "tensors": len(tensors), "readback_equal": ok, **meta}
    (d / "manifest.tmp").write_text(json.dumps(man, sort_keys=True, allow_nan=False))
    (d / "manifest.tmp").replace(d / "manifest.json")
    if not ok:
        raise ValueError("candidate readback mismatch")
    return {"saved": 1, "bytes": man["bytes"], "readback_equal": 1}


def trained_candidates(root: Path, campaign_id: str) -> List[Dict[str, Any]]:
    """The trained model inventory: allowlisted by arm AND by kind, so custody probes, continuity probes and resume states can never appear."""
    out: List[Dict[str, Any]] = []
    for arm in ARMS:
        for d in sorted((Path(root) / arm).glob("step_*")):
            try:
                man = json.loads((d / "manifest.json").read_text())
                if (man.get("kind") == "trained_candidate" and man.get("campaign_id") == campaign_id and man.get("arm") == arm
                        and (d / "trainable.safetensors").stat().st_size == man["bytes"]):
                    out.append({"arm": arm, "step": int(man["step"]), "path": str(d), "sha256": man["sha256"]})
            except (OSError, ValueError, KeyError, TypeError):
                continue
    return out


# ---------------------------------------------------------------------------------------------- metrics
def core(m: Dict[str, Any]) -> Dict[str, float]:
    t, r = m["tf"], m["reasoning"]
    out = {"content_acc": t["content_acc"], "copy_acc": r["copy_number_acc"], "derive_acc": r["derived_number_acc"], "letter_gold": t["letter_acc_given_gold"],
           "template_acc": t["acc_by_class"]["template"], "format_exact": r["format_exact"], "content_exact": r["content_exact"], "full_exact": r["full_exact"],
           "tf_ce": t["ce"], "tf_acc": t["token_acc"], "ret_ce": m["retention"]["response_ce"], "ret_acc": m["retention"]["response_token_acc"]}
    if "v2_generation" in m:
        out["gen_acc"] = m["v2_generation"]["task_accuracy"]
        out["gen_valid"] = m["v2_generation"]["valid_format_rate"]
    return out


def flat_report(res: Dict[str, Any]) -> Dict[str, float]:
    """Flat numeric dictionary with names that survive the bounded run report (no 'trace' or 'token' in any key, no strings, no lists)."""
    out: Dict[str, float] = {}
    for k, v in res.get("scalars", {}).items():
        out[k] = v
    for s in ("step0",):
        for k, v in res.get(s, {}).items():
            out[f"{s}_{k}"] = v
    for arm, a in res.get("arms", {}).items():
        for step, m in a.get("milestones", {}).items():
            for k, v in m.items():
                out[f"{arm}_s{step}_{k}"] = v
        for k in ("steps_done", "train_loss_last", "step_seconds", "extra_examples", "futile", "truncated", "candidates_saved", "complete"):
            if k in a:
                out[f"{arm}_{k}"] = a[k]
    for k, v in res.get("decision", {}).items():
        out[f"decision_{k}"] = v
    for k, v in res.get("parity", {}).items():
        out[f"parity_{k}"] = v
    return {k: (int(v) if isinstance(v, bool) else v) for k, v in out.items()}


def decide(res: Dict[str, Any], horizon: int) -> Dict[str, float]:
    """Pre registered single seed qualification at the horizon (never a significance claim). Numbers only: 1 true, 0 false."""
    a = res["arms"]
    if not all(n in a and a[n].get("complete") for n in ARMS):
        return {"evaluated": 0, "qualified": 0, "strong": 0}
    c, t, n = (a[x]["milestones"][str(horizon)] for x in ARMS)
    tgt = lambda m: (m["copy_acc"] + m["derive_acc"]) / 2
    cond = {"target_over_control": tgt(t) - tgt(c) >= 0.03, "target_over_null": tgt(t) - tgt(n) >= 0.015,
            "content_exact_not_worse": t["content_exact"] >= c["content_exact"], "template_guard": t["template_acc"] >= c["template_acc"] - 0.03,
            "retention_not_worse": t["ret_ce"] <= c["ret_ce"] + 0.10,
            "generation_not_worse": ("gen_acc" not in t) or t["gen_acc"] >= c["gen_acc"] - 0.02}
    q = all(cond.values())
    strong = bool(q and "gen_acc" in t and (t["gen_acc"] - c["gen_acc"] >= 0.05 and t["gen_acc"] >= n["gen_acc"]
                                           or t["full_exact"] - c["full_exact"] >= 0.05))
    out = {f"cond_{k}": bool(v) for k, v in cond.items()}
    out.update(evaluated=1, qualified=int(q), strong=int(strong))
    return out


# ---------------------------------------------------------------------------------------------- the campaign
class Hold(RuntimeError):
    """A startup gate failed: no training happened."""


def _arm_spec(arm: str, cfg: Dict[str, Any]) -> Dict[str, Any]:
    if arm == "control":
        return {"weighted": False, "null": False, "rehearse": 0}
    return {"weighted": True, "null": arm == "cdr_null", "rehearse": int(cfg["rehearse_n"])}


def make_trainer(model, tok, cfg: Dict[str, Any], arm: str, plain, enc_letter, pool, bs: int, micro_bs: int) -> "CampaignTrainer":
    """The one way an arm's trainer is built, so a resumed job and a continuity check construct exactly what the campaign constructs."""
    spec = _arm_spec(arm, cfg)
    e = ClassWeightedEncoder(tok, wmap=WEIGHTS, null=spec["null"], seed=cfg["seed"], max_len=cfg["max_len"]) if spec["weighted"] else plain
    return CampaignTrainer(model, e, rehearse_pool=pool, rehearse_enc=enc_letter, rehearse_n=spec["rehearse"], null_rehearse=spec["null"], lr=cfg["lr"],
                           bs=bs, micro_bs=micro_bs, seed=cfg["seed"], branch_mode="recompute")


def config_sha256(cfg: Dict[str, Any]) -> str:
    keys = ("seed", "n_train", "bs", "lr", "rehearse_n", "max_len", "milestones", "switch", "min_horizon", "gen_tasks", "n_tf")
    doc = {k: (list(cfg[k]) if isinstance(cfg.get(k), (list, tuple)) else cfg.get(k)) for k in keys}
    doc.update(arms=list(ARMS), weights={str(k): v for k, v in WEIGHTS.items()})
    return hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()


def _probe_steps(model, tok, cfg, plain, enc_letter, train, pool, snap, bs: int, micro_bs: int):
    """Three real timed steps per objective (weights plus rehearsal included) at the real batch size; parameters restored afterwards."""
    step_s, peak = 0.0, 0
    for arm in ("control", "cdr"):
        set_stage(model, "full")
        spec = _arm_spec(arm, cfg)
        e = ClassWeightedEncoder(tok, wmap=WEIGHTS, null=False, seed=cfg["seed"], max_len=cfg["max_len"]) if spec["weighted"] else plain
        tr = CampaignTrainer(model, e, rehearse_pool=pool, rehearse_enc=enc_letter, rehearse_n=spec["rehearse"], lr=cfg["lr"], bs=bs, micro_bs=micro_bs,
                             seed=cfg["seed"], branch_mode="recompute")
        times = []
        for _ in range(3):
            batch = [train[tr.rng.randrange(len(train))] for _ in range(bs)]
            o = tr.timed_step(batch, 3)
            times.append(o["elapsed_s"])
            peak = max(peak, int(o.get("peak_allocated_bytes", 0)))
        step_s = max(step_s, max(times[1:]))
        _restore(model, snap)
        for p in model.parameters():
            p.grad = None
        del tr
    return step_s, peak



def run_campaign(model, tok, cfg: Dict[str, Any], *, device: str, deadline: Optional[float], clock: Callable[[], float] = time.monotonic,
                 log: Callable[[str], None] = lambda s: None, custody_root: Optional[Path] = None, campaign_id: str = "campaign",
                 guard: Optional[Callable[[], None]] = None, marker_root: Optional[Path] = None, protected: Optional[Path] = None) -> Dict[str, Any]:
    """model: the parent as a ControlLM-wrapped (or bare) native model on the CPU. Returns a receipt dict; flat_report(receipt) is the numeric report.
    custody_root: where candidates and resume states are written. marker_root: where the custodian's marker is read (default custody_root).
    protected: a location no write may land in."""
    t_start = clock()
    mil = tuple(cfg.get("milestones", MILESTONES))
    switch, min_h = int(cfg.get("switch", SWITCH)), int(cfg.get("min_horizon", MIN_HORIZON))
    bs, micro_bs = int(cfg["bs"]), int(cfg["micro_bs"])
    res: Dict[str, Any] = {"status": "HOLD", "stage": "STARTUP", "scalars": {}, "arms": {}, "parity": {}}
    sc = res["scalars"]
    d = G.build_data(cfg["seed"], cfg["n_train"])
    ev_v2, dev_small, train, wide, pool = d["ev_v2"], d["dev_small"], d["train"], d["wide"], d["pool"]
    gen_n = int(cfg.get("gen_tasks", len(ev_v2)))
    n_tf = int(cfg.get("n_tf", 64))
    enc = C.ControlEncoder(tok, "digit", "trace", max_len=cfg["max_len"])
    enc_letter = C.ControlEncoder(tok, "digit", "letter", max_len=cfg["max_len"])
    cm = G.ClassMap(enc)
    fp0 = fingerprint(model)
    # ---- custody and resume state (read only here)
    marker = custody_root if marker_root is None else marker_root
    custody = candidate_allowed(marker, campaign_id) and custody_root is not None and Path(custody_root).is_dir()
    if custody and protected is not None and Path(custody_root).resolve().is_relative_to(Path(protected).resolve()):
        custody = False
    sc["custody_authorized"] = int(custody)
    if cfg.get("require_custody") and not custody:
        res["stage"] = "CUSTODY"
        return _finish(res, model, fp0, t_start, clock)
    resume_every = int(cfg.get("resume_every", 0))
    identity: Optional[Dict[str, str]] = None
    tensors = doc = progress = None
    if resume_every > 0 and custody:
        identity = {"campaign_id": campaign_id, "config_sha256": config_sha256(cfg), "parent_params_sha256": R.params_sha256(model)}
        try:
            found = R.latest_state(custody_root, identity)
            if found is not None:
                tensors, doc = R.load_state(found[1])
                progress = doc["progress"]
                micro_bs = int(progress["micro_bs"])                  # exact continuity needs the same accumulation
                sc["resumed_from_sequence"] = found[0]["sequence"]
                sc["resumed_at_step"] = progress["step"]
        except (OSError, ValueError, KeyError) as exc:
            res["stage"] = "RESUME"
            log(f"resume refused {type(exc).__name__}")
            return _finish(res, model, fp0, t_start, clock)
    sc["resume_enabled"] = int(identity is not None)
    # ---- gate 1: host reference of one real step, then the device probe (same weights, same batch, no TF32)
    probe_tasks = train[:int(cfg.get("parity_batch", 2))]
    plain = C.ControlEncoder(tok, "digit", "trace", max_len=cfg["max_len"])
    ref = parity_probe(model, plain, probe_tasks, micro_bs=min(micro_bs, len(probe_tasks)), seed=cfg["seed"])
    if device != "cpu":
        model.to(device)
    got = parity_probe(model, plain, probe_tasks, micro_bs=min(micro_bs, len(probe_tasks)), seed=cfg["seed"])
    cmp = compare_parity(ref, got)
    res["parity"] = {k: v for k, v in cmp.items()}
    log(f"parity {cmp}")
    if not cmp["ok"]:
        res["stage"] = "PARITY"
        return _finish(res, model, fp0, t_start, clock)
    # ---- gate 2: memory and throughput at the real batch size, all trainable parameters, both objectives; micro batch size is a pure speed choice
    snap = _snapshot(model)
    view = D.CpuMetricView(model)
    chosen, step_s, peak = None, 0.0, 0
    for mb in ([micro_bs] if progress is not None else [int(x) for x in cfg.get("micro_bs_options", [micro_bs])]):
        try:
            step_s, peak = _probe_steps(model, tok, cfg, plain, enc_letter, train, pool, snap, bs, mb)
            chosen = mb
            break
        except (torch.cuda.OutOfMemoryError, MemoryError):
            _restore(model, snap)
            for p in model.parameters():
                p.grad = None
            if device != "cpu":
                torch.cuda.empty_cache()
            log(f"micro batch {mb} out of memory")
    if chosen is None:
        res["stage"] = "MEMORY"
        return _finish(res, model, fp0, t_start, clock)
    micro_bs = chosen
    sc.update(step_seconds_probe=round(step_s, 3), peak_alloc_gib=round(peak / 1024 ** 3, 3), micro_batch=micro_bs)
    if device != "cpu":
        total = torch.cuda.get_device_properties(0).total_memory
        sc["gpu_total_gib"] = round(total / 1024 ** 3, 3)
        if peak > cfg.get("max_mem_fraction", 0.85) * total:
            res["stage"] = "MEMORY"
            return _finish(res, model, fp0, t_start, clock)
    # ---- parent reference (step 0) and its evaluation cost; a resumed job reuses the recorded reference, horizon and finished work
    ctl_hist: Dict[int, Dict[str, float]] = {}
    if progress is None:
        res["stage"] = "STEP0"
        t0 = clock()
        m0 = B._measure(view, cm, enc, enc_letter, wide, dev_small, ev_v2[:gen_n], gen=True, steps_done=0, bs=bs, n_tf=n_tf, posthoc=False)
        res["step0"] = core(m0)
        eval_s = clock() - t0
        horizon = choose_horizon(step_s, eval_s, eval_s, (deadline - clock()) if deadline is not None else 1e18, arms=len(ARMS), milestones=mil,
                                 min_horizon=min_h)
        sc.update(eval_seconds=round(eval_s, 2), horizon=horizon)
    else:
        res["step0"], res["arms"] = progress["step0"], progress["arms"]
        horizon = int(progress["horizon"])
        ctl_hist = {int(k): v for k, v in progress["ctl_hist"].items()}
        for k, v in progress["scalars"].items():
            sc.setdefault(k, v)
        sc["horizon"] = horizon
    sc.update(batch=bs, lr=cfg["lr"], n_train=len(train), pool=len(pool))
    log(f"horizon {horizon} step {step_s:.2f}s")
    if horizon <= 0:
        res["stage"] = "BUDGET"
        return _finish(res, model, fp0, t_start, clock)
    res["stage"] = "TRAIN"

    def checkpoint(arm: str, step: int, losses: List[float], tr) -> None:
        if identity is None:
            return
        state = {"arm": arm, "step": step, "horizon": horizon, "micro_bs": micro_bs, "losses": losses, "arms": res["arms"], "step0": res["step0"],
                 "ctl_hist": {str(k): v for k, v in ctl_hist.items()}, "scalars": sc}
        try:
            R.save_state(custody_root, model, tr, state, identity, protected=protected, keep=int(cfg.get("resume_keep", 2)))
            sc["resume_saves"] = sc.get("resume_saves", 0) + 1
        except (OSError, ValueError, PermissionError, ImportError) as exc:
            sc["resume_errors"] = sc.get("resume_errors", 0) + 1
            log(f"resume save failed {type(exc).__name__}")

    for arm in ARMS:
        prior = res["arms"].get(arm)
        if prior and prior.get("done"):
            continue
        if arm == "cdr_null" and res["arms"].get("cdr", {}).get("futile"):
            res["arms"][arm] = {"complete": 0, "skipped": 1, "milestones": {}, "done": 1}
            continue
        _restore(model, snap)
        set_stage(model, "full")
        tr = make_trainer(model, tok, cfg, arm, plain, enc_letter, pool, bs, micro_bs)
        sc[f"trainable_{arm}_full"] = M.trainable_report(model)["trainable_fp32"]
        sc[f"trainable_{arm}_adapter"] = set_stage(model, "adapter")["trainable_fp32"]
        first, losses = 0, []
        if progress is not None and progress["arm"] == arm and prior:
            R.apply(model, tr, tensors, doc["trainer"])
            first, losses = int(progress["step"]), list(progress["losses"])
            a = res["arms"][arm] = dict(prior, truncated=0)
        else:
            a = res["arms"][arm] = {"milestones": {}, "complete": 0, "candidates_saved": 0, "futile": 0, "truncated": 0}
        set_stage(model, "adapter" if first <= switch else "full")
        t_arm = clock()
        for s in range(first, horizon):
            if s == switch:
                set_stage(model, "full")
            if guard is not None:
                guard()
            if deadline is not None and clock() > deadline:
                a["truncated"] = 1
                checkpoint(arm, s, losses, tr)
                break
            batch = [train[tr.rng.randrange(len(train))] for _ in range(bs)]
            losses.append(tr.step(batch, horizon))
            if (s + 1) in mil:
                m = core(B._measure(view, cm, enc, enc_letter, wide, dev_small, ev_v2[:gen_n], gen=((s + 1) == horizon), steps_done=s + 1, bs=bs, n_tf=n_tf, posthoc=False))
                m["train_loss"] = round(sum(losses[-10:]) / len(losses[-10:]), 4)
                a["milestones"][str(s + 1)] = m
                log(f"{arm} step {s + 1} {m}")
                if arm == "control":
                    ctl_hist[s + 1] = m
                if arm == "cdr" and (s + 1) in (250, 500) and (s + 1) in ctl_hist:
                    gain = (m["copy_acc"] + m["derive_acc"]) / 2 - (ctl_hist[s + 1]["copy_acc"] + ctl_hist[s + 1]["derive_acc"]) / 2
                    a[f"target_gain_s{s + 1}"] = round(gain, 4)
                    if (s + 1) == 500 and a.get("target_gain_s250", 1.0) <= 0 and gain <= 0:
                        a["futile"] = 1                      # pre registered: below control at both 250 and 500 on the target classes
                if custody and arm == "cdr" and (s + 1) in (switch, horizon) and (s + 1) in ctl_hist:
                    c = ctl_hist[s + 1]
                    if m["content_acc"] >= c["content_acc"] and m["template_acc"] >= c["template_acc"] - 0.03 and m["ret_ce"] <= c["ret_ce"] + 0.10:
                        try:
                            save_candidate(model, custody_root, campaign_id, arm, s + 1,
                                           {"kind": "trained_candidate", "horizon": horizon, "seed": cfg["seed"], "content_acc": m["content_acc"]},
                                           marker_root=marker, protected=protected)
                            a["candidates_saved"] += 1
                        except FileExistsError:
                            a["candidate_exists"] = 1       # written by an earlier job that stopped before its next resume state
                        except (OSError, ValueError, PermissionError, ImportError):
                            a["candidate_error"] = 1
                if a["futile"]:
                    break
            if resume_every and (s + 1) < horizon and ((s + 1) % resume_every == 0 or (s + 1) in mil):
                checkpoint(arm, s + 1, losses, tr)
        a.update(steps_done=len(losses), train_loss_last=round(losses[-1], 4) if losses else 0.0,
                 step_seconds=round((clock() - t_arm) / max(len(losses) - first, 1), 3), extra_examples=tr.extra_examples,
                 complete=int(len(losses) == horizon and not a["truncated"] and not a["futile"] and str(horizon) in a["milestones"]),
                 done=int(not a["truncated"]))
        if a["done"]:
            checkpoint(arm, len(losses), losses, tr)
        del tr
        if a["truncated"]:
            break
    res["decision"] = decide(res, horizon)
    res["status"] = "COMPLETE" if all(res["arms"].get(n, {}).get("complete") for n in ARMS) else "PARTIAL"
    res["stage"] = "DONE"
    _restore(model, snap)
    res["trainable_restored"] = int(all(torch.equal(p, snap[n]) for n, p in model.named_parameters()))
    return _finish(res, model, fp0, t_start, clock)


def _finish(res, model, fp0, t_start, clock) -> Dict[str, Any]:
    res["frozen_unchanged"] = int(fingerprint(model) == fp0)
    res["seconds"] = round(clock() - t_start, 1)
    return res
