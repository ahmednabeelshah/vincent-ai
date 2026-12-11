"""Runtime behind ``notebooks/vincent_gptoss_20b_v1.ipynb`` (G15), kept here so it is CPU-testable.

Modes
  report    preflight only: pins, commit, profile, hardware, model files, dataset, license
  validate  produce stress + equivalence receipts for the selected profile, bound to its exact
            training config, on synthetic max-length and real dataset samples (GPU host)
  train     requires: DRY_RUN off, the confirmation phrase, a host signing key, and fresh valid
            signed receipts for every requirement of the profile; then trains with deterministic
            resume, validation selection, early stopping, routing-collapse and memory guards;
            evaluates (frozen test + quantlab OOD, base arm with adapters disabled) and exports

Any missing prerequisite is a blocker: the runtime returns a BLOCKED report and does nothing else.
Simulation (CPU stand-in for tests) is only possible with ``allow_simulation=True``; receipts it
writes carry ``simulation: true`` and are rejected by every non-test verifier.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import torch

from vincent.gptoss import PINNED_REVISION
from vincent.gptoss import adapters as AD
from vincent.gptoss import equivalence as EQ
from vincent.gptoss import memsave as MS
from vincent.gptoss import packing as PK
from vincent.gptoss import pipeline as PL
from vincent.gptoss import profiles as PR
from vincent.gptoss import receipts as RC
from vincent.gptoss import routing as RT
from vincent.gptoss.checkpoint import CheckpointStore
from vincent.gptoss.trainer import TrainConfig, MicroBatchStream, batch_loss, evaluate, train

CONFIRM_PHRASE = "I-AUTHORIZE-GPT-OSS-GPU-TRAINING"
MODES = ("report", "validate", "train")


@dataclass
class Settings:
    repo_root: str
    profile: str = "gptoss_rtx6000_conservative"
    model_dir: str = ""
    dataset_dir: str = "data/gptoss/quant_v1"
    out_dir: str = ""
    receipts_dir: str = ""
    mode: str = "report"
    dry_run: bool = True
    confirm: str = ""
    repo_commit: str = ""
    max_steps: Optional[int] = None
    seed: int = 0
    device: str = "cuda"
    allow_simulation: bool = False          # tests only
    receipt_key: Optional[bytes] = field(default=None, repr=False)

    def public(self) -> Dict[str, Any]:
        d = asdict(self)
        d["receipt_key"] = "<set>" if self.receipt_key else None
        return d


# ------------------------------------------------------------------ preflight
# transformers releases the GPT-OSS code paths were tested on (CI: gptoss-cpu on 5.26.0, pinned-stack-cpu on 5.8.1).
TESTED_TRANSFORMERS = ("5.8.1", "5.26.0")


def stack_problems(versions: Optional[Dict[str, str]] = None) -> List[str]:
    """Blockers for the installed dependency stack. Receipts also bind dependency versions, so a stack change
    after validation invalidates them; this check refuses stacks the code was never tested on."""
    if versions is None:
        versions = {}
        try:
            import transformers
            versions["transformers"] = transformers.__version__
            versions["has_gptoss"] = str(hasattr(transformers, "GptOssForCausalLM"))
        except ImportError:
            pass
    tv = versions.get("transformers")
    if not tv:
        return ["transformers is not installed"]
    if versions.get("has_gptoss", "True") != "True":
        return [f"transformers {tv} has no GptOssForCausalLM"]
    if tv not in TESTED_TRANSFORMERS:
        return [f"transformers {tv} is not a tested release {TESTED_TRANSFORMERS}: install one of them"]
    return []


def host_memory_gib() -> Optional[float]:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) / 1024 ** 2
    except OSError:
        pass
    return None


HOST_RESERVE_GIB = 8.0      # host memory kept free for the Python process, tokenizer, data and the driver


def host_memory_problems(prof: Dict[str, Any], mode: str, host_gib: Optional[float]) -> List[str]:
    """validate with reference-path activation offload needs pinned host memory for every layer's activations."""
    if mode != "validate" or PR.placement(prof)["reference_activation_offload"] != "cpu":
        return []
    need = PR.estimate(PR.memory_plan(prof), PR.adapter_config(prof))["reference_host_gib"] * 1.25 + HOST_RESERVE_GIB
    if host_gib is None:
        return [f"host memory unknown; validate offloads the reference path's activations (needs ~{need:.0f} GiB)"]
    if host_gib < need:
        return [f"host memory {host_gib:.1f} GiB < {need:.1f} GiB needed to offload the reference path's activations "
                f"(use a larger host, e.g. g5.2xlarge or above for one A10G)"]
    return []


def preflight(s: Settings, hardware_facts, pinned: Dict[str, str], *, commit: Optional[str] = None,
              versions: Optional[Dict[str, str]] = None, host_gib: Optional[float] = -1.0) -> Dict[str, Any]:
    from vincent.gpu_readiness import hardware as HW
    blockers: List[str] = []
    info: Dict[str, Any] = {"settings": s.public()}
    root = Path(s.repo_root)
    if s.mode not in MODES:
        blockers.append(f"MODE must be one of {MODES}")
    bad = [rel for rel, h in pinned.items()
           if not (root / rel).exists() or hashlib.sha256((root / rel).read_bytes()).hexdigest() != h]
    if bad:
        blockers.append(f"pinned sources differ from the notebook build: {bad[:6]}")
    head = commit if commit is not None else RC.git_commit(root)
    info["commit"] = head
    if s.repo_commit and not (head or "").startswith(s.repo_commit.lower()):
        blockers.append(f"repository is at {head}, not the required REPO_COMMIT {s.repo_commit}")
    try:
        prof = PR.load(s.profile)
        info["profile"] = PR.report(s.profile)
    except PR.ProfileError as e:
        return {"status": "BLOCKED", "blockers": blockers + [f"profile: {e}"], "info": info}
    if hardware_facts is None or not getattr(hardware_facts, "cuda_available", False):
        if not s.allow_simulation:
            blockers.append("no CUDA device: GPU execution happens only on the GPU host")
        info["hardware"] = None
    else:
        cls = HW.classify(hardware_facts)
        info["hardware"] = HW.fingerprint(hardware_facts)
        if cls.get("class") != prof["platform"]:
            blockers.append(f"hardware class {cls.get('class')!r} does not match profile platform {prof['platform']!r}")
    hg = host_memory_gib() if host_gib == -1.0 else host_gib
    info["host_memory_gib"] = hg
    blockers += host_memory_problems(prof, s.mode, hg)
    if not s.model_dir:
        blockers.append("MODEL_DIR not set")
    else:
        blockers += [f"model: {b}" for b in PL.check_model_dir(s.model_dir)]
        lic = Path(s.model_dir) / "LICENSE"
        if lic.exists() and "Apache License" not in lic.read_text(errors="ignore")[:2000]:
            blockers.append("model LICENSE is not the Apache-2.0 license of the pinned revision")
    man = Path(s.repo_root) / s.dataset_dir / "manifest.json"
    blockers += [f"dataset: {b}" for b in PL.check_dataset(man)]
    blockers += [f"stack: {b}" for b in stack_problems(versions)]
    if s.mode == "train":
        if s.dry_run:
            blockers.append("DRY_RUN is on: training not started (set DRY_RUN=0 to train)")
        if s.confirm != CONFIRM_PHRASE:
            blockers.append("confirmation phrase missing or wrong")
        if not s.receipt_key and not s.allow_simulation:
            blockers.append("no receipt signing key (secret scope) available: receipts cannot be verified")
    if s.mode in ("validate", "train") and not s.receipts_dir:
        blockers.append("RECEIPTS_DIR not set")
    if s.mode == "train" and not s.out_dir:
        blockers.append("OUT_DIR not set")
    return {"status": "BLOCKED" if blockers else "READY", "blockers": blockers, "info": info}


# ------------------------------------------------------------------ data
def packed_rows(examples: Sequence[Dict[str, List[int]]], seq_len: int, pad_id: int) -> PK.PackedBatch:
    return PK.pack_optimized(examples, seq_len, pad_id)


def micro_batch(rows: PK.PackedBatch, idx: Sequence[int], sliding_window: int, dtype=torch.float32, device="cpu"):
    sl = torch.tensor(list(idx))
    sub = PK.PackedBatch(rows.input_ids[sl], rows.labels[sl], rows.position_ids[sl], rows.doc_ids[sl], rows.n_docs)
    masks = {k: v.to(device=device, dtype=dtype) for k, v in sub.masks(sliding_window, dtype).items()}
    return {"input_ids": sub.input_ids.to(device), "labels": sub.labels.to(device),
            "position_ids": sub.position_ids.to(device), "attention_mask": masks, "doc_ids": sub.doc_ids}


def batch_schedule(n_rows: int, micro: int, accum: int, seed: int) -> Callable[[int], List[List[int]]]:
    """step -> list of micro-batch row index lists; a pure function of (step, seed): resume-safe."""
    per_step = micro * accum
    steps_per_epoch = max(1, n_rows // per_step)

    def at(step: int) -> List[List[int]]:
        epoch, k = divmod(step, steps_per_epoch)
        order = list(range(n_rows))
        random.Random(seed * 1_000_003 + epoch).shuffle(order)
        chunk = order[k * per_step:(k + 1) * per_step]
        return [chunk[i:i + micro] for i in range(0, len(chunk), micro)]
    return at


def synthetic_stress_batch(seq_len: int, vocab: int, seed: int = 0) -> Dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, min(vocab, 199_998), (1, seq_len), generator=g)
    lab = ids.clone()
    lab[:, : seq_len // 4] = -100
    return {"input_ids": ids, "labels": lab, "doc_lengths": [seq_len]}


# ------------------------------------------------------------------ equivalence: training path vs reference path
def _set_checkpointing(model, on: bool):
    enable = getattr(model, "activation_checkpointing_enable", None) or model.gradient_checkpointing_enable
    disable = getattr(model, "activation_checkpointing_disable", None) or model.gradient_checkpointing_disable
    if on:
        try:
            enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            enable()
    else:
        disable()


def training_path_run(model, sliding_window: int, checkpointing: bool, device: str, dtype) -> EQ.Run:
    """Packed micro-batch with isolation masks, as training runs it."""
    def loss_fn(m, b):
        _set_checkpointing(m, checkpointing)
        m.train()
        mb = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in b.items() if k != "doc_ids"}
        if "attention_mask" not in mb and "doc_ids" in b:
            mb["attention_mask"] = {k: v.to(device=device, dtype=dtype)
                                    for k, v in PK.build_masks(b["doc_ids"], sliding_window, dtype).items()}
            mb["position_ids"] = b["position_ids"].to(device)
        return batch_loss(m, mb)["loss"]
    return EQ.model_run(model, loss_fn)


def reference_path_run(model, device: str, offload: bool = False) -> EQ.Run:
    """No checkpointing; every document run alone with the model's own causal masks; token-weighted mean.
    With ``offload`` the saved activations live in host memory (exact copies) so the no-recompute graph fits."""
    def loss_fn(m, b):
        if offload:
            with MS.offload_activations(m):
                return _reference_loss(m, b)
        return _reference_loss(m, b)

    def _reference_loss(m, b):
        _set_checkpointing(m, False)
        m.train()
        doc = b.get("doc_ids")
        if doc is None:
            return batch_loss(m, {"input_ids": b["input_ids"].to(device), "labels": b["labels"].to(device)})["loss"]
        total, ntok = 0.0, 0
        for r in range(doc.shape[0]):
            for d in doc[r].unique():
                if d < 0:
                    continue
                sel = (doc[r] == d).nonzero().reshape(-1)
                ids = b["input_ids"][r, sel].unsqueeze(0).to(device)
                lab = b["labels"][r, sel].unsqueeze(0).to(device)
                k = int((lab[:, 1:] != -100).sum())
                if k == 0:
                    continue
                total = total + batch_loss(m, {"input_ids": ids, "labels": lab})["loss"] * k
                ntok += k
        return total / ntok
    return EQ.model_run(model, loss_fn)


def _packed_doc_ids_for_single(batch):
    T = batch["input_ids"].shape[1]
    return {**batch, "doc_ids": torch.zeros((1, T), dtype=torch.long), "position_ids": torch.arange(T).unsqueeze(0)}


def evidence_inputs(prof, tcfg, real_batch, vocab: int, seed: int, sliding_window: int):
    """(synthetic batch, bound input characteristics): identical in validate and in the train gate."""
    synth = _packed_doc_ids_for_single(synthetic_stress_batch(prof["train"]["seq_len"], vocab, seed))
    doc = real_batch["doc_ids"]
    lens = [int((doc[r] == d).sum()) for r in range(doc.shape[0]) for d in doc[r].unique() if d >= 0]
    inputs = {"synthetic_stress": RC.input_characteristics(synth, source="synthetic", sliding_window=sliding_window),
              "real_samples": RC.input_characteristics({**real_batch, "doc_lengths": lens}, source="dataset",
                                                       dataset_sha256=tcfg["dataset"]["train_sha256"],
                                                       sliding_window=sliding_window)}
    return synth, inputs


# ------------------------------------------------------------------ validate
def validate(s: Settings, model, prof: Dict[str, Any], tcfg: Dict[str, Any], real_batch: Dict[str, Any],
             hardware_fp: Dict[str, Any], vocab: int, *, commit: Optional[str] = None,
             peak_fn: Callable[[], float] = lambda: 0.0, card_gib: Optional[float] = None, dtype=torch.float32,
             stress_steps: int = RC.MIN_STRESS_STEPS, reset_peak_fn: Optional[Callable[[], None]] = None) -> Dict[str, Any]:
    """Equivalence and stress receipts. ``reset_peak_fn`` (if given) resets the device peak before each stress
    measurement, so the stress peak is the training path's own; the whole-validation peak is recorded as well."""
    sw = model.config.sliding_window
    synth, inputs = evidence_inputs(prof, tcfg, real_batch, vocab, s.seed, sw)
    bind = RC.binding(tcfg, hardware_fp, inputs, commit=commit)
    ckpt = prof["placement"]["gradient_checkpointing"]
    offload = PR.placement(prof)["reference_activation_offload"] == "cpu"
    ev_eq = {}
    for name, b in (("synthetic_stress", synth), ("real_samples", real_batch)):
        ev_eq[name] = EQ.measure(reference_path_run(model, s.device, offload=offload),
                                 training_path_run(model, sw, ckpt, s.device, dtype), b, label=name)
    ref_name = prof.get("reference_profile")
    if ref_name is not None:
        ref_storage = PR.load(ref_name)["precision"]["expert_storage"]
        ev_eq.update(MS.component_evidence(model, prof, {k: v for k, v in real_batch.items() if k != "doc_ids"},
                                           reference_storage=ref_storage))
    validation_peak = float(peak_fn())
    eq_receipt = RC.make("equivalence", bind, ev_eq, key=s.receipt_key, simulation=s.allow_simulation)
    ev_st = {}
    card = card_gib if card_gib is not None else PR.CARD_GIB[prof["platform"]]
    stop = prof["limits"]["vram_stop_fraction"]
    for name, b in (("synthetic_stress", synth), ("real_samples", real_batch)):
        m = copy.deepcopy(model) if s.allow_simulation else model
        params = [p for p in m.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=prof["train"]["lr"])
        run = training_path_run(m, sw, ckpt, s.device, dtype)
        if reset_peak_fn is not None:
            reset_peak_fn()
        nonfinite, secs = 0, []
        saved = [p.detach().clone() for p in params]
        for _ in range(stress_steps):
            t0 = time.perf_counter()
            loss, _ = run(b)          # leaves .grad on the trainable parameters
            opt.step()
            nonfinite += 0 if math.isfinite(loss) else 1
            secs.append(time.perf_counter() - t0)
        with torch.no_grad():                       # stress must not change the weights used later
            for p, v in zip(params, saved):
                p.copy_(v)
        peak = float(peak_fn())
        frac = peak / card
        ok = stress_steps >= RC.MIN_STRESS_STEPS and nonfinite == 0 and frac <= stop
        ev_st[name] = {"passed": ok, "steps": stress_steps, "nonfinite_steps": nonfinite, "peak_reserved_gib": peak,
                       "card_gib": card, "peak_reserved_fraction": frac, "stop_fraction": stop, "step_seconds": secs,
                       "peak_scope": "training_path" if reset_peak_fn is not None else "validation",
                       "validation_peak_reserved_gib": validation_peak,
                       "batch": {"sha256": inputs[name]["batch_sha256"]}}
    st_receipt = RC.make("stress", bind, ev_st, key=s.receipt_key, simulation=s.allow_simulation)
    out = {"equivalence": eq_receipt, "stress": st_receipt, "binding": bind}
    if s.receipts_dir:
        store = RC.ReceiptStore(s.receipts_dir)
        out["paths"] = [str(store.add(eq_receipt)), str(store.add(st_receipt))]
    return out


# ------------------------------------------------------------------ train gate
def required_receipts(s: Settings, prof: Dict[str, Any], dataset: Dict[str, Any], hardware_fp, inputs_for: Callable,
                      *, commit: Optional[str] = None) -> Dict[str, Any]:
    """Every requirement of the profile must have a valid receipt bound to its own exact config."""
    store = RC.ReceiptStore(s.receipts_dir)
    found, missing = {}, {}
    for req in prof.get("requires", []):
        rp = PR.load(req["profile"])
        tcfg = PR.training_config(rp, dataset)
        expected = RC.binding(tcfg, hardware_fp, inputs_for(req["profile"], tcfg), commit=commit)
        res = store.find(expected, kind=req["kind"], key=s.receipt_key,
                         require_signature=not s.allow_simulation, accept_simulated=s.allow_simulation)
        tag = f"{req['kind']}:{req['profile']}"
        if res["receipt"] is None:
            missing[tag] = res["rejected"] or {"-": ["no receipt"]}
        else:
            found[tag] = res["receipt"]["digest"]
    return {"ok": not missing, "found": found, "missing": missing}


# ------------------------------------------------------------------ train
def run_training(s: Settings, model, prof: Dict[str, Any], tcfg: Dict[str, Any], rows: PK.PackedBatch,
                 val_rows: PK.PackedBatch, *, dtype=torch.float32, memory_fraction: Callable[[], float] = lambda: 0.0,
                 routing_batch: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    tr = prof["train"]
    sw = model.config.sliding_window
    steps = s.max_steps or tr.get("steps") or max(1, rows.input_ids.shape[0] // (tr["micro_batch"] * tr["grad_accum"]))
    cfg = TrainConfig(steps=steps, lr=tr["lr"], warmup=min(tr["warmup"], max(1, steps // 10)),
                      min_lr_ratio=tr["min_lr_ratio"], weight_decay=tr["weight_decay"], grad_clip=tr["grad_clip"],
                      aux_coef=tr["aux_coef"], eval_every=min(tr["eval_every"], steps), patience=tr["patience"], seed=s.seed)
    sched = batch_schedule(rows.input_ids.shape[0], tr["micro_batch"], tr["grad_accum"], s.seed)
    _set_checkpointing(model, prof["placement"]["gradient_checkpointing"])
    def stream(data, groups):
        groups = tuple(tuple(idx) for idx in groups)
        counts = [int((data.labels[list(idx), 1:] != -100).sum()) for idx in groups]
        return MicroBatchStream(counts, lambda: (micro_batch(data, idx, sw, dtype, s.device) for idx in groups))

    def batches(step):
        return stream(rows, sched(step))

    val = stream(val_rows, [list(range(i, min(i + tr["micro_batch"], val_rows.input_ids.shape[0])))
                           for i in range(0, val_rows.input_ids.shape[0], tr["micro_batch"])])
    store = CheckpointStore(Path(s.out_dir) / "checkpoints", tcfg)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    start, tstate, resumed = 0, None, None
    if store.latest() is not None:
        r = store.restore(model, opt)
        start, tstate, resumed = r["next_step"], r["trainer_state"], r["dir"]
    base_routing = RT.diagnose(model, [routing_batch])["summary"] if routing_batch else None
    events: List[Dict[str, Any]] = []

    class Stop(RuntimeError):
        pass

    def on_ck(step, ctx):
        store.save(step, model, ctx["optimizer"], ctx["trainer_state"])
        mf = float(memory_fraction())
        ev = {"step": step, "val": ctx["val"], "memory_fraction": mf}
        if routing_batch is not None:
            summ = RT.diagnose(model, [routing_batch])["summary"]
            ev["routing_collapse"] = summ["collapsed_layers"]
            if summ["any_collapse"] and not base_routing["any_collapse"]:
                events.append(ev)
                raise Stop(f"routing collapse at step {step}: layers {summ['collapsed_layers']}")
        if mf > prof["limits"]["vram_stop_fraction"]:
            events.append(ev)
            raise Stop(f"memory fraction {mf:.3f} above stop {prof['limits']['vram_stop_fraction']}")
        events.append(ev)

    stop_reason = None
    try:
        out = train(model, batches, cfg, val_batches=val, on_checkpoint=on_ck, start_step=start, optimizer=opt,
                    trainer_state=tstate)
    except Stop as e:
        stop_reason = str(e)
        ck = store.latest()
        out = {"best_val": None, "best_step": None, "stopped_early": True, "history": []}
        if ck is not None:
            st = torch.load(Path(ck["dir"]) / "trainer.pt", weights_only=False)
            if st.get("best_state") is not None:
                AD.load_adapter_state_dict(model, st["best_state"])
                out.update(best_val=st["best_val"], best_step=st["best_step"])
    return {"steps": steps, "resumed_from": resumed, "best_val": out["best_val"], "best_step": out["best_step"],
            "stopped_early": out["stopped_early"], "stop_reason": stop_reason, "events": events,
            "base_routing": base_routing, "history_tail": out.get("history", [])[-5:], "config": cfg.to_json()}
