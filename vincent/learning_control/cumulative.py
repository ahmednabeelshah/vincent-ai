"""Cumulative native learning on free CPU: a chain of jobs on one model, optimizer and set of random streams; each job appends one learning curve point.

Pre registration: docs/research_intelligence/NATIVE_CUMULATIVE_CPU_PREREG_20261222.md. The treatment arm (cdr) is the campaign's copy and derive weighting
with true response rehearsal; the control arm is plain trace cross entropy with the same seed, batches, rotations and schedule. Each (arm, seed) is its own
chain directory. Order and stop rules across chains: chain_plan.py.
A job loads the newest state (or measures the parent), trains up to segment_steps, saves, evaluates on held out sets, appends the point and saves again.
A job that died before its evaluation leaves a trained state without a point; the next job evaluates it first. The parent is only read."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from . import campaign as CP
from . import control as C
from . import device_runtime as D
from . import gap as G
from . import gapb as B
from . import mechanisms as M
from . import resume as R

ARM = "cdr"
ARMS = ("cdr", "control")
CHAIN_DIR = "cumulative_cpu_v1"
CAMPAIGN_ID = "native-progressive-a10g-v1"                   # the custodian marker authorizes candidates for this campaign
MARKER_NAMESPACE = "native_progressive_candidates_v1"
DEDICATED_VOLUME = Path("/Volumes/workspace/default/vincent_candidates")
SCIENCE = ("seed", "n_train", "max_len", "bs", "micro_bs", "lr", "rehearse_n", "horizon", "n_tf")
CFG = {"seed": 0, "n_train": 4096, "max_len": 192, "bs": 4, "micro_bs": 4, "lr": 5e-4, "rehearse_n": 2, "horizon": 1500, "n_tf": 64,
       "segment_steps": 250, "save_every": 50}
RETENTION_SLACK, CONTENT_GAIN, EXACT_GAIN, LETTER_GAIN, STALL_GAIN, REGRESSION_DROP = 0.10, 0.03, 0.05, 0.10, 0.01, 0.03


def chain_dir(arm: str, seed: int) -> str:
    """The first chain keeps its original directory; every other chain has its own, so no chain can load another's state."""
    if arm not in ARMS:
        raise ValueError("arm")
    return CHAIN_DIR if (arm, seed) == (ARM, 0) else f"{CHAIN_DIR}_{arm}_s{int(seed)}"


def chain_config_sha256(cfg: Dict[str, Any]) -> str:
    doc = {k: cfg[k] for k in SCIENCE}
    doc.update(arm=cfg.get("arm", ARM), weights={str(k): v for k, v in CP.WEIGHTS.items()})
    return "cumulative-" + hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()


def judge(curve: List[Dict[str, float]], horizon: int) -> Dict[str, int]:
    """Pre registered decision on the curve (point 0 is the untrained parent). Flags only: 1 true, 0 false."""
    p0, last, trained = curve[0], curve[-1], curve[1:]
    kept = last["ret_ce"] <= p0["ret_ce"] + RETENTION_SLACK
    cumulative = len(trained) >= 2 and last["content_acc"] - trained[0]["content_acc"] >= CONTENT_GAIN and kept
    exact = bool(trained) and last["full_exact"] - p0["full_exact"] >= EXACT_GAIN and kept      # exact greedy generation equals teacher forced exactness
    letter = bool(trained) and last["letter_gold"] - p0["letter_gold"] >= LETTER_GAIN and kept
    stall = (len(trained) >= 3 and all(trained[-i]["content_acc"] - trained[-i - 1]["content_acc"] < STALL_GAIN for i in (1, 2))
             and not (exact or letter))
    regressed = bool(trained) and (max(p["content_acc"] for p in curve[:-1]) - last["content_acc"] > REGRESSION_DROP or not kept)
    return {"regressed": int(regressed), "retention_kept": int(kept), "cumulative_improved": int(cumulative), "exact_improved": int(exact), "letter_improved": int(letter), "stalled": int(stall),
            "horizon_reached": int(last["step"] >= horizon), "stop": int(stall or regressed or last["step"] >= horizon)}


def flat(curve: List[Dict[str, float]], keep: int = 5) -> Dict[str, float]:
    """The parent point and the newest `keep` points as flat numbers."""
    out: Dict[str, float] = {"points": len(curve) - 1}
    rows = [(0, curve[0])] + list(enumerate(curve))[1:][-keep:]
    for i, point in rows:
        out.update({f"p{i}_{k}": v for k, v in point.items()})
    return out


def segment(model, tok, cfg: Dict[str, Any], root: Path, marker_root: Path, protected: Optional[Path], *, deadline: Optional[float],
            clock: Callable[[], float] = time.monotonic, finish_reserve_s: float = 0.0, campaign_id: str = CAMPAIGN_ID,
            guard: Optional[Callable[[], None]] = None, log: Callable[[str], None] = lambda s: None, expect_step: Optional[int] = None) -> Dict[str, Any]:
    arm = cfg.get("arm", ARM)
    if arm not in ARMS:
        raise ValueError("arm")
    if not CP.candidate_allowed(marker_root, campaign_id):
        raise PermissionError("custody marker missing or not for this campaign")
    marker = R.file_sha256(Path(marker_root) / CP.MARKER)
    R.outside(root, protected)
    root = Path(root)
    root.mkdir(exist_ok=True)
    horizon, bs = int(cfg["horizon"]), int(cfg["bs"])
    d = G.build_data(cfg["seed"], cfg["n_train"])
    enc = C.ControlEncoder(tok, "digit", "trace", max_len=cfg["max_len"])
    letter = C.ControlEncoder(tok, "digit", "letter", max_len=cfg["max_len"])
    cm = G.ClassMap(enc)
    frozen = CP.fingerprint(model)
    identity = {"campaign_id": campaign_id, "config_sha256": chain_config_sha256(cfg), "parent_params_sha256": R.params_sha256(model)}
    found = R.latest_state(root, identity)                    # raises if this chain holds states of another configuration or parent
    if expect_step is not None and (found[0]["step"] if found else 0) != expect_step:
        raise ValueError("chain is not at the previously verified step")
    CP.set_stage(model, "full")
    tr = CP.make_trainer(model, tok, cfg, arm, enc, letter, d["pool"], bs, int(cfg["micro_bs"]))
    view = D.CpuMetricView(model)
    step, curve, losses = 0, [], []

    def measure() -> None:
        model.eval()
        m = CP.core(B._measure(view, cm, enc, letter, d["wide"], d["dev_small"], d["ev_v2"], gen=False, steps_done=step, bs=bs, n_tf=int(cfg["n_tf"]),
                               posthoc=False))
        m.update(step=step, examples=step * bs, train_loss=round(sum(losses[-10:]) / len(losses[-10:]), 4) if losses else 0.0)
        curve.append(m)
        log(f"point {len(curve) - 1} {m}")

    def save() -> None:
        R.save_state(root, model, tr, {"arm": arm, "step": step, "curve": curve, "losses": losses[-20:]}, identity, protected=protected, keep=2)

    if found is None:
        measure()                                            # point 0: the untrained parent
    else:
        tensors, doc = R.load_state(found[1])
        R.apply(model, tr, tensors, doc["trainer"])
        del tensors
        step, curve, losses = int(doc["progress"]["step"]), list(doc["progress"]["curve"]), list(doc["progress"]["losses"])
    resumed, late = step, 0
    if curve[-1]["step"] < step:                             # an earlier job trained but did not get to evaluate
        measure()
        save()
        late = 1
    start_step, t0 = step, clock()
    if not judge(curve, horizon)["stop"]:
        size = int(cfg["segment_steps"])
        target = min(horizon, (step // size + 1) * size)     # step milestones are shared by every chain, so arms are compared at equal exposure
        while step < target and (deadline is None or clock() < deadline - finish_reserve_s):
            if guard is not None:
                guard()
            batch = [d["train"][tr.rng.randrange(len(d["train"]))] for _ in range(bs)]
            losses.append(tr.step(batch, horizon))
            step += 1
            if step % int(cfg["save_every"]) == 0 and step < target:
                save()
    trained = step - start_step
    seconds = (clock() - t0) / max(trained, 1)
    best = max((p["content_acc"] for p in curve[1:]), default=-1.0)
    candidate = 0
    if trained:
        save()                                               # the training survives even if the evaluation below does not
        measure()
        save()
        point = curve[-1]
        if point["content_acc"] > best and point["ret_ce"] <= curve[0]["ret_ce"] + RETENTION_SLACK:
            try:
                CP.save_candidate(model, root, campaign_id, arm, step, {"kind": "trained_candidate", "chain": root.name, "content_acc": point["content_acc"]},
                                  marker_root=marker_root, protected=protected)
                candidate = 1
            except FileExistsError:
                candidate = 0
    out = {"resumed_from_step": resumed, "evaluated_late": late, "steps_this_job": trained, "step": step, "step_seconds": round(seconds, 3),
           "candidate_saved": candidate, "frozen_unchanged": int(CP.fingerprint(model) == frozen),
           "marker_unchanged": int(R.file_sha256(Path(marker_root) / CP.MARKER) == marker)}
    out.update(judge(curve, horizon))
    out.update(flat(curve))
    return out


STAGES = ("ADMISSION", "PARENT_VAULT", "INVENTORY", "LOAD", "CHAIN", "PARENT_READBACK", "DONE")


def child_main(argv) -> None:
    """argv: scratch, monotonic deadline, finish reserve seconds, arm, seed, expected resume step. Writes receipt.json there (actual parent, private job only)."""
    scratch, deadline, reserve = Path(argv[0]), float(argv[1]), float(argv[2])
    arm, seed, expect = argv[3], int(argv[4]), int(argv[5])
    status: Dict[str, Any] = {"status": "HOLD", "stage": "ADMISSION", "actual_model": 0, "parent_unchanged": None, "promotion_allowed": 0,
                              "seed": seed, "control_arm": int(arm == "control"), "expected_step": expect}

    def save():
        tmp = scratch / "receipt.tmp"
        tmp.write_text(json.dumps(status, sort_keys=True, default=str))
        tmp.replace(scratch / "receipt.json")

    before = inventory = source = None
    try:
        from experiments.v9b_round7_pilot.admit import private, VOLUME
        private()
        from experiments.v9b_round7_pilot.runtime import preflight_unified_actual
        preflight_unified_actual()
        from bridge.private_v9b_bundle import PARENT, inventory
        from experiments.v9b_engine.resources import available_memory
        from experiments.vincent_unified.unified_native_child import semantic_inventory, TOPOLOGY
        from vincent.neural_fusion.expanded_fusion import restore_expanded_checkpoint
        from vincent.learning_control.parent_vault import parent_source
        status["stage"] = "PARENT_VAULT"
        save()
        source, facts = parent_source(VOLUME, require=True)
        status.update(facts)
        status["stage"] = "INVENTORY"
        save()
        before = inventory(source)
        status["parent_files"] = len(before)
        if len(before) != 16:
            raise ValueError("immutable inventory")
        status["stage"] = "LOAD"
        save()

        def guard():
            available = available_memory()
            status["available_bytes_min"] = min(status.get("available_bytes_min", available), available)
            if available < 2 * 1024 ** 3:
                raise MemoryError("host memory below guard")

        guard()
        model, tok, _ = restore_expanded_checkpoint(source / PARENT)
        topo = semantic_inventory(model)
        if topo != {"parameters": TOPOLOGY["parameters"], "persistent": TOPOLOGY["persistent"], "semantic": TOPOLOGY["semantic"],
                    "peer_banks": TOPOLOGY["peers"], "expansion_blocks": TOPOLOGY["blocks"]}:
            raise ValueError("parent topology")
        status.update(actual_model=1, semantic_coefficients=topo["semantic"], full_parameters=topo["parameters"],
                      peer_banks=topo["peer_banks"], expansion_blocks=topo["expansion_blocks"])
        status["stage"] = "CHAIN"
        save()
        if not DEDICATED_VOLUME.is_dir():
            raise FileNotFoundError("candidate volume")
        base = DEDICATED_VOLUME / CAMPAIGN_ID
        base.mkdir(exist_ok=True)

        def log(message):
            status["last_point"] = message[:2000]
            save()

        status.update(segment(M.ControlLM(model, ()), tok, dict(CFG, arm=arm, seed=seed), base / chain_dir(arm, seed), VOLUME / MARKER_NAMESPACE, VOLUME,
                              deadline=deadline, finish_reserve_s=reserve, guard=guard, log=log, expect_step=expect))
        status["status"] = "COMPLETE"
        status["stage"] = "DONE"
    except BaseException as exc:
        status["error_type"] = type(exc).__name__
        status["errno"] = int(getattr(exc, "errno", None) or 0)
    finally:
        if before is not None:
            try:
                status["parent_unchanged"] = int(inventory(source) == before)
            except BaseException:
                status["parent_unchanged"] = None
            if status["parent_unchanged"] != 1:
                status["status"] = "HOLD"
                status["stage"] = "PARENT_READBACK"
        status["stage_code"] = STAGES.index(status["stage"])
        save()
