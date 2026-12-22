"""Cross-job training continuity check on the actual parent (free CPU), using exactly the campaign's trainer and resume code.

Job 1 ("write"): train steps 1-2 (adapter stage), save a resume state, continue steps 3-4 (all trainable parameters) without interruption and save that
as the reference. Job 2 ("resume"): fresh parent, load the step 2 state, train steps 3-4, compare with the reference. The null arm is used because it
consumes every random generator. These are probe states, never candidates: they sit in their own directory and are excluded from the trained inventory.
The parent is only read; the authorizing marker is only read."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from . import campaign as CP
from . import control as C
from . import gap as G
from . import resume as R

ARM = "cdr_null"
SPLIT, HORIZON = 2, 4
PROBE_DIR = "continuity_probe_v1"
CAMPAIGN_ID = "native-progressive-a10g-v1"
MARKER_NAMESPACE = "native_progressive_candidates_v1"
DEDICATED_VOLUME = Path("/Volumes/workspace/default/vincent_candidates")
CFG = {"seed": 0, "n_train": 64, "max_len": 192, "bs": 2, "micro_bs": 1, "lr": 5e-4, "rehearse_n": 2, "switch": SPLIT}


def identity(model, cfg: Dict[str, Any], campaign_id: str) -> Dict[str, str]:
    return {"campaign_id": campaign_id, "config_sha256": "continuity-" + CP.config_sha256(cfg), "parent_params_sha256": R.params_sha256(model)}


def _setup(model, tok, cfg: Dict[str, Any], first: int):
    d = G.build_data(cfg["seed"], cfg["n_train"])
    plain = C.ControlEncoder(tok, "digit", "trace", max_len=cfg["max_len"])
    letter = C.ControlEncoder(tok, "digit", "letter", max_len=cfg["max_len"])
    CP.set_stage(model, "full")
    tr = CP.make_trainer(model, tok, cfg, ARM, plain, letter, d["pool"], int(cfg["bs"]), int(cfg["micro_bs"]))
    CP.set_stage(model, "adapter" if first <= cfg["switch"] else "full")
    return tr, d["train"]


def _train(model, tr, train, cfg: Dict[str, Any], first: int, last: int) -> List[float]:
    losses = []
    for s in range(first, last):
        if s == cfg["switch"]:
            CP.set_stage(model, "full")
        batch = [train[tr.rng.randrange(len(train))] for _ in range(int(cfg["bs"]))]
        losses.append(tr.step(batch, HORIZON))
    return losses


def _state_at(root: Path, ident: Dict[str, str], step: int) -> Path:
    for _, d in reversed(R._sequences(root)):
        man = R.manifest_of(d)
        if man and man["step"] == step and all(man.get(k) == v for k, v in ident.items()):
            return d
    raise FileNotFoundError(f"no intact state at step {step}")


def _authorized(marker_root: Path, campaign_id: str) -> str:
    if not CP.candidate_allowed(marker_root, campaign_id):
        raise PermissionError("custody marker missing or not for this campaign")
    return R.file_sha256(Path(marker_root) / CP.MARKER)


def write_phase(model, tok, root: Path, marker_root: Path, protected: Optional[Path], cfg: Dict[str, Any] = CFG, campaign_id: str = CAMPAIGN_ID) -> Dict[str, Any]:
    marker = _authorized(marker_root, campaign_id)
    R.outside(root, protected)
    Path(root).mkdir(exist_ok=True)
    if R._sequences(root):
        raise FileExistsError("continuity states already exist")
    ident = identity(model, cfg, campaign_id)
    tr, train = _setup(model, tok, cfg, 0)
    losses = _train(model, tr, train, cfg, 0, SPLIT)
    R.save_state(root, model, tr, {"arm": ARM, "step": SPLIT, "losses": losses}, ident, protected=protected)
    losses += _train(model, tr, train, cfg, SPLIT, HORIZON)
    man = R.save_state(root, model, tr, {"arm": ARM, "step": HORIZON, "losses": losses}, ident, protected=protected)
    digest = R.params_sha256(model)
    out = {"states_saved": 2, "steps_trained": HORIZON, "reference_bytes": sum(f["bytes"] for f in man["files"].values()),
           "params_changed": int(digest != ident["parent_params_sha256"]), "params_hi": int(digest[:12], 16), "params_lo": int(digest[12:24], 16),
           "marker_unchanged": int(_authorized(marker_root, campaign_id) == marker)}
    out.update({f"loss_step{i + 1}": float(v) for i, v in enumerate(losses)})
    return out


def resume_phase(model, tok, root: Path, marker_root: Path, protected: Optional[Path], cfg: Dict[str, Any] = CFG,
                 campaign_id: str = CAMPAIGN_ID) -> Dict[str, Any]:
    marker = _authorized(marker_root, campaign_id)
    ident = identity(model, cfg, campaign_id)
    tensors, doc = R.load_state(_state_at(root, ident, SPLIT))
    tr, train = _setup(model, tok, cfg, SPLIT)
    R.apply(model, tr, tensors, doc["trainer"])
    restored_exact = int(all(torch.equal(p.detach().cpu(), tensors["model." + n]) for n, p in model.named_parameters()))
    del tensors
    losses = list(doc["progress"]["losses"]) + _train(model, tr, train, cfg, SPLIT, HORIZON)
    ref, rdoc = R.load_state(_state_at(root, ident, HORIZON))
    got, trainer = R.capture(model, tr)
    if set(got) != set(ref):
        raise ValueError("tensor sets differ")
    diff = {"model": [0, 0.0], "moment": [0, 0.0]}
    for k in got:
        group = "model" if k.startswith("model.") else "moment" if k.startswith(("avg.", "sq.")) else None
        if group and not torch.equal(got[k], ref[k]):
            diff[group][0] += 1
            diff[group][1] = max(diff[group][1], float((got[k] - ref[k]).abs().max()))
    want = rdoc["progress"]["losses"]
    digest = R.params_sha256(model)
    out = {"restored_exact": restored_exact, "resumed_from_step": SPLIT, "steps_after_resume": HORIZON - SPLIT,
           "model_tensors_differ": diff["model"][0], "model_max_abs_diff": diff["model"][1], "moment_tensors_differ": diff["moment"][0],
           "moment_max_abs_diff": diff["moment"][1], "loss_max_abs_diff": max(abs(a - b) for a, b in zip(losses, want)),
           "generators_equal": int(trainer == rdoc["trainer"]), "params_hi": int(digest[:12], 16), "params_lo": int(digest[12:24], 16),
           "marker_unchanged": int(_authorized(marker_root, campaign_id) == marker)}
    out["continuity_exact"] = int(restored_exact and not diff["model"][0] and not diff["moment"][0] and out["loss_max_abs_diff"] == 0.0
                                  and out["generators_equal"])
    return out


def inventory_facts(candidate_root: Path, legacy_namespace: Path, campaign_id: str = CAMPAIGN_ID) -> Dict[str, int]:
    """How many trained models the inventory sees, and that the earlier custody probe is present on disk yet not counted."""
    probe = Path(legacy_namespace) / "custody_probe_v1" / "step_00000" / "manifest.json"
    counted = CP.trained_candidates(candidate_root, campaign_id) + CP.trained_candidates(legacy_namespace, campaign_id)
    return {"inventory_trained_models": len(counted), "custody_probe_on_disk": int(probe.is_file()),
            "custody_probe_counted": int(any("custody_probe" in c["path"] for c in counted))}


# ---------------------------------------------------------------------------------------------- private job child (actual parent)
STAGES = ("ADMISSION", "INVENTORY", "LOAD", "MARKER", "PHASE", "PARENT_READBACK", "DONE", "PARENT_VAULT")


def child_main(argv) -> None:
    """argv: scratch directory, monotonic deadline, mode (write|resume). Writes receipt.json there."""
    import time

    scratch, deadline, mode = Path(argv[0]), float(argv[1]), argv[2]
    status: Dict[str, Any] = {"status": "HOLD", "stage": "ADMISSION", "actual_model": 0, "parent_unchanged": None, "promotion_allowed": 0}

    def save():
        tmp = scratch / "receipt.tmp"
        tmp.write_text(json.dumps(status, sort_keys=True, allow_nan=False))
        tmp.replace(scratch / "receipt.json")

    before = inventory = source = None
    try:
        if mode not in ("write", "resume"):
            raise ValueError("mode")
        from experiments.v9b_round7_pilot.admit import private, VOLUME
        private()
        from experiments.v9b_round7_pilot.runtime import preflight_unified_actual
        preflight_unified_actual()
        from bridge.private_v9b_bundle import PARENT, inventory
        from experiments.v9b_engine.resources import available_memory
        from experiments.vincent_unified.unified_native_child import semantic_inventory, TOPOLOGY
        from vincent.neural_fusion.expanded_fusion import restore_expanded_checkpoint
        from vincent.learning_control import mechanisms as M
        from vincent.learning_control.parent_vault import parent_source
        status["stage"] = "PARENT_VAULT"
        save()
        source, facts = parent_source(VOLUME)
        status.update(facts)
        status["stage"] = "INVENTORY"
        save()
        before = inventory(source)
        status["parent_files"] = len(before)
        if len(before) != 16:
            raise ValueError("immutable inventory")
        status["stage"] = "LOAD"
        save()
        if available_memory() < 5 * 1024 ** 3 or time.monotonic() >= deadline:
            raise MemoryError("admission headroom")
        model, tok, _ = restore_expanded_checkpoint(source / PARENT)
        topo = semantic_inventory(model)
        if topo != {"parameters": TOPOLOGY["parameters"], "persistent": TOPOLOGY["persistent"], "semantic": TOPOLOGY["semantic"],
                    "peer_banks": TOPOLOGY["peers"], "expansion_blocks": TOPOLOGY["blocks"]}:
            raise ValueError("parent topology")
        status.update(actual_model=1, semantic_coefficients=topo["semantic"], full_parameters=topo["parameters"],
                      peer_banks=topo["peer_banks"], expansion_blocks=topo["expansion_blocks"])
        wrapped = M.ControlLM(model, ())
        status["stage"] = "MARKER"
        marker_root = VOLUME / MARKER_NAMESPACE
        _authorized(marker_root, CAMPAIGN_ID)
        dedicated = int(DEDICATED_VOLUME.is_dir())
        status["root_is_dedicated_volume"] = dedicated
        base = DEDICATED_VOLUME / CAMPAIGN_ID if dedicated else marker_root
        if dedicated:
            base.mkdir(exist_ok=True)
        protected = VOLUME if dedicated else VOLUME / PARENT
        status["stage"] = "PHASE"
        save()
        fn = write_phase if mode == "write" else resume_phase
        status.update(fn(wrapped, tok, base / PROBE_DIR, marker_root, protected))
        status.update(inventory_facts(base, marker_root))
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
