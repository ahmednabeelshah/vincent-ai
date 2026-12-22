"""Candidate checkpoint custody validation: write with the campaign's own save_candidate, then restore in a SECOND job and prove integrity.
Reuses the custodian's marker (read only, never created or changed here). The probe holds a deterministically perturbed copy of the trainable tensors,
never a trained candidate, under its own arm name so it cannot collide with a campaign arm. Nothing here deletes or overwrites any file."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Optional

import torch

from . import campaign as CP

PROBE_ARM = "custody_probe_v1"
PROBE_STEP = 0
PERTURB = 1.0 + 2.0 ** -10
LOGIT_TOL = 1e-3


def probe_dir(root: Path) -> Path:
    return Path(root) / PROBE_ARM / f"step_{PROBE_STEP:05d}"


def file_sha256(path: Path) -> str:
    with Path(path).open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def digest_ints(hex_digest: str) -> Dict[str, int]:
    """Digests survive a numeric only report as two 48 bit integers (exact in JSON)."""
    return {"hi": int(hex_digest[:12], 16), "lo": int(hex_digest[12:24], 16)}


@torch.no_grad()
def params_sha256(model) -> str:
    h = hashlib.sha256()
    for name, p in sorted(model.named_parameters(), key=lambda kv: kv[0]):
        t = p.detach().cpu().contiguous()
        h.update(f"{name}|{tuple(t.shape)}|{t.dtype}|".encode())
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def logit_facts(model, *, length: int = 16, rows: int = 2) -> Dict[str, float]:
    vocab = min(int(model.vocab_size), 997)
    x = (torch.arange(rows * length).reshape(rows, length) * 7 + 3) % vocab
    model.eval()
    y = model(x)["logits"].float()
    return {"l2": float(y.pow(2).sum().sqrt()), "mean": float(y.mean()), "max": float(y.max()), "last_argmax": float(y[0, -1].argmax())}


def marker_facts(root: Path, campaign_id: str) -> Dict[str, Any]:
    root = Path(root)
    ok = CP.candidate_allowed(root, campaign_id)
    return {"authorized": bool(ok), "sha256": file_sha256(root / CP.MARKER) if ok else None}


def write_probe(model, root: Path, campaign_id: str) -> Dict[str, Any]:
    before = marker_facts(root, campaign_id)
    if not before["authorized"]:
        raise PermissionError("custody marker missing or not for this campaign")
    parent_digest = params_sha256(model)
    with torch.no_grad():
        for _, p in model.named_parameters():
            p.mul_(PERTURB)
    probe_digest = params_sha256(model)
    if probe_digest == parent_digest:
        raise ValueError("perturbation had no effect")
    facts = logit_facts(model)
    meta = {"kind": "custody_probe_not_a_trained_candidate", "parent_params_sha256": parent_digest, "params_sha256": probe_digest, "logits": facts}
    saved = CP.save_candidate(model, root, campaign_id, PROBE_ARM, PROBE_STEP, meta)
    try:
        CP.save_candidate(model, root, campaign_id, PROBE_ARM, PROBE_STEP, meta)
        refused = 0
    except FileExistsError:
        refused = 1
    after = marker_facts(root, campaign_id)
    d = probe_dir(root)
    file_digest = file_sha256(d / "trainable.safetensors")
    manifest = json.loads((d / "manifest.json").read_text())
    return {"saved": saved["saved"], "bytes": saved["bytes"], "readback_equal": saved["readback_equal"], "overwrite_refused": refused,
            "file_matches_manifest": int(file_digest == manifest["sha256"]), "marker_unchanged": int(after == before),
            "tensors": manifest["tensors"], "file": digest_ints(file_digest), "params": digest_ints(probe_digest),
            "parent_params": digest_ints(parent_digest), "marker": digest_ints(before["sha256"])}


def restore_probe(model, root: Path, campaign_id: str) -> Dict[str, Any]:
    """Run in a separate job on a freshly restored parent. Every check raises on failure; the returned numbers only describe a pass."""
    from safetensors.torch import load_file
    before = marker_facts(root, campaign_id)
    if not before["authorized"]:
        raise PermissionError("custody marker missing or not for this campaign")
    d = probe_dir(root)
    f, m = d / "trainable.safetensors", d / "manifest.json"
    if f.is_symlink() or m.is_symlink() or not f.is_file() or not m.is_file() or m.stat().st_size > 65536:
        raise FileNotFoundError("probe candidate missing")
    man = json.loads(m.read_text())
    if man.get("campaign_id") != campaign_id or man.get("arm") != PROBE_ARM:
        raise ValueError("manifest identity")
    if f.stat().st_size != man["bytes"] or file_sha256(f) != man["sha256"]:
        raise ValueError("file integrity")
    tensors = load_file(str(f))
    params = dict(model.named_parameters())
    if set(tensors) != set(params) or any(tensors[n].shape != p.shape or tensors[n].dtype != p.dtype for n, p in params.items()):
        raise ValueError("tensor inventory")
    if params_sha256(model) != man["parent_params_sha256"]:
        raise ValueError("job did not start from the recorded parent")
    with torch.no_grad():
        for n, p in params.items():
            p.copy_(tensors[n])
    restored = params_sha256(model)
    if restored != man["params_sha256"]:
        raise ValueError("restored parameters differ")
    got, ref = logit_facts(model), man["logits"]
    rel = max(CP._rel(got["l2"], ref["l2"]), CP._rel(got["max"], ref["max"]))
    if rel > LOGIT_TOL:
        raise ValueError("restored logits differ")
    return {"restored": 1, "file_integrity": 1, "parent_start_verified": 1, "params_exact": 1, "logits_rel": rel,
            "argmax_equal": int(got["last_argmax"] == ref["last_argmax"]), "tensors": len(tensors), "bytes": man["bytes"],
            "marker_unchanged": int(marker_facts(root, campaign_id) == before), "file": digest_ints(man["sha256"]),
            "params": digest_ints(restored), "marker": digest_ints(before["sha256"])}


# ---------------------------------------------------------------------------------------------- private job child (actual parent)
NAMESPACE = "native_progressive_candidates_v1"
CAMPAIGN_ID = "native-progressive-a10g-v1"
STAGES = ("ADMISSION", "INVENTORY", "LOAD", "MARKER", "PROBE", "PARENT_READBACK", "DONE")


def flatten(res: Dict[str, Any]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k, v in res.items():
        if isinstance(v, dict):
            out.update({f"{k}_{j}": int(w) if isinstance(w, bool) else w for j, w in v.items()})
        else:
            out[k] = int(v) if isinstance(v, bool) else v
    return out


def child_main(argv) -> None:
    """argv: scratch directory, monotonic deadline, mode (write|restore). Writes receipt.json there; the parent never gets weights or names of people."""
    import os
    import time

    scratch, deadline, mode = Path(argv[0]), float(argv[1]), argv[2]
    status: Dict[str, Any] = {"status": "HOLD", "stage": "ADMISSION", "actual_model": 0, "parent_unchanged": None, "optimizer_steps": 0, "promotion_allowed": 0}

    def save():
        tmp = scratch / "receipt.tmp"
        tmp.write_text(json.dumps(status, sort_keys=True, allow_nan=False))
        tmp.replace(scratch / "receipt.json")

    before = inventory = volume = None
    try:
        if mode not in ("write", "restore"):
            raise ValueError("mode")
        from experiments.v9b_round7_pilot.admit import private, VOLUME
        private()
        volume = VOLUME
        from experiments.v9b_round7_pilot.runtime import preflight_unified_actual
        preflight_unified_actual()
        from bridge.private_v9b_bundle import PARENT, inventory
        from experiments.v9b_engine.resources import available_memory
        from experiments.vincent_unified.unified_native_child import semantic_inventory, TOPOLOGY
        from vincent.neural_fusion.expanded_fusion import restore_expanded_checkpoint
        from vincent.learning_control import mechanisms as M
        status["stage"] = "INVENTORY"
        save()
        before = inventory(VOLUME)
        status["parent_files"] = len(before)
        if len(before) != 16:
            raise ValueError("immutable inventory")
        status["stage"] = "LOAD"
        save()
        if available_memory() < 5 * 1024 ** 3 or time.monotonic() >= deadline:
            raise MemoryError("admission headroom")
        model, _, _ = restore_expanded_checkpoint(VOLUME / PARENT)
        topo = semantic_inventory(model)
        if topo != {"parameters": TOPOLOGY["parameters"], "persistent": TOPOLOGY["persistent"], "semantic": TOPOLOGY["semantic"],
                    "peer_banks": TOPOLOGY["peers"], "expansion_blocks": TOPOLOGY["blocks"]}:
            raise ValueError("parent topology")
        status.update(actual_model=1, semantic_coefficients=topo["semantic"], full_parameters=topo["parameters"],
                      peer_banks=topo["peer_banks"], expansion_blocks=topo["expansion_blocks"])
        wrapped = M.ControlLM(model, ())          # the exact wrapper the campaign saves, so tensor names match a real candidate
        root = VOLUME / NAMESPACE
        status["stage"] = "MARKER"
        status["namespace_exists"] = int(root.is_dir() and not root.is_symlink())
        status["marker_authorized"] = int(marker_facts(root, CAMPAIGN_ID)["authorized"])
        save()
        if not status["marker_authorized"]:
            raise PermissionError("marker")
        status["stage"] = "PROBE"
        save()
        fn = write_probe if mode == "write" else restore_probe
        status.update(flatten(fn(wrapped, root, CAMPAIGN_ID)))
        status["status"] = "COMPLETE"
        status["stage"] = "DONE"
    except BaseException as exc:
        status["error_type"] = type(exc).__name__
        status["errno"] = int(getattr(exc, "errno", None) or 0)
    finally:
        if before is not None:
            try:
                status["parent_unchanged"] = int(inventory(volume) == before)
            except BaseException:
                status["parent_unchanged"] = None
            if status["parent_unchanged"] != 1:
                status["status"] = "HOLD"
                status["stage"] = "PARENT_READBACK"
        status["stage_code"] = STAGES.index(status["stage"])
        save()
