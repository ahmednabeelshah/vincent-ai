"""Autonomous sandboxed error detection and repair for experimental code/configs.

Honesty boundary: explicitly labels repairs as `deterministic_rule` (not external AI
and not native Vincent LLM coding). Verifies every repair inside a scrubbed-env sandbox.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .safety import run_in_sandbox


def diagnose_error(error_type: str, message: str) -> Dict[str, str]:
    """Classify runtime failure into a concrete repairable root cause."""
    msg = (message or "").lower()
    if error_type in ("FloatingPointError",) or "nan" in msg or "inf" in msg or "nonfinite" in msg:
        return {"category": "NONFINITE_LOSS", "action": "halve_lr_add_grad_clip"}
    if error_type == "MemoryError" or "oom" in msg or "memory" in msg:
        return {"category": "OOM_PRESSURE", "action": "halve_micro_bs_enable_checkpoint"}
    if "zero_grad" in msg or "dead_start" in msg:
        return {"category": "DEAD_START_ZERO_GRAD", "action": "add_nonzero_base_prior"}
    if "checkpoint" in msg or "corrupt" in msg:
        return {"category": "CHECKPOINT_CORRUPT", "action": "discard_corrupt_resume_clean"}
    if error_type in ("TimeoutError", "TimeoutExpired") or "timeout" in msg or "deadline" in msg:
        return {"category": "TIMEOUT_INTERRUPTED", "action": "checkpoint_and_reduce_slice"}
    if error_type in ("RuntimeError", "ValueError", "AssertionError") and ("shape" in msg or "size" in msg or "mismatch" in msg):
        return {"category": "SHAPE_MISMATCH", "action": "align_rank_or_batch_dims"}
    return {"category": "UNRECOVERABLE", "action": "quarantine_and_record"}


def propose_config_patch(spec: Dict[str, Any], diagnosis: Dict[str, str]) -> Optional[Dict[str, Any]]:
    """Generate a bounded, reversible parameter repair matching the diagnosed failure."""
    action = diagnosis["action"]
    params = dict(spec.get("params") or {})
    if action == "halve_lr_add_grad_clip":
        old_lr = float(params.get("lr", 0.008))
        params["lr"] = max(1e-4, round(old_lr * 0.5, 6))
        params["grad_clip"] = 0.5
    elif action == "halve_micro_bs_enable_checkpoint":
        old_bs = int(params.get("batch_size", 32))
        params["batch_size"] = max(8, old_bs // 2)
        params["activation_checkpoint"] = True
    elif action == "add_nonzero_base_prior":
        params["base_prior"] = 0.1
    elif action == "discard_corrupt_resume_clean":
        params["discard_corrupt_checkpoint"] = True
    elif action == "checkpoint_and_reduce_slice":
        params["resume_from_checkpoint"] = True
    else:
        return None
    patched = {**spec, "params": params}
    return patched


def verify_patch_in_sandbox(cwd: Path, patched_spec: Dict[str, Any], *, timeout_s: float = 15.0) -> Dict[str, Any]:
    """Run an isolated AST-checked mathematical sanity probe against the repaired config."""
    encoded = json.dumps(patched_spec.get("params", {}), sort_keys=True)
    probe_code = (
        "import json, math\n"
        f"p = json.loads({encoded!r})\n"
        "lr = float(p.get('lr', 0.008))\n"
        "bs = int(p.get('batch_size', 32))\n"
        "clip = float(p.get('grad_clip', 1.0))\n"
        "prior = float(p.get('base_prior', 0.0))\n"
        "assert math.isfinite(lr) and 0 < lr <= 0.1\n"
        "assert 1 <= bs <= 256\n"
        "assert math.isfinite(clip) and 0 < clip <= 5.0\n"
        "assert math.isfinite(prior) and 0.0 <= prior <= 1.0\n"
        "print(json.dumps({'verified': True, 'lr': lr, 'bs': bs, 'clip': clip, 'prior': prior}))\n"
    )
    return run_in_sandbox(probe_code, cwd=cwd, timeout_s=timeout_s, max_ram_mb=512, max_cpu_s=10)


def attempt_self_repair(
    spec: Dict[str, Any],
    error_type: str,
    message: str,
    *,
    cwd: Path,
    memory: Dict[str, Any],
) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    """Diagnose, patch, sandbox-verify, and permanently log an autonomous correction."""
    diag = diagnose_error(error_type, message)
    patched = propose_config_patch(spec, diag)
    record: Dict[str, Any] = {
        "exp_id": spec.get("id"),
        "timestamp": time.time(),
        "kind": "deterministic_rule",
        "external_ai_used": False,
        "error_type": error_type,
        "error_message": str(message)[:240],
        "diagnosis": diag,
        "patched_params": patched.get("params") if patched else None,
        "verified": False,
    }
    if patched is not None:
        sb = verify_patch_in_sandbox(cwd, patched)
        record["sandbox_ok"] = bool(sb.get("ok"))
        record["verified"] = bool(sb.get("ok"))
        if not sb.get("ok"):
            patched = None
    memory.setdefault("error_corrections", []).append(record)
    return patched, record
