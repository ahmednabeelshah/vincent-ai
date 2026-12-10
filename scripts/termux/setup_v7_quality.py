#!/usr/bin/env python3
"""Non-interactive Termux configurator for Vincent Quant V7 quality training.

Reuses ONLY the already-saved Databricks CLI profile (~/.databrickscfg via --profile) and any existing
non-placeholder settings in ~/.config/vincent/v7.env. No nano, no manual config editing, no repeated
authentication, no credential reading or storage, and NO GPU launch (delegates dry-run plan / doctor /
sync / import to v7_controller.py).
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import v7_controller as C  # noqa: E402

QUALITY_DEFAULTS: Dict[str, str] = {
    "STAGES": "stress",
    "RESUME": "auto",
    "TRAIN_ROWS": "5600",
    "VAL_ROWS": "240",
    "PACKING": "block",
    "LOSS_IMPL": "chunked",
    "LR_GRID": "1e-5,2e-5,5e-5",
    "MAX_STEPS": "0",
    "EVAL_EVERY": "50",
    "PATIENCE": "2",
    "MIN_DELTA": "0.002",
    "WEIGHT_DECAY": "0.01",
    "LORA_DROPOUT": "0.05",
    "WARMUP_FRACTION": "0.1",
    "MIN_LR_FRACTION": "0.1",
    "STRESS_STEPS": "2",
    "KEEP_LAST": "1",
    "VRAM_STOP_FRACTION": "0.90",
    "ALLOC_CONF": "expandable_segments:True",
    "ACT_OFFLOAD": "yes",
    "PROFILE_LAYERS": "yes",
    "MEMORY_HISTORY": "100000",
    "MAX_OVERLENGTH_FRACTION": "0.10",
    "MAX_FAMILY_OVERLENGTH_FRACTION": "0.25",
    "MAX_MINUTES": "600",
    "STEP_TIMEOUT_S": "300",
    "VINCENT_TIMEOUT_SECONDS": "43200",
    "VINCENT_POLL_SECONDS": "60",
}

DEFAULT_VOLUME_CKPT = "/Volumes/workspace/default/vincent_checkpoints/vincent/quant_v7_quality"


def _is_placeholder(val: Optional[str]) -> bool:
    if not val or not str(val).strip():
        return True
    s = str(val).strip()
    return "<" in s or ">" in s


def _safe_cli(*args: str) -> Any:
    try:
        return C.cli(*args)
    except C.ControllerError:
        return None


def _pick_job(jobs_resp: Any) -> Optional[str]:
    jobs = jobs_resp.get("jobs", []) if isinstance(jobs_resp, dict) else (jobs_resp if isinstance(jobs_resp, list) else [])
    ranked: List[tuple] = []
    for j in jobs:
        if not isinstance(j, dict) or "job_id" not in j:
            continue
        name = str((j.get("settings") or {}).get("name") or j.get("name") or "").lower()
        score = 0
        if "vincent" in name:
            score += 4
        if "v7" in name:
            score += 3
        elif "quant" in name or "32b" in name:
            score += 2
        if score > 0:
            ranked.append((score, int(j["job_id"])))
    if not ranked:
        return None
    ranked.sort(reverse=True)
    return str(ranked[0][1])


def _pick_cluster(clusters_resp: Any) -> Optional[str]:
    clusters = (clusters_resp.get("clusters", []) if isinstance(clusters_resp, dict)
                else (clusters_resp if isinstance(clusters_resp, list) else []))
    ranked: List[tuple] = []
    for cl in clusters:
        if not isinstance(cl, dict) or not cl.get("cluster_id"):
            continue
        node = str(cl.get("node_type_id") or "").lower()
        name = str(cl.get("cluster_name") or "").lower()
        state = str(cl.get("state") or "").upper()
        score = 0
        if "g5" in node or "a10" in node or "a10" in name:
            score += 5
        if "vincent" in name or "gpu" in name:
            score += 2
        if state == "RUNNING":
            score += 1
        ranked.append((score, str(cl["cluster_id"])))
    if not ranked:
        return None
    ranked.sort(reverse=True)
    return ranked[0][1]


def build_quality_env(conf_path: Path = C.CONF, *, stages: str = "stress") -> Dict[str, str]:
    """Merge existing non-placeholder v7.env entries with auto-discovered Databricks workspace metadata
    and verified V7 quality-training parameters."""
    if stages not in ("stress", "all"):
        raise C.ControllerError("stages must be 'stress' or 'all'")
    existing = C.load_conf(conf_path) if conf_path.exists() else {}
    me = C.cli("current-user", "me")
    user = str((me or {}).get("userName") or "").strip()
    if not user:
        raise C.ControllerError("saved Databricks CLI profile returned no userName; verify `databricks current-user me`")

    out: Dict[str, str] = dict(QUALITY_DEFAULTS)
    out["STAGES"] = stages
    # Keep non-placeholder operator routing/identity values if already configured.
    for k in ("VINCENT_JOB_ID", "VINCENT_CLUSTER_ID", "VINCENT_NOTEBOOK_PATH", "REPO_ROOT", "CKPT_DEST", "LICENSE_ACK"):
        if k in existing and not _is_placeholder(existing[k]):
            out[k] = existing[k]

    if _is_placeholder(out.get("REPO_ROOT")):
        out["REPO_ROOT"] = f"/Workspace/Users/{user}/vincent-ai"
    if _is_placeholder(out.get("VINCENT_NOTEBOOK_PATH")):
        out["VINCENT_NOTEBOOK_PATH"] = f"/Users/{user}/vincent_quant_v7_memory"
    if _is_placeholder(out.get("CKPT_DEST")):
        out["CKPT_DEST"] = DEFAULT_VOLUME_CKPT
    if _is_placeholder(out.get("LICENSE_ACK")):
        today = time.strftime("%Y-%m-%d", time.gmtime())
        out["LICENSE_ACK"] = f"{user} {today}"

    if not out.get("VINCENT_JOB_ID") and not out.get("VINCENT_CLUSTER_ID"):
        jid = _pick_job(_safe_cli("jobs", "list"))
        if jid:
            out["VINCENT_JOB_ID"] = jid
        else:
            cid = _pick_cluster(_safe_cli("clusters", "list"))
            if cid:
                out["VINCENT_CLUSTER_ID"] = cid
    if not out.get("VINCENT_JOB_ID") and not out.get("VINCENT_CLUSTER_ID"):
        raise C.ControllerError(
            "could not auto-discover an existing Databricks job or A10G cluster via saved profile; "
            "set VINCENT_JOB_ID or VINCENT_CLUSTER_ID once in ~/.config/vincent/v7.env"
        )
    # Validate all keys & values through v7_controller's own secret-refusal + bounds checks.
    for k, v in out.items():
        C._check_value(k, v)
    C.build_payload(C.build_params(out, {}, confirm=None), out)
    return out


def write_env_atomic(conf_path: Path, env: Dict[str, str]) -> None:
    conf_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Auto-generated non-interactively by scripts/termux/setup_v7_quality.py (NO secrets).",
        "# Uses saved Databricks CLI profile only; locked Qwen3-32B rank-64 / 1024 / 0.90 VRAM preserved.",
    ]
    for k in sorted(env):
        v = str(env[k])
        lines.append(f"{k}={shlex.quote(v) if (' ' in v or ',' in v or ':' in v) else v}")
    tmp = conf_path.with_name(f".{conf_path.name}.tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(tmp, conf_path)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--conf", default=str(C.CONF))
    ap.add_argument("--stages", choices=("stress", "all"), default="stress")
    ap.add_argument("--sync", action="store_true", help="sync local clone + Databricks workspace repo to VINCENT_BRANCH")
    ap.add_argument("--import-nb", action="store_true", help="import V7 notebook into Databricks workspace")
    ap.add_argument("--doctor", action="store_true", help="run v7_controller doctor")
    ap.add_argument("--plan", action="store_true", help="print dry-run v7_controller plan (no GPU launched)")
    a = ap.parse_args(argv)
    conf_path = Path(a.conf)
    try:
        env = build_quality_env(conf_path, stages=a.stages)
        write_env_atomic(conf_path, env)
        C.CONF = conf_path
        print(json.dumps({"conf": str(conf_path), "branch": C.BRANCH, "stages": a.stages,
                          "train_rows": env["TRAIN_ROWS"], "val_rows": env["VAL_ROWS"],
                          "ckpt_dest": env["CKPT_DEST"], "repo_root": env["REPO_ROOT"],
                          "job_id": env.get("VINCENT_JOB_ID"), "cluster_id": env.get("VINCENT_CLUSTER_ID")}, indent=1))
        if a.sync:
            C.cmd_sync([])
        if a.import_nb:
            C.cmd_import([])
        if a.doctor and C.cmd_doctor([]) != 0:
            return 1
        if a.plan:
            C.cmd_plan([f"STAGES={a.stages}"])
        return 0
    except C.ControllerError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
