#!/usr/bin/env python3
"""Vincent V7 controller for Termux (or any shell): import the V7 notebook, launch ONE owner-confirmed run, follow it,
fetch the exit JSON and print the memory measurements.

Credentials: only the Databricks CLI profile already saved on the device is used (`databricks ... --profile P`,
default $DATABRICKS_CONFIG_PROFILE or DEFAULT). This script never asks for, reads, prints or stores a token; its
settings file holds non-secret run parameters only and is refused if it contains anything that looks like a secret.

GPU guard: nothing here starts compute except `launch`, which needs an interactive terminal, shows the plan, and sends
the run only after the owner types the notebook's GPU confirmation phrase by hand (the notebook re-checks it).
No scheduling, no retries, no automatic relaunch.

    v7_controller.py doctor | sync | import | plan [K=V ...] | launch [K=V ...]
    v7_controller.py status RUN_ID | wait RUN_ID | result RUN_ID | cancel RUN_ID | last | summary FILE.json
"""
from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get("VINCENT_REPO", HERE.parents[1]))
NOTEBOOK_FILE = REPO / "notebooks" / "vincent_quant_32b_a10_v7_memory.ipynb"
CONF = Path(os.environ.get("VINCENT_V7_CONF", Path.home() / ".config" / "vincent" / "v7.env"))
STATE_DIR = Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local" / "state")) / "vincent"
BRANCH = os.environ.get("VINCENT_BRANCH", "dev/vincent-training-ready")
GPU_CONFIRM_PHRASE = "I-RUN-THIS-ON-ONE-A10G"
GiB = 2 ** 30

# notebook widgets this controller may set (tests assert this equals the notebook's widget list)
PARAM_KEYS = ("ACT_OFFLOAD", "ALLOC_CONF", "ALLOW_SMALL_DATA_FEASIBILITY", "BASE_REPLIES", "CKPT_DEST", "CONFIRM_GPU",
              "EVAL_EVERY", "EVAL_SET_DIR", "GEN_MAX_NEW_TOKENS", "KEEP_LAST", "LICENSE_ACK", "LORA_DROPOUT",
              "LOSS_IMPL", "LR_GRID", "MAX_FAMILY_OVERLENGTH_FRACTION", "MAX_MINUTES", "MAX_OVERLENGTH_FRACTION",
              "MAX_STEPS", "MEMORY_HISTORY", "MIN_DELTA", "MIN_LR_FRACTION", "PACKING", "PATIENCE", "PROFILE_LAYERS",
              "REPO_COMMIT", "REPO_ROOT", "RESUME", "RUN", "SEED", "STAGES", "STEP_TIMEOUT_S", "STRESS_STEPS",
              "TEST_JSONL", "TRAIN_JSONL", "TRAIN_ROWS", "VALIDATION_JSONL", "VAL_ROWS", "VRAM_STOP_FRACTION",
              "WARMUP_FRACTION", "WEIGHT_DECAY")
# controller settings (not notebook widgets)
CONTROL_KEYS = ("VINCENT_JOB_ID", "VINCENT_CLUSTER_ID", "VINCENT_NOTEBOOK_PATH", "VINCENT_RUN_NAME",
                "VINCENT_TIMEOUT_SECONDS", "VINCENT_POLL_SECONDS")
_SECRETISH_KEY = re.compile(r"TOKEN|SECRET|PASSWORD|PASSWD|CLIENT_ID|CLIENT_SECRET|API_KEY|PAT\b", re.I)
_SECRETISH_VALUE = re.compile(r"\bdapi[0-9a-f]{20,}|\bdose[0-9a-f]{20,}|-----BEGIN|eyJ[A-Za-z0-9_-]{20,}\.")


class ControllerError(RuntimeError):
    pass


# ====================================================================================================================
# configuration
# ====================================================================================================================
def _check_value(key: str, value: str) -> None:
    if _SECRETISH_KEY.search(key) or _SECRETISH_VALUE.search(value):
        raise ControllerError(f"{key}: looks like a credential; this controller only uses the saved CLI profile "
                              "and never takes tokens in its settings or arguments")


def load_conf(path: Path = CONF) -> Dict[str, str]:
    """KEY=VALUE lines (shell-style quoting allowed, # comments). Unknown keys and secret-looking entries refused."""
    out: Dict[str, str] = {}
    if not path.exists():
        return out
    for n, line in enumerate(path.read_text().splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        key, sep, value = line.partition("=")
        key = key.strip()
        if not sep or not re.fullmatch(r"[A-Z_][A-Z0-9_]*", key):
            raise ControllerError(f"{path}:{n}: expected KEY=VALUE")
        value = " ".join(shlex.split(value, comments=True)) if value.strip() else ""
        _check_value(key, value)
        if key not in PARAM_KEYS and key not in CONTROL_KEYS:
            raise ControllerError(f"{path}:{n}: unknown setting {key}")
        if key in ("RUN", "CONFIRM_GPU"):
            raise ControllerError(f"{path}:{n}: {key} is set only by `launch` after the typed confirmation")
        out[key] = value
    return out


def parse_overrides(args: Sequence[str]) -> Dict[str, str]:
    out = {}
    for a in args:
        key, sep, value = a.partition("=")
        if not sep or key not in PARAM_KEYS:
            raise ControllerError(f"override {a!r}: expected KEY=VALUE with KEY one of the notebook parameters")
        if key in ("RUN", "CONFIRM_GPU"):
            raise ControllerError(f"{key} is set only by `launch` after the typed confirmation")
        _check_value(key, value)
        out[key] = value
    return out


def build_params(conf: Dict[str, str], overrides: Dict[str, str], *, confirm: Optional[str]) -> Dict[str, str]:
    """Notebook parameters (all strings). `confirm` None = plan only (RUN=no, phrase omitted)."""
    params = {k: v for k, v in conf.items() if k in PARAM_KEYS}
    params.update(overrides)
    params.setdefault("STAGES", "stress")
    params.setdefault("RESUME", "auto")
    for need in ("REPO_ROOT", "CKPT_DEST", "LICENSE_ACK"):
        if not params.get(need):
            raise ControllerError(f"{need} is not set (add it to {CONF})")
    if params["STAGES"] not in ("stress", "all"):
        raise ControllerError("STAGES must be stress or all")
    vf = float(params.get("VRAM_STOP_FRACTION", "0.90"))
    if not 0.5 <= vf <= 0.90:
        raise ControllerError("VRAM_STOP_FRACTION must stay within [0.5, 0.90] (the locked limit)")
    if confirm is None:
        params["RUN"] = "no"
    else:
        if confirm != GPU_CONFIRM_PHRASE:
            raise ControllerError("confirmation phrase does not match: nothing launched")
        params["RUN"], params["CONFIRM_GPU"] = "yes", confirm
    return {k: str(v) for k, v in sorted(params.items())}


def build_payload(params: Dict[str, str], conf: Dict[str, str]) -> Dict[str, Any]:
    """Jobs API body: run-now of an existing job (VINCENT_JOB_ID, its task must run the V7 notebook) or a one-time
    submit on an existing cluster (VINCENT_CLUSTER_ID + VINCENT_NOTEBOOK_PATH)."""
    timeout = int(conf.get("VINCENT_TIMEOUT_SECONDS", "43200"))
    if conf.get("VINCENT_JOB_ID"):
        return {"mode": "run-now", "body": {"job_id": int(conf["VINCENT_JOB_ID"]), "notebook_params": params}}
    if conf.get("VINCENT_CLUSTER_ID") and conf.get("VINCENT_NOTEBOOK_PATH"):
        return {"mode": "submit", "body": {
            "run_name": conf.get("VINCENT_RUN_NAME", "vincent-quant-v7-" + params.get("STAGES", "stress")),
            "timeout_seconds": timeout,
            "tasks": [{"task_key": "vincent_quant_v7", "existing_cluster_id": conf["VINCENT_CLUSTER_ID"],
                       "timeout_seconds": timeout,
                       "notebook_task": {"notebook_path": conf["VINCENT_NOTEBOOK_PATH"], "source": "WORKSPACE",
                                         "base_parameters": params}}]}}
    raise ControllerError("set VINCENT_JOB_ID (existing A10G job running the V7 notebook) or VINCENT_CLUSTER_ID and "
                          "VINCENT_NOTEBOOK_PATH in " + str(CONF))


def redacted(payload: Dict[str, Any]) -> Dict[str, Any]:
    text = json.dumps(payload).replace(GPU_CONFIRM_PHRASE, "<typed at launch>")
    return json.loads(text)


# ====================================================================================================================
# Databricks CLI (saved profile only)
# ====================================================================================================================
def profile() -> str:
    return os.environ.get("VINCENT_DATABRICKS_PROFILE") or os.environ.get("DATABRICKS_CONFIG_PROFILE") or "DEFAULT"


def cli(*args: str, json_out: bool = True, check: bool = True) -> Any:
    cmd = ["databricks", *args, "--profile", profile()] + (["-o", "json"] if json_out else [])
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    except FileNotFoundError:
        raise ControllerError("databricks CLI not found (Termux: install the Databricks CLI and run "
                              "`databricks auth login` once; this controller reuses that profile)")
    if check and p.returncode != 0:
        raise ControllerError(f"databricks {' '.join(args[:3])} failed: {(p.stderr or p.stdout).strip()[:400]}")
    if not json_out:
        return p
    try:
        return json.loads(p.stdout) if p.stdout.strip() else {}
    except json.JSONDecodeError:
        raise ControllerError(f"unexpected CLI output for {' '.join(args[:3])}: {p.stdout[:200]}")


def _record_run(run_id: Any, info: Dict[str, Any]) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    with open(STATE_DIR / "runs.jsonl", "a") as f:
        f.write(json.dumps({"run_id": run_id, "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **info}) + "\n")


def _rid(args: List[str]) -> str:
    rid = args[0] if args else last_run_id()
    if not rid or not str(rid).isdigit():
        raise ControllerError("give a numeric RUN_ID (or launch one first)")
    return str(rid)


def last_run_id() -> Optional[str]:
    p = STATE_DIR / "runs.jsonl"
    if not p.exists():
        return None
    lines = [l for l in p.read_text().splitlines() if l.strip()]
    return str(json.loads(lines[-1])["run_id"]) if lines else None


def task_run_id(run: Dict[str, Any]) -> Any:
    tasks = run.get("tasks") or []
    return tasks[0]["run_id"] if tasks else run["run_id"]


def extract_exit(output: Dict[str, Any]) -> Dict[str, Any]:
    nb = output.get("notebook_output") or {}
    if not nb.get("result"):
        err = output.get("error") or (output.get("metadata") or {}).get("state", {}).get("state_message")
        raise ControllerError(f"no notebook exit value yet ({err or 'run not finished or exited without a value'})")
    report = json.loads(nb["result"])
    if nb.get("truncated"):
        report["_exit_value_truncated"] = True
    return report


# ====================================================================================================================
# summary of the exit JSON (memory first)
# ====================================================================================================================
def _gib(b: Any) -> str:
    return f"{b / GiB:.3f} GiB" if isinstance(b, (int, float)) else "?"


def summarise(report: Dict[str, Any]) -> str:
    st = report.get("stages") or {}
    out: List[str] = [f"verdict:        {report.get('verdict')}  ({report.get('notebook_build')})",
                      f"stopped_reason: {report.get('stopped_reason')}"]
    alloc = report.get("allocator") or {}
    mem = st.get("memory_v7") or {}
    after = (mem.get("allocator") or {}).get("after_prepare") or {}
    out.append(f"allocator:      {alloc.get('env_after')} (applied via {alloc.get('applied_via')}); "
               f"segments after prepare: {after.get('segments', '?')}, expandable: {after.get('expandable_segments', '?')}")
    phases = mem.get("phases") or []
    if phases:
        out.append("phases (allocated / reserved / cached-unused / largest free block / device free):")
        for p in phases:
            if not p.get("cuda"):
                continue
            seg = p.get("segments") or {}
            out.append(f"  {p['phase']:<28} {_gib(p.get('allocated_bytes'))} / {_gib(p.get('reserved_bytes'))} / "
                       f"{_gib(p.get('cached_unused_bytes'))} / {_gib(seg.get('largest_free_block_bytes'))} / "
                       f"{_gib(p.get('device_free_bytes'))}")
    eq = st.get("activation_offload_equivalence")
    if eq:
        out.append(f"offload equivalence: passed={eq.get('passed')} bitwise={eq.get('bitwise_equal')} "
                   f"offload rel_l2={eq.get('offload', {}).get('relative_l2')} "
                   f"control rel_l2={eq.get('control', {}).get('relative_l2')}")
    s = st.get("stress_1024") or {}
    if s:
        out.append(f"stress_1024:    passed={s.get('passed')} peak_reserved={s.get('peak_reserved_gib')} GiB "
                   f"peak_allocated={s.get('peak_allocated_gib')} GiB limit={s.get('limit_gib')} GiB "
                   f"headroom={s.get('headroom_to_limit_gib')} GiB step_max={s.get('step_seconds_max')} s "
                   f"projected_grid_h={s.get('projected_grid_hours')}")
        lp = s.get("layer_profile") or {}
        if lp.get("cuda"):
            out.append(f"layer profile:  max fwd layer +{_gib(lp.get('max_forward_layer_peak_bytes'))}, max bwd layer "
                       f"+{_gib(lp.get('max_backward_layer_peak_bytes'))}, retained by forward "
                       f"{_gib(lp.get('sum_forward_retained_bytes'))}; peak interval {lp.get('overall_peak_interval')}")
        if s.get("memory_history"):
            out.append(f"allocator trace: {s['memory_history'].get('path') or s['memory_history']}")
    fails = report.get("memory_failures") or []
    for f in fails:
        m = f.get("memory") or {}
        oom = f.get("oom") or {}
        out.append(f"FAILURE at {f.get('stage')} (last phase {f.get('last_phase')}): {f.get('error')}")
        out.append(f"  allocated {_gib(m.get('allocated_bytes'))}, reserved {_gib(m.get('reserved_bytes'))}, true peak "
                   f"reserved {_gib(f.get('true_peak_reserved_bytes'))}, limit {_gib(f.get('limit_bytes'))}, device free "
                   f"{_gib(m.get('device_free_bytes'))}, cached-unused {_gib(m.get('cached_unused_bytes'))}")
        if oom.get("tried_to_allocate_bytes"):
            out.append(f"  allocator: tried to allocate {_gib(oom['tried_to_allocate_bytes'])}, reserved-unallocated "
                       f"{_gib(oom.get('reserved_unallocated_bytes'))}")
        out.append(f"  full capture: {f.get('file')}")
    if not st.get("stress_1024") and not fails and report.get("verdict") == "FAIL" and "stress" in str(
            report.get("stopped_reason")):
        out.append("NOTE: this run recorded no stress measurement (a V6 run): see v7_memory.diagnose_v6_failure")
    diag = report.get("v6_failure_diagnosis")
    if diag and report.get("verdict") == "DRY_RUN":
        out.append(f"V6 diagnosis:   {diag.get('conclusion')}")
    out.append(f"quality_claim_allowed={report.get('quality_claim_allowed')} promotion_allowed={report.get('promotion_allowed')}"
               f" report_file={report.get('report_file')}")
    if report.get("_exit_value_truncated"):
        out.append("NOTE: the exit value was truncated by the Jobs API; read report_file for the full report")
    return "\n".join(out)


# ====================================================================================================================
# commands
# ====================================================================================================================
def cmd_doctor(_: List[str]) -> int:
    ok = True
    p = subprocess.run(["databricks", "--version"], capture_output=True, text=True) if _which("databricks") else None
    print(f"databricks CLI: {p.stdout.strip() if p else 'NOT FOUND'}")
    ok &= p is not None
    if p:
        q = subprocess.run(["databricks", "current-user", "me", "--profile", profile(), "-o", "json"],
                           capture_output=True, text=True)
        print(f"profile {profile()!r}: {'works' if q.returncode == 0 else 'NOT authenticated (run: databricks auth login)'}")
        ok &= q.returncode == 0
    if os.environ.get("DATABRICKS_TOKEN") or os.environ.get("DATABRICKS_HOST"):
        print("note: DATABRICKS_TOKEN/HOST set in the environment override the saved profile; unset them to use it")
    cfg = Path(os.environ.get("DATABRICKS_CONFIG_FILE", Path.home() / ".databrickscfg"))
    if cfg.exists() and cfg.stat().st_mode & 0o077:
        print(f"warning: {cfg} is readable by other users: chmod 600 {cfg}")
    try:
        conf = load_conf()
        print(f"settings {CONF}: {len(conf)} entries" if conf else f"settings {CONF}: missing (see scripts/termux/v7.env.example)")
        build_payload(build_params(conf, {}, confirm=None), conf)
        print("plan: complete")
    except ControllerError as e:
        print(f"plan: {e}")
        ok = False
    print(f"notebook file: {NOTEBOOK_FILE} ({'present' if NOTEBOOK_FILE.exists() else 'MISSING'})")
    return 0 if ok else 1


def _which(name: str) -> bool:
    return any((Path(d) / name).exists() for d in os.environ.get("PATH", "").split(os.pathsep) if d)


def _local_head() -> Optional[str]:
    p = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True)
    return p.stdout.strip() if p.returncode == 0 else None


def cmd_sync(_: List[str]) -> int:
    """Fast-forward the local clone, then put the workspace Git folder (REPO_ROOT) on the same branch."""
    conf = load_conf()
    subprocess.run(["git", "-C", str(REPO), "fetch", "origin", BRANCH], check=True)
    subprocess.run(["git", "-C", str(REPO), "checkout", "-B", BRANCH, "FETCH_HEAD"], check=True)
    if not conf.get("REPO_ROOT"):
        raise ControllerError(f"REPO_ROOT is not set in {CONF}")
    cli("repos", "update", conf["REPO_ROOT"], "--branch", BRANCH)
    print(f"local {REPO} and workspace {conf['REPO_ROOT']} on {BRANCH} @ {_local_head()}")
    return 0


def cmd_import(_: List[str]) -> int:
    conf = load_conf()
    target = conf.get("VINCENT_NOTEBOOK_PATH")
    if not target:
        raise ControllerError(f"VINCENT_NOTEBOOK_PATH is not set in {CONF}")
    cli("workspace", "import", target, "--file", str(NOTEBOOK_FILE), "--format", "JUPYTER", "--overwrite",
        json_out=False)
    print(f"imported {NOTEBOOK_FILE.name} -> {target}")
    return 0


def _plan(args: List[str], confirm: Optional[str]) -> Dict[str, Any]:
    conf = load_conf()
    overrides = parse_overrides(args)
    if "REPO_COMMIT" not in overrides and "REPO_COMMIT" not in conf:
        head = _local_head()
        if head:
            overrides["REPO_COMMIT"] = head        # the notebook refuses a workspace checkout at another commit
    return build_payload(build_params(conf, overrides, confirm=confirm), conf)


def cmd_plan(args: List[str]) -> int:
    print(json.dumps(redacted(_plan(args, None)), indent=1))
    print("plan only: nothing was sent (launch sends it after the typed confirmation)")
    return 0


def cmd_launch(args: List[str]) -> int:
    if not sys.stdin.isatty():
        raise ControllerError("launch needs an interactive terminal: the GPU confirmation is typed by hand")
    preview = redacted(_plan(args, GPU_CONFIRM_PHRASE))
    body = preview["body"]
    params = body.get("notebook_params") or body["tasks"][0]["notebook_task"]["base_parameters"]
    print(json.dumps(preview, indent=1))
    print(f"\nThis starts GPU compute: STAGES={params['STAGES']} CKPT_DEST={params['CKPT_DEST']} "
          f"REPO_COMMIT={params.get('REPO_COMMIT')}")
    typed = input(f"Type {GPU_CONFIRM_PHRASE} to launch (anything else cancels): ").strip()
    if typed != GPU_CONFIRM_PHRASE:
        print("cancelled: nothing launched")
        return 1
    plan = _plan(args, typed)
    tmp = STATE_DIR / "payload.json"
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    tmp.write_text(json.dumps(plan["body"]))
    try:
        res = cli("jobs", plan["mode"], "--json", f"@{tmp}", "--no-wait")
    finally:
        tmp.unlink(missing_ok=True)
    run_id = res.get("run_id")
    _record_run(run_id, {"mode": plan["mode"], "stages": params["STAGES"], "ckpt_dest": params["CKPT_DEST"],
                         "repo_commit": params.get("REPO_COMMIT")})
    print(f"launched run_id={run_id}  (follow: v7_controller.py wait {run_id}; result: v7_controller.py result {run_id})")
    return 0


def _run_state(run_id: str) -> Dict[str, Any]:
    run = cli("jobs", "get-run", str(run_id))
    state = run.get("state") or {}
    return {"life_cycle_state": state.get("life_cycle_state"), "result_state": state.get("result_state"),
            "state_message": state.get("state_message"), "run_page_url": run.get("run_page_url"), "_run": run}


def cmd_status(args: List[str]) -> int:
    rid = _rid(args)
    s = _run_state(rid)
    print(json.dumps({k: v for k, v in s.items() if k != "_run"}, indent=1))
    return 0


def cmd_wait(args: List[str]) -> int:
    rid = _rid(args)
    poll = int(load_conf().get("VINCENT_POLL_SECONDS", "60"))
    while True:
        s = _run_state(rid)
        print(time.strftime("%H:%M:%S"), s["life_cycle_state"], s["result_state"] or "", flush=True)
        if s["life_cycle_state"] in ("TERMINATED", "SKIPPED", "INTERNAL_ERROR"):
            return cmd_result([str(rid)])
        time.sleep(poll)


def cmd_result(args: List[str]) -> int:
    rid = _rid(args)
    run = _run_state(rid)["_run"]
    output = cli("jobs", "get-run-output", str(task_run_id(run)))
    report = extract_exit(output)
    (STATE_DIR / "results").mkdir(parents=True, exist_ok=True)
    path = STATE_DIR / "results" / f"run_{rid}.json"
    path.write_text(json.dumps(report, indent=1))
    print(summarise(report))
    print(f"\nexit JSON saved: {path}")
    return 0


def cmd_cancel(args: List[str]) -> int:
    rid = _rid(args)
    cli("jobs", "cancel-run", str(rid), json_out=False)
    print(f"cancel requested for run_id={rid}")
    return 0


def cmd_last(_: List[str]) -> int:
    print(last_run_id() or "no runs recorded")
    return 0


def cmd_summary(args: List[str]) -> int:
    data = json.loads(Path(args[0]).read_text())
    print(summarise(data.get("exit", data)))
    return 0


COMMANDS = {"doctor": cmd_doctor, "sync": cmd_sync, "import": cmd_import, "plan": cmd_plan, "launch": cmd_launch,
            "status": cmd_status, "wait": cmd_wait, "result": cmd_result, "cancel": cmd_cancel, "last": cmd_last,
            "summary": cmd_summary}


def main(argv: Sequence[str]) -> int:
    if not argv or argv[0] not in COMMANDS:
        print(__doc__)
        return 2
    try:
        return COMMANDS[argv[0]](list(argv[1:]))
    except ControllerError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\ninterrupted (a launched run keeps running; `cancel` stops it)", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
