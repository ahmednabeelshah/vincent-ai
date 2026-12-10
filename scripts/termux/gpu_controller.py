#!/usr/bin/env python3
"""Vincent dual-GPU controller (Termux or any shell): staged GPU readiness on A10G or RTX PRO 6000 Blackwell, run
now or scheduled server-side in Asia/Kolkata time, then (optionally) full training with the dual-GPU V8 notebook.

Credentials: only the Databricks CLI profile already saved on the device (`--profile`, default
$VINCENT_DATABRICKS_PROFILE / $DATABRICKS_CONFIG_PROFILE / DEFAULT). Never asks for, reads, prints or stores a token;
the settings file holds non-secret values only and refuses anything that looks like a credential (same checks as the
V7 controller).

What runs where:
  * A Databricks JOB holds the work: task `readiness` (notebooks/12_gpu_readiness.py, 15 gates, stop at first failure)
    and, for --stage train, task `train` (notebooks/vincent_quant_32b_dual_v8.ipynb on either GPU) that depends on
    `readiness` with run_if ALL_SUCCESS on the same job cluster; the readiness notebook raises unless its verdict is
    READY, and V8 itself refuses to train without a fresh, genuine stress receipt for the profile it selects (read
    from the readiness receipts directory, fingerprint of this machine, current runtime code).
  * Two authorizations, typed separately: I-AUTHORIZE-GPU-VALIDATION (readiness) and, for training only,
    I-AUTHORIZE-GPU-TRAINING. Neither phrase is ever stored locally or printed in a plan.
  * --at schedules the job SERVER-SIDE (Quartz cron with the year field, timezone Asia/Kolkata, max 1 concurrent run).
    The phone can go offline. The GPU authorization the job carries expires AUTH_WINDOW_HOURS after the scheduled time.
  * Pins: the job's notebooks run from the workspace Git folder at REPO_COMMIT (the notebook refuses another HEAD) and
    the readiness notebook refuses a file whose sha256 differs from the one computed here.
  * Duplicates: a submission key = sha256(commit, notebook sha(s), platform, mode, stage, time). A key already in the
    local state is not resubmitted (`recover` reconciles with the server); `run-now` carries it as the Jobs API
    idempotency_token, so a retried request after a dropped connection cannot start a second run.
  * Retries: read-only calls and token-carrying run-now are retried with bounded exponential backoff; job create is
    preceded and followed by a lookup by name (never blindly retried).

    gpu_controller.py validate [OPTIONS]   one command: sync, doctor, readiness only (typed validation phrase)
    gpu_controller.py train [OPTIONS]      one command: sync, doctor, readiness then V8 training (both phrases)
    gpu_controller.py doctor | discover | plan [OPTIONS] | launch [OPTIONS] | go [OPTIONS]
    gpu_controller.py status [RUN_ID] | wait [RUN_ID] | result [RUN_ID] | cancel [RUN_ID] | pause | recover | last
OPTIONS: --platform auto|rtx6000|a10g  --mode conservative|optimized  --stage readiness|train
         --at "YYYY-MM-DD HH:MM" (Asia/Kolkata)  --allow-a10g-fallback
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v7_controller as V7C  # noqa: E402  (credential checks, V7 training parameters)

REPO = Path(os.environ.get("VINCENT_REPO", HERE.parents[1]))
CONF = Path(os.environ.get("VINCENT_GPU_CONF", Path.home() / ".config" / "vincent" / "gpu.env"))
STATE_DIR = Path(os.environ.get("VINCENT_GPU_STATE", Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local"
                                                                                     / "state")) / "vincent" / "gpu"))
BRANCH = os.environ.get("VINCENT_BRANCH", "dev/rtx6000-final-readiness")
READINESS_NB = "notebooks/12_gpu_readiness.py"
TRAIN_NB = {"a10g": "notebooks/vincent_quant_32b_dual_v8.ipynb",          # one notebook, runtime chosen by profile
            "rtx_pro_6000_blackwell": "notebooks/vincent_quant_32b_dual_v8.ipynb"}
GPU_PHRASE = "I-AUTHORIZE-GPU-VALIDATION"
TRAIN_PHRASE = "I-AUTHORIZE-GPU-TRAINING"                                 # == the V8 notebook's GPU_CONFIRM_PHRASE
TZ = "Asia/Kolkata"
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))     # Asia/Kolkata has no DST
AUTH_WINDOW_HOURS = 6.0
PLATFORM_PATTERNS = {"a10g": re.compile(r"\bA10G\b", re.I),
                     "rtx_pro_6000_blackwell": re.compile(r"RTX\s*PRO\s*6000", re.I)}
KEYS = ("VINCENT_REPO_ROOT", "VINCENT_CKPT_DEST", "VINCENT_JOB_NAME", "VINCENT_NODE_TYPE_A10G",
        "VINCENT_NODE_TYPE_RTX", "VINCENT_SPARK_VERSION", "VINCENT_POLL_SECONDS", "VINCENT_MAX_RETRIES",
        "VINCENT_TIMEOUT_SECONDS", "VINCENT_STRESS_STEPS", "VINCENT_LICENSE_ACK")
TRANSIENT = re.compile(r"timed? ?out|connection (reset|refused|aborted)|temporar|unavailable|503|502|504|429|"
                       r"network is unreachable|EOF|TLS handshake|could not resolve", re.I)


class ControllerError(RuntimeError):
    pass


# ==================================================================================================================
# settings and state
# ==================================================================================================================
def load_conf(path: Optional[Path] = None) -> Dict[str, str]:
    path = path or CONF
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
        try:
            V7C._check_value(key, value)
        except V7C.ControllerError as e:
            raise ControllerError(str(e))
        if key not in KEYS:
            raise ControllerError(f"{path}:{n}: unknown setting {key}")
        out[key] = value
    return out


def _atomic(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load_state() -> Dict[str, Any]:
    p = STATE_DIR / "state.json"
    if p.exists():
        return json.loads(p.read_text())
    return {"submissions": {}, "job_id": None, "events": []}


def save_state(st: Dict[str, Any]) -> None:
    _atomic(STATE_DIR / "state.json", st)


def log_event(st: Dict[str, Any], **kw: Any) -> None:
    st.setdefault("events", []).append({"utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), **kw})
    st["events"] = st["events"][-200:]


# ==================================================================================================================
# Databricks CLI (saved profile only), bounded retries
# ==================================================================================================================
def profile() -> str:
    return V7C.profile()


Runner = Callable[..., subprocess.CompletedProcess]


def cli(*args: str, json_out: bool = True, retries: int = 0, runner: Runner = subprocess.run,
        sleep: Callable[[float], None] = time.sleep) -> Any:
    cmd = ["databricks", *args, "--profile", profile()] + (["-o", "json"] if json_out else [])
    last = ""
    for attempt in range(retries + 1):
        try:
            p = runner(cmd, capture_output=True, text=True, timeout=300)
        except FileNotFoundError:
            raise ControllerError("databricks CLI not found (install it in Termux and run `databricks auth login` "
                                  "once; this controller reuses that profile)")
        except subprocess.TimeoutExpired:
            p = subprocess.CompletedProcess(cmd, 124, "", "timed out after 300s")
        if p.returncode == 0:
            if not json_out:
                return p
            try:
                return json.loads(p.stdout) if p.stdout.strip() else {}
            except json.JSONDecodeError:
                raise ControllerError(f"unexpected CLI output for {' '.join(args[:3])}: {p.stdout[:200]}")
        last = (p.stderr or p.stdout).strip()[:400]
        if attempt < retries and TRANSIENT.search(last):
            sleep(min(60.0, 2.0 ** attempt * 2))
            continue
        break
    raise ControllerError(f"databricks {' '.join(args[:3])} failed: {last}")


# ==================================================================================================================
# discovery
# ==================================================================================================================
def discover(node_types: Dict[str, Any], versions: Dict[str, Any]) -> Dict[str, Any]:
    """Compatible single-GPU node types per platform (matched on the description the workspace reports, never on an
    assumed instance name) and the newest ML GPU runtime."""
    out: Dict[str, Any] = {"node_types": {}, "spark_version": None}
    for nt in node_types.get("node_types", []):
        text = " ".join(str(nt.get(k, "")) for k in ("node_type_id", "description", "instance_type_id"))
        info = nt.get("node_info") or {}
        gpus = nt.get("num_gpus") or info.get("num_gpus") or 0
        for plat, pat in PLATFORM_PATTERNS.items():
            if pat.search(text) and int(gpus) == 1:
                out["node_types"].setdefault(plat, []).append(
                    {"node_type_id": nt["node_type_id"], "description": nt.get("description"),
                     "memory_mb": nt.get("memory_mb"), "num_cores": nt.get("num_cores")})
    for plat in out["node_types"]:
        out["node_types"][plat].sort(key=lambda d: (d.get("memory_mb") or 0))
    ml = [v["key"] for v in versions.get("versions", []) if "-gpu-ml-" in v.get("key", "")
          and "photon" not in v.get("key", "") and "aarch64" not in v.get("key", "")]

    def ver(k):
        m = re.match(r"(\d+)\.(\d+)", k)
        return (int(m.group(1)), int(m.group(2))) if m else (0, 0)
    out["spark_version"] = max(ml, key=ver) if ml else None
    return out


# ==================================================================================================================
# plan
# ==================================================================================================================
def parse_at(text: str, now: Optional[dt.datetime] = None) -> dt.datetime:
    """'YYYY-MM-DD HH:MM' in Asia/Kolkata -> aware datetime. Must be at least 5 minutes ahead."""
    try:
        t = dt.datetime.strptime(text.strip(), "%Y-%m-%d %H:%M").replace(tzinfo=IST)
    except ValueError:
        raise ControllerError("--at must be 'YYYY-MM-DD HH:MM' (Asia/Kolkata)")
    now = now or dt.datetime.now(IST)
    if t < now + dt.timedelta(minutes=5):
        raise ControllerError(f"--at {text} IST is not at least 5 minutes in the future")
    return t


def quartz(t: dt.datetime) -> str:
    """One-shot Quartz cron: sec min hour day month ? year."""
    return f"0 {t.minute} {t.hour} {t.day} {t.month} ? {t.year}"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def local_head() -> Optional[str]:
    p = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True)
    return p.stdout.strip() if p.returncode == 0 else None


def dirty() -> bool:
    return bool(subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True).stdout.strip())


def submission_key(commit: str, nb_sha: str, platform: str, mode: str, stage: str, at: Optional[str]) -> str:
    return hashlib.sha256(json.dumps([commit, nb_sha, platform, mode, stage, at or "now"]).encode()).hexdigest()[:32]


def build_plan(conf: Dict[str, str], found: Dict[str, Any], *, platform: str, mode: str, stage: str,
               at: Optional[dt.datetime], allow_a10g_fallback: bool, commit: str, confirm: Optional[str],
               train_confirm: Optional[str] = None, now: Optional[dt.datetime] = None) -> Dict[str, Any]:
    if platform not in ("auto", "rtx6000", "a10g") or mode not in ("conservative", "optimized") or \
            stage not in ("readiness", "train"):
        raise ControllerError("--platform auto|rtx6000|a10g --mode conservative|optimized --stage readiness|train")
    for need in ("VINCENT_REPO_ROOT", "VINCENT_CKPT_DEST"):
        if not conf.get(need):
            raise ControllerError(f"{need} is not set (add it to {CONF})")
    # which hardware the job requests: RTX first when allowed, A10G only when asked or as authorized fallback
    order = {"rtx6000": ["rtx_pro_6000_blackwell"] + (["a10g"] if allow_a10g_fallback else []),
             "a10g": ["a10g"], "auto": ["rtx_pro_6000_blackwell", "a10g"]}[platform]
    override = {"rtx_pro_6000_blackwell": conf.get("VINCENT_NODE_TYPE_RTX"), "a10g": conf.get("VINCENT_NODE_TYPE_A10G")}
    chosen = None
    for plat in order:
        nt = override[plat] or ((found.get("node_types") or {}).get(plat) or [{}])[0].get("node_type_id")
        if nt:
            chosen = (plat, nt)
            break
    if chosen is None:
        raise ControllerError(f"no compatible single-GPU node type found for {order} in this workspace "
                              "(`discover` lists what was found; or set VINCENT_NODE_TYPE_RTX / _A10G)")
    plat, node_type = chosen
    fallback = platform == "rtx6000" and plat == "a10g"
    spark = conf.get("VINCENT_SPARK_VERSION") or found.get("spark_version")
    if not spark:
        raise ControllerError("no ML GPU runtime found (set VINCENT_SPARK_VERSION)")
    nb_path = REPO / READINESS_NB
    nb_sha = _sha(nb_path)
    train_sha = None
    if stage == "train":
        tnb = REPO / TRAIN_NB[plat]
        if not tnb.exists():
            raise ControllerError(f"training notebook missing ({TRAIN_NB[plat]}): run --stage readiness only")
        train_sha = _sha(tnb)
    at_text = at.strftime("%Y-%m-%d %H:%M") if at else None
    key = submission_key(commit, nb_sha + (f":{train_sha}" if train_sha else ""), plat, mode, stage, at_text)
    start = at or (now or dt.datetime.now(IST))
    expires = start.timestamp() + AUTH_WINDOW_HOURS * 3600
    if confirm is not None and confirm != GPU_PHRASE:
        raise ControllerError("confirmation phrase does not match: nothing sent")
    root = conf["VINCENT_REPO_ROOT"].rstrip("/")
    timeout = int(conf.get("VINCENT_TIMEOUT_SECONDS", "43200"))
    params = {"RUN": "yes" if confirm else "no", "CONFIRM_GPU": confirm or "", "REPO_ROOT": root,
              "REPO_COMMIT": commit, "CKPT_DEST": conf["VINCENT_CKPT_DEST"],
              "REQUEST": {"rtx_pro_6000_blackwell": "rtx6000", "a10g": "a10g"}[plat] if not fallback else "rtx6000",
              "MODE": mode, "ALLOW_A10G_FALLBACK": "yes" if fallback else "no", "STOP_AFTER": "15",
              "STRESS_STEPS": conf.get("VINCENT_STRESS_STEPS", "2"), "AUTH_EXPIRES_UNIX": f"{expires:.0f}",
              "EXPECT_NOTEBOOK_SHA256": nb_sha, "FAIL_ON_NOT_READY": "yes" if stage == "train" else "no"}
    cluster = {"spark_version": spark, "node_type_id": node_type, "num_workers": 0,
               "spark_conf": {"spark.databricks.cluster.profile": "singleNode", "spark.master": "local[*]"},
               "custom_tags": {"ResourceClass": "SingleNode", "vincent_submission": key},
               "data_security_mode": "SINGLE_USER"}
    tasks = [{"task_key": "readiness", "job_cluster_key": "gpu", "timeout_seconds": timeout,
              "notebook_task": {"notebook_path": f"{root}/{READINESS_NB[:-3]}", "source": "WORKSPACE",
                                "base_parameters": params}}]
    if stage == "train":
        if confirm and train_confirm != TRAIN_PHRASE:
            raise ControllerError("training confirmation phrase does not match: nothing sent "
                                  "(training needs its own phrase, separate from the validation phrase)")
        if confirm and not conf.get("VINCENT_LICENSE_ACK"):
            raise ControllerError(f"VINCENT_LICENSE_ACK is not set (add it to {CONF}): training records it")
        dest = conf["VINCENT_CKPT_DEST"].rstrip("/")
        authorized = bool(confirm and train_confirm == TRAIN_PHRASE)
        tparams = {"RUN": "yes" if authorized else "no", "CONFIRM_GPU": TRAIN_PHRASE if authorized else "",
                   "DRY_RUN": "no", "REPO_ROOT": root, "REPO_COMMIT": commit, "CKPT_DEST": f"{dest}/quant_v8",
                   "RECEIPT_DIR": f"{dest}/receipts",            # where the readiness task writes its receipts
                   "LICENSE_ACK": conf.get("VINCENT_LICENSE_ACK", ""), "STAGES": "all", "RESUME": "auto",
                   "REQUEST": params["REQUEST"], "MODE": mode, "ALLOW_A10G_FALLBACK": params["ALLOW_A10G_FALLBACK"],
                   # training starts after readiness: its window is the readiness window plus the readiness timeout
                   "AUTH_EXPIRES_UNIX": f"{expires + timeout:.0f}", "EXPECT_NOTEBOOK_SHA256": train_sha}
        tasks.append({"task_key": "train", "depends_on": [{"task_key": "readiness"}], "run_if": "ALL_SUCCESS",
                      "job_cluster_key": "gpu", "timeout_seconds": timeout,
                      "notebook_task": {"notebook_path": f"{root}/{TRAIN_NB[plat].rsplit('.', 1)[0]}",
                                        "source": "WORKSPACE", "base_parameters": tparams}})
    settings: Dict[str, Any] = {
        "name": conf.get("VINCENT_JOB_NAME", "vincent-gpu-readiness"), "max_concurrent_runs": 1,
        "timeout_seconds": timeout, "tags": {"vincent": "gpu-readiness", "submission": key},
        "job_clusters": [{"job_cluster_key": "gpu", "new_cluster": cluster}], "tasks": tasks}
    if at:
        settings["schedule"] = {"quartz_cron_expression": quartz(at), "timezone_id": TZ, "pause_status": "UNPAUSED"}
    return {"key": key, "platform": plat, "node_type": node_type, "fallback": fallback, "stage": stage,
            "mode": mode, "at_ist": at_text, "auth_expires_unix": int(expires), "notebook_sha256": nb_sha,
            "train_notebook_sha256": train_sha, "commit": commit, "settings": settings}


def redacted(plan: Dict[str, Any]) -> Dict[str, Any]:
    return json.loads(json.dumps(plan).replace(GPU_PHRASE, "<typed at launch>")
                      .replace(TRAIN_PHRASE, "<typed at launch>").replace(V7C.GPU_CONFIRM_PHRASE, "<typed at launch>"))


# ==================================================================================================================
# submit / follow
# ==================================================================================================================
def find_job(name: str, run: Callable[..., Any]) -> Optional[int]:
    res = run("jobs", "list", "--name", name, retries=3)
    jobs = res if isinstance(res, list) else res.get("jobs", [])
    ids = [j["job_id"] for j in jobs if (j.get("settings") or {}).get("name") == name]
    if len(ids) > 1:
        raise ControllerError(f"{len(ids)} jobs named {name!r}: delete the extras or set VINCENT_JOB_NAME")
    return ids[0] if ids else None


def submit(plan: Dict[str, Any], *, run: Callable[..., Any] = cli) -> Dict[str, Any]:
    """Create or reset the job, then run it now or leave its schedule armed. Duplicate-safe."""
    st = load_state()
    prior = st["submissions"].get(plan["key"])
    if prior and prior.get("run_id") and prior.get("state") not in ("cancelled",):
        return dict(prior, duplicate=True)
    if prior and plan["at_ist"] and prior.get("state") == "scheduled":
        return dict(prior, duplicate=True)
    name = plan["settings"]["name"]
    job_id = find_job(name, run)
    tmp = STATE_DIR / "job.json"
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    try:
        if job_id is None:
            tmp.write_text(json.dumps(plan["settings"]))
            try:
                job_id = run("jobs", "create", "--json", f"@{tmp}")["job_id"]
            except ControllerError:
                job_id = find_job(name, run)           # the create may have landed before the connection dropped
                if job_id is None:
                    raise
        else:
            guard_existing(job_id, plan, run)
            tmp.write_text(json.dumps({"job_id": job_id, "new_settings": plan["settings"]}))
            run("jobs", "reset", "--json", f"@{tmp}", json_out=False, retries=3)   # reset is idempotent
    finally:
        tmp.unlink(missing_ok=True)
    rec = {"job_id": job_id, "key": plan["key"], "platform": plat_name(plan), "stage": plan["stage"],
           "mode": plan["mode"], "commit": plan["commit"], "notebook_sha256": plan["notebook_sha256"],
           "at_ist": plan["at_ist"], "fallback": plan["fallback"],
           "train_notebook_sha256": plan.get("train_notebook_sha256")}
    if plan["at_ist"]:
        rec.update(state="scheduled", run_id=None)
    else:
        body = {"job_id": job_id, "idempotency_token": plan["key"]}
        tmp.write_text(json.dumps(body))
        try:
            res = run("jobs", "run-now", "--json", f"@{tmp}", "--no-wait", retries=4)
        finally:
            tmp.unlink(missing_ok=True)
        rec.update(state="submitted", run_id=res.get("run_id"))
    st["job_id"] = job_id
    st["submissions"][plan["key"]] = rec
    log_event(st, action="submit", **{k: rec[k] for k in ("key", "job_id", "run_id", "state")})
    save_state(st)
    return rec


ACTIVE = ("PENDING", "QUEUED", "RUNNING", "TERMINATING", "BLOCKED", "WAITING_FOR_RETRY")


def guard_existing(job_id: Any, plan: Dict[str, Any], run: Callable[..., Any]) -> None:
    """Never silently replace another armed schedule or start next to an active run of the same job."""
    job = run("jobs", "get", str(job_id), retries=3)
    settings = job.get("settings") or {}
    sched = settings.get("schedule") or {}
    other = (settings.get("tags") or {}).get("submission")
    if sched and sched.get("pause_status") != "PAUSED" and other != plan["key"]:
        raise ControllerError(f"job {job_id} already has an armed schedule ({sched.get('quartz_cron_expression')} "
                              f"{sched.get('timezone_id')}) for another submission: `cancel` it first")
    res = run("jobs", "list-runs", "--job-id", str(job_id), "--active-only", retries=3)
    runs = res if isinstance(res, list) else res.get("runs", [])
    live = [r.get("run_id") for r in runs if (r.get("state") or {}).get("life_cycle_state") in ACTIVE]
    if live:
        raise ControllerError(f"job {job_id} has an active run {live}: wait for it or `cancel` it first")


def plat_name(plan: Dict[str, Any]) -> str:
    return plan["platform"]


def run_state(run_id: Any, run: Callable[..., Any] = cli) -> Dict[str, Any]:
    r = run("jobs", "get-run", str(run_id), retries=5)
    s = r.get("state") or {}
    return {"life_cycle_state": s.get("life_cycle_state"), "result_state": s.get("result_state"),
            "state_message": s.get("state_message"), "run_page_url": r.get("run_page_url"),
            "tasks": {t.get("task_key"): {"run_id": t.get("run_id"),
                                          "state": (t.get("state") or {}).get("result_state")
                                          or (t.get("state") or {}).get("life_cycle_state")}
                      for t in r.get("tasks") or []}, "_run": r}


def recover(run: Callable[..., Any] = cli) -> Dict[str, Any]:
    """Reconcile local state with the server: find runs of our job, attach scheduled runs to their submission."""
    st = load_state()
    job_id = st.get("job_id")
    if not job_id:
        name = load_conf().get("VINCENT_JOB_NAME", "vincent-gpu-readiness")
        job_id = find_job(name, run)
        st["job_id"] = job_id
    if not job_id:
        return {"job_id": None, "runs": []}
    res = run("jobs", "list-runs", "--job-id", str(job_id), retries=5)
    runs = res if isinstance(res, list) else res.get("runs", [])
    out = []
    for r in runs:
        s = r.get("state") or {}
        out.append({"run_id": r.get("run_id"), "trigger": r.get("trigger"), "life_cycle_state": s.get("life_cycle_state"),
                    "result_state": s.get("result_state"), "start_time": r.get("start_time")})
    for sub in st["submissions"].values():
        if sub.get("state") == "scheduled" and not sub.get("run_id"):
            sched = [x for x in out if x["trigger"] == "PERIODIC"]
            if sched:
                sub.update(run_id=max(sched, key=lambda x: x.get("start_time") or 0)["run_id"], state="running")
    active = [x for x in out if x["life_cycle_state"] in ACTIVE]
    log_event(st, action="recover", runs=len(out), active=len(active))
    save_state(st)
    return {"job_id": job_id, "runs": out, "active": active}


def result(run_id: Any, run: Callable[..., Any] = cli) -> Dict[str, Any]:
    s = run_state(run_id, run)
    out: Dict[str, Any] = {"run_id": run_id, "state": {k: v for k, v in s.items() if k != "_run"}}
    for key, t in s["tasks"].items():
        try:
            o = run("jobs", "get-run-output", str(t["run_id"]), retries=5)
        except ControllerError as e:
            out[key] = {"error": str(e)}
            continue
        nb = o.get("notebook_output") or {}
        if nb.get("result"):
            try:
                out[key] = json.loads(nb["result"])
            except json.JSONDecodeError:
                out[key] = {"raw": nb["result"][:2000]}
        else:
            out[key] = {"error": o.get("error") or "no exit value (failed or still running)",
                        "error_trace": (o.get("error_trace") or "")[-1500:]}
    (STATE_DIR / "results").mkdir(parents=True, exist_ok=True)
    _atomic(STATE_DIR / "results" / f"run_{run_id}.json", out)
    return out


def summarise(res: Dict[str, Any]) -> str:
    lines = [f"run {res['run_id']}: {res['state'].get('life_cycle_state')} {res['state'].get('result_state') or ''}",
             f"page: {res['state'].get('run_page_url')}"]
    r = res.get("readiness") or {}
    if "verdict" in r:
        lines.append(f"readiness verdict: {r['verdict']}  first unpassed gate: {r.get('first_unpassed_gate')}  "
                     f"ready profiles: {r.get('ready_profiles')}")
        for k, g in sorted((r.get("gates") or {}).items(), key=lambda kv: int(kv[0])):
            lines.append(f"  gate {int(k):>2} {g['name']:<24} {g['status']}" + (f"  {g['error']}" if g.get("error") else ""))
    elif r:
        lines.append(f"readiness: {r.get('error')}")
    if "train" in res:
        t = res["train"]
        lines.append(V7C.summarise(t) if "verdict" in t else f"train: {t.get('error')}")
    return "\n".join(lines)


def cancel(run_id: Optional[Any], run: Callable[..., Any] = cli) -> Dict[str, Any]:
    """Cancel a run AND pause the job's schedule (so a scheduled job cannot fire later)."""
    st = load_state()
    out: Dict[str, Any] = {}
    if run_id:
        run("jobs", "cancel-run", str(run_id), json_out=False, retries=3)
        out["cancelled_run"] = run_id
    job_id = st.get("job_id")
    if job_id:
        job = run("jobs", "get", str(job_id), retries=3)
        settings = job.get("settings") or {}
        if settings.get("schedule"):
            settings["schedule"]["pause_status"] = "PAUSED"
            tmp = STATE_DIR / "job.json"
            tmp.write_text(json.dumps({"job_id": job_id, "new_settings": settings}))
            try:
                run("jobs", "reset", "--json", f"@{tmp}", json_out=False, retries=3)
            finally:
                tmp.unlink(missing_ok=True)
            out["paused_schedule"] = job_id
    for sub in st["submissions"].values():
        if (run_id and str(sub.get("run_id")) == str(run_id)) or (not run_id and sub.get("state") == "scheduled"):
            sub["state"] = "cancelled"
    log_event(st, action="cancel", **out)
    save_state(st)
    return out


# ==================================================================================================================
# commands
# ==================================================================================================================
def _opts(argv: Sequence[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--platform", default="auto")
    ap.add_argument("--mode", default="conservative")
    ap.add_argument("--stage", default="readiness")
    ap.add_argument("--at")
    ap.add_argument("--allow-a10g-fallback", action="store_true")
    return ap.parse_args(list(argv))


def _discover_live() -> Dict[str, Any]:
    return discover(cli("clusters", "list-node-types", retries=3), cli("clusters", "spark-versions", retries=3))


def _plan_from(argv: Sequence[str], confirm: Optional[str], train_confirm: Optional[str] = None) -> Dict[str, Any]:
    o = _opts(argv)
    commit = local_head()
    if not commit:
        raise ControllerError(f"{REPO} is not a git checkout")
    if dirty():
        raise ControllerError("local checkout has uncommitted changes: the pinned commit would not match the files")
    at = parse_at(o.at) if o.at else None
    return build_plan(load_conf(), _discover_live(), platform=o.platform, mode=o.mode, stage=o.stage, at=at,
                      allow_a10g_fallback=o.allow_a10g_fallback, commit=commit, confirm=confirm,
                      train_confirm=train_confirm)


def cmd_doctor(_: List[str]) -> int:
    rc = V7C.cmd_doctor([]) if os.environ.get("VINCENT_DOCTOR_V7") else 0
    ok = True
    try:
        conf = load_conf()
        print(f"settings {CONF}: {len(conf)} entries" if conf else f"settings {CONF}: missing (scripts/termux/gpu.env.example)")
        for need in ("VINCENT_REPO_ROOT", "VINCENT_CKPT_DEST"):
            if not conf.get(need):
                print(f"  missing {need}")
                ok = False
    except ControllerError as e:
        print(f"settings: {e}")
        ok = False
    try:
        me = cli("current-user", "me", retries=2)
        print(f"profile {profile()!r}: works ({'user ok' if me else 'empty reply'})")
    except ControllerError as e:
        print(f"profile {profile()!r}: {e}")
        return 1
    try:
        found = _discover_live()
        for plat in ("rtx_pro_6000_blackwell", "a10g"):
            nts = found["node_types"].get(plat) or []
            print(f"{plat}: {', '.join(n['node_type_id'] for n in nts) or 'no compatible node type in this workspace'}")
        print(f"ML GPU runtime: {found['spark_version']}")
    except ControllerError as e:
        print(f"discovery: {e}")
        ok = False
    print(f"readiness notebook: {REPO / READINESS_NB} sha256 {_sha(REPO / READINESS_NB)[:16]}")
    tnb = REPO / TRAIN_NB["a10g"]
    print(f"training notebook: {tnb} " + (f"sha256 {_sha(tnb)[:16]}" if tnb.exists() else "MISSING"))
    print(f"local HEAD: {local_head()}  (branch {BRANCH})")
    return 0 if ok and rc == 0 else 1


def cmd_discover(_: List[str]) -> int:
    print(json.dumps(_discover_live(), indent=1))
    return 0


def cmd_plan(argv: List[str]) -> int:
    print(json.dumps(redacted(_plan_from(argv, None)), indent=1))
    print("plan only: nothing was sent")
    return 0


def _confirm(prompt: str, phrase: str) -> Optional[str]:
    typed = input(f"{prompt}\nType {phrase} to continue (anything else cancels): ").strip()
    return typed if typed == phrase else None


def cmd_launch(argv: List[str]) -> int:
    if not sys.stdin.isatty():
        raise ControllerError("launch needs an interactive terminal: the GPU authorization is typed by hand")
    o = _opts(argv)
    preview = _plan_from(argv, None)
    print(json.dumps(redacted(preview), indent=1))
    when = f"scheduled server-side for {preview['at_ist']} {TZ}" if preview["at_ist"] else "starting now"
    typed = _confirm(f"\nThis authorizes GPU compute on {preview['platform']} ({preview['node_type']}), {when}, "
                     f"stage={preview['stage']} mode={preview['mode']} commit={preview['commit'][:12]}.", GPU_PHRASE)
    if not typed:
        print("cancelled: nothing sent")
        return 1
    trained = None
    if o.stage == "train":
        trained = _confirm(f"\nFull training (V8 notebook, sha256 {preview['train_notebook_sha256'][:16]}) runs only "
                           "after readiness passes on the same machine and only with a fresh stress receipt for the "
                           "selected profile. It is a separate authorization.", TRAIN_PHRASE)
        if not trained:
            print("cancelled: nothing sent")
            return 1
    plan = _plan_from(argv, typed, trained)
    rec = submit(plan)
    if rec.get("duplicate"):
        print(f"already submitted (key {plan['key']}): run_id={rec.get('run_id')} state={rec.get('state')} "
              "-> nothing new sent; `recover` / `status` to follow it")
    elif rec["state"] == "scheduled":
        print(f"scheduled: job {rec['job_id']} fires {plan['at_ist']} {TZ} (server-side; the phone may go offline). "
              f"Authorization lapses {AUTH_WINDOW_HOURS:.0f} h after that. `cancel` disarms it.")
    else:
        print(f"started run_id={rec['run_id']} (job {rec['job_id']}); follow: gpu_controller.py wait {rec['run_id']}")
    return 0


def cmd_go(argv: List[str]) -> int:
    """The single owner command: sync the checkout, check everything, then launch (typed authorization)."""
    if dirty():
        raise ControllerError("local checkout has uncommitted changes: commit or stash them first (nothing changed)")
    subprocess.run(["git", "-C", str(REPO), "fetch", "origin", BRANCH], check=True)
    ahead = subprocess.run(["git", "-C", str(REPO), "rev-list", "--count", f"FETCH_HEAD..{BRANCH}"],
                           capture_output=True, text=True)
    if ahead.returncode == 0 and ahead.stdout.strip() not in ("", "0"):
        raise ControllerError(f"local {BRANCH} has commits that are not on origin: push or move them first")
    subprocess.run(["git", "-C", str(REPO), "checkout", "-B", BRANCH, "FETCH_HEAD"], check=True)
    conf = load_conf()
    if conf.get("VINCENT_REPO_ROOT"):
        cli("repos", "update", conf["VINCENT_REPO_ROOT"], "--branch", BRANCH, retries=3)
    if cmd_doctor([]) != 0:
        raise ControllerError("doctor found problems: fix them first (nothing was launched)")
    return cmd_launch(argv)


def _with_stage(argv: List[str], stage: str) -> List[str]:
    if "--stage" in argv or any(a.startswith("--stage=") for a in argv):
        raise ControllerError("`validate` and `train` set the stage themselves: drop --stage")
    return list(argv) + ["--stage", stage]


def cmd_validate(argv: List[str]) -> int:
    """Readiness only on the selected GPU (now or --at), after sync and doctor."""
    return cmd_go(_with_stage(argv, "readiness"))


def cmd_train(argv: List[str]) -> int:
    """Readiness, then V8 full training only if readiness passes (now or --at), after sync and doctor."""
    return cmd_go(_with_stage(argv, "train"))


def _rid(args: List[str]) -> str:
    if args and args[0].isdigit():
        return args[0]
    st = load_state()
    subs = [s for s in st["submissions"].values() if s.get("run_id")]
    if not subs:
        rec = recover()
        if rec.get("runs"):
            return str(rec["runs"][0]["run_id"])
        raise ControllerError("no run recorded: give a RUN_ID")
    return str(subs[-1]["run_id"])


def cmd_status(args: List[str]) -> int:
    s = run_state(_rid(args))
    print(json.dumps({k: v for k, v in s.items() if k != "_run"}, indent=1))
    return 0


def cmd_wait(args: List[str]) -> int:
    rid = _rid(args)
    poll = int(load_conf().get("VINCENT_POLL_SECONDS", "60"))
    failures = 0
    while True:
        try:
            s = run_state(rid)
            failures = 0
        except ControllerError as e:          # network drop on the phone: keep waiting, bounded
            failures += 1
            print(f"{time.strftime('%H:%M:%S')} status unavailable ({failures}/30): {e}", flush=True)
            if failures >= 30:
                raise
            time.sleep(poll)
            continue
        tasks = " ".join(f"{k}={v['state']}" for k, v in s["tasks"].items())
        print(time.strftime("%H:%M:%S"), s["life_cycle_state"], s["result_state"] or "", tasks, flush=True)
        if s["life_cycle_state"] in ("TERMINATED", "SKIPPED", "INTERNAL_ERROR"):
            return cmd_result([rid])
        time.sleep(poll)


def cmd_result(args: List[str]) -> int:
    res = result(_rid(args))
    print(summarise(res))
    print(f"\nsaved: {STATE_DIR / 'results'}")
    return 0 if (res.get("readiness") or {}).get("verdict") == "READY" else 1


def cmd_cancel(args: List[str]) -> int:
    print(json.dumps(cancel(args[0] if args else None), indent=1))
    return 0


def cmd_pause(_: List[str]) -> int:
    print(json.dumps(cancel(None), indent=1))
    return 0


def cmd_recover(_: List[str]) -> int:
    print(json.dumps(recover(), indent=1))
    return 0


def cmd_last(_: List[str]) -> int:
    st = load_state()
    print(json.dumps(list(st["submissions"].values())[-1:] or "no submissions", indent=1))
    return 0


COMMANDS = {"validate": cmd_validate, "train": cmd_train, "doctor": cmd_doctor, "discover": cmd_discover, "plan": cmd_plan, "launch": cmd_launch, "go": cmd_go,
            "status": cmd_status, "wait": cmd_wait, "result": cmd_result, "cancel": cmd_cancel, "pause": cmd_pause,
            "recover": cmd_recover, "last": cmd_last}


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
        print("\ninterrupted (submitted or scheduled runs continue server-side; `cancel` stops them)", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
