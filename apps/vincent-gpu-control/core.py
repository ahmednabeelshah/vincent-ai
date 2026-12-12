"""Vincent GPU control: one reviewed saved job, no arbitrary execution."""
import hashlib
import json
import math
import re
import time

HOST = "https://dbc-4f65fcb3-c7e8.cloud.databricks.com"
ACTIVE = {"QUEUED", "PENDING", "RUNNING", "TERMINATING", "BLOCKED", "WAITING_FOR_RETRY"}
TERMINAL = {"TERMINATED", "SKIPPED", "INTERNAL_ERROR"}
HEX = re.compile(r"[a-f0-9]{64}")
SAFE = re.compile(r"[A-Za-z0-9_.:-]{1,96}")
def positive(value):
    return type(value) is int and 0 < value < 2**53

def fingerprint(settings):
    return hashlib.sha256(json.dumps(settings, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()).hexdigest()

def code(value):
    return value if isinstance(value, str) and SAFE.fullmatch(value) else None

def number(value):
    return value if type(value) in (int,float) and math.isfinite(value) else None

def report(raw):
    if not isinstance(raw,str) or len(raw)>1_000_000:
        return None
    r=json.loads(raw)
    if not isinstance(r,dict):
        return None
    s=r.get("stages") or {}
    sel=s.get("selection") or {}
    gate=r.get("quality_gate") or {}
    g=gate.get("result") or {}
    return {
        "verdict":code(r.get("verdict")),
        "platform":code(r.get("platform")),
        "quality_gate":code(gate.get("status")),
        "promotable":g.get("promotable") if type(g.get("promotable")) is bool else None,
        "quality_claim_allowed":r.get("quality_claim_allowed") is True,
        "selected_step":number(sel.get("step")),
        "learning_rate":number(sel.get("lr")),
        "validation_loss":number(sel.get("validation_loss")),
        "initial_validation_loss":number(sel.get("validation_loss_step0")),
        "failed_checks":[code(x) for x in (g.get("failed") or [])[:40] if code(x)],
        "elapsed_minutes":number(r.get("elapsed_minutes")),
    }

def verified_policy(raw, job_id, settings, now=None):
    """Administrator policy is intentionally absent by default; only one launch per nonce."""
    now=int(time.time()) if now is None else now
    try:
        p=json.loads(raw)
        keys={"schema","job_id","settings_sha256","not_before","expires","nonce",
              "reviewed","free_compute_verified","exclusive_launch_path","workspace_inventory_verified"}
        if set(p)!=keys or p["schema"]!="vincent-native-app-v1" or p["job_id"]!=job_id:
            raise ValueError()
        if any(p[k] is not True for k in ("reviewed","free_compute_verified","exclusive_launch_path","workspace_inventory_verified")):
            raise ValueError()
        if type(p["not_before"]) is not int or type(p["expires"]) is not int or not p["not_before"]<=now<p["expires"] or p["expires"]-p["not_before"]>86400:
            raise ValueError()
        if not HEX.fullmatch(p["settings_sha256"]) or fingerprint(settings)!=p["settings_sha256"]:
            raise ValueError()
        if not HEX.fullmatch(p["nonce"]):
            raise ValueError()
        if settings.get("max_concurrent_runs")!=1 or settings.get("queue",{}).get("enabled") is not False:
            raise ValueError()
        if any(settings.get(k) for k in ("schedule","trigger","continuous")):
            raise ValueError()
        if settings.get("parameters"):
            raise ValueError()
        tasks=settings.get("tasks")
        if not isinstance(tasks,list) or len(tasks)!=1:
            raise ValueError()
        task=tasks[0]
        gpu=task.get("compute",{}).get("hardware_accelerator")
        if gpu not in ("GPU_1xA10","GPU_1xRTX6000") or task.get("max_retries")!=0:
            raise ValueError()
        if task.get("disable_auto_optimization") is not True:
            raise ValueError()
        if any(k in task for k in ("new_cluster","existing_cluster_id","job_cluster_key")):
            raise ValueError()
        timeout=task.get("timeout_seconds")
        if not positive(timeout) or not 600<=timeout<=14400 or now+timeout>p["expires"]:
            raise ValueError()
        if settings.get("timeout_seconds")!=timeout:
            raise ValueError()
        src=settings.get("git_source") or {}
        if src.get("git_url")!="https://github.com/ahmednabeelshah/vincent-ai" or not re.fullmatch(r"[a-f0-9]{40}",src.get("git_commit","")) or src.get("git_branch") or src.get("git_tag"):
            raise ValueError()
        notebook=task.get("notebook_task") or {}
        if notebook.get("source")!="GIT" or not re.fullmatch(r"notebooks/[A-Za-z0-9_./-]+\.ipynb",notebook.get("notebook_path","")) or ".." in notebook["notebook_path"].split("/"):
            raise ValueError()
        params=notebook.get("base_parameters") or {}
        if params.get("ALLOW_A10G_FALLBACK")!="no" or params.get("RUN")!="yes" or params.get("DRY_RUN")!="no":
            raise ValueError()
        if params.get("REPO_COMMIT")!=src["git_commit"] or not HEX.fullmatch(params.get("EXPECT_NOTEBOOK_SHA256","")):
            raise ValueError()
        if params.get("CONFIRM_GPU") not in ("I-AUTHORIZE-GPU-VALIDATION","I-AUTHORIZE-GPU-TRAINING"):
            raise ValueError()
        if int(params.get("AUTH_EXPIRES_UNIX","0"))<now+timeout:
            raise ValueError()
        envs=settings.get("environments") or []
        if len(envs)!=1 or envs[0].get("environment_key")!=task.get("environment_key") or envs[0].get("spec",{}).get("base_environment")!="databricks_ai_v6":
            raise ValueError()
        return p
    except (ValueError, TypeError, KeyError, AttributeError, OverflowError):
        return None

def launch(api, job_id, raw_policy, now=None):
    job=api.get_job(job_id)
    if job.get("job_id")!=job_id or job.get("next_page_token") or job.get("has_more"):
        raise RuntimeError("Job identity or completeness not verified")
    settings=job.get("settings") or {}
    p=verified_policy(raw_policy,job_id,settings,now)
    if not p:
        raise RuntimeError("Execution disabled: administrator-reviewed policy required")
    if api.active_runs():
        raise RuntimeError("Another visible run is active; no GPU submitted")
    # Never take job ID, notebook, overrides or nonce from the request.
    # One durable idempotency token per reviewed policy, across app restarts.
    token=hashlib.sha256(("vincent-native:"+str(job_id)+":"+p["nonce"]).encode()).hexdigest()
    # Re-read settings immediately before submission.
    current=api.get_job(job_id)
    if current.get("job_id")!=job_id or current.get("next_page_token") or current.get("has_more") or not verified_policy(raw_policy,job_id,current.get("settings") or {},now):
        raise RuntimeError("Job settings changed; no GPU submitted")
    result=api.run_now(job_id,token)
    if not positive(result.get("run_id")):
        raise RuntimeError("Ambiguous result: inspect job history, do not reauthorize")
    return result["run_id"]
