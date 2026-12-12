"""Separate, fixed saved CPU acquisition job; never accepts job overrides."""
import json
import hashlib
import time
from core import fingerprint, positive, HEX

COMMIT = "e0809f76299177aa9412b0273809a8a003903727"
NOTEBOOK = "notebooks/31_neural_fusion_pilot.py"
REPO = "https://github.com/ahmednabeelshah/vincent-ai"
MAX_TIMEOUT = 3600
RUNNER = "25bdd244-46f5-4d44-a661-d040d7624235"
PARAMS = {"CONFIRM": "I-AUTHORIZE-CHECKPOINT-DOWNLOAD", "FILE_WORKERS": "8"}
GATES = ("reviewed", "cpu_only_verified", "credit_coverage_verified",
         "storage_budget_verified", "volume_acl_verified",
         "exclusive_launch_path", "workspace_inventory_verified")

def verified_cpu_policy(raw, job, job_id, now=None):
    now = int(time.time()) if now is None else now
    try:
        p = json.loads(raw)
        if set(p) != {"schema", "job_id", "settings_sha256", "not_before", "expires", "nonce", *GATES}:
            return None
        if p["schema"] != "vincent-native-cpu-v1" or p["job_id"] != job_id or not positive(job_id):
            return None
        if not all(p[k] is True for k in GATES):
            return None
        if type(p["not_before"]) is not int or type(p["expires"]) is not int:
            return None
        if not p["not_before"] <= now < p["expires"] or p["expires"] - p["not_before"] > 86400:
            return None
        if not HEX.fullmatch(p["nonce"]) or not HEX.fullmatch(p["settings_sha256"]):
            return None
        if job.get("job_id") != job_id or job.get("has_more") or job.get("next_page_token"):
            return None
        if job.get("run_as_user_name") != RUNNER:
            return None
        s = job["settings"]
        if fingerprint(s) != p["settings_sha256"] or s.get("max_concurrent_runs") != 1 or s.get("queue", {}).get("enabled") is not False:
            return None
        if any(s.get(k) for k in ("schedule", "continuous", "trigger", "parameters", "job_clusters", "environments")):
            return None
        src = s.get("git_source", {})
        if src.get("git_url") != REPO or src.get("git_provider") != "gitHub" or src.get("git_commit") != COMMIT or src.get("git_branch") or src.get("git_tag"):
            return None
        tasks = s["tasks"]
        if len(tasks) != 1:
            return None
        t = tasks[0]
        # Reject explicit GPU, classic compute, cluster or non-reviewed environment.
        if any(k in t for k in ("compute", "new_cluster", "existing_cluster_id", "job_cluster_key", "environment_key", "libraries")):
            return None
        if t.get("task_key") != "acquire" or type(t.get("max_retries")) is not int or t["max_retries"] != 0:
            return None
        timeout = t.get("timeout_seconds")
        if type(timeout) is not int or not 600 <= timeout <= MAX_TIMEOUT or s.get("timeout_seconds") != timeout or now + timeout > p["expires"]:
            return None
        if t.get("notebook_task") != {"source": "GIT", "notebook_path": NOTEBOOK, "base_parameters": PARAMS}:
            return None
        return p
    except (ValueError, TypeError, KeyError, AttributeError, OverflowError):
        return None

def launch_cpu(api, job_id, raw, now=None):
    # Only administrator-controlled resource ID and policy enter here.
    p = verified_cpu_policy(raw, api.get_job(job_id), job_id, now)
    if not p:
        raise RuntimeError("CPU authorization unavailable")
    if api.active_runs():
        raise RuntimeError("Active run; launch held")
    current = verified_cpu_policy(raw, api.get_job(job_id), job_id, now)
    if not current or current != p:
        raise RuntimeError("CPU settings changed")
    token = hashlib.sha256(("vincent-native-cpu:" + str(job_id) + ":" + p["nonce"]).encode()).hexdigest()
    r = api.run_now(job_id, token)
    if not positive(r.get("run_id")):
        raise RuntimeError("Ambiguous launch; reconcile job history")
    return r["run_id"]
