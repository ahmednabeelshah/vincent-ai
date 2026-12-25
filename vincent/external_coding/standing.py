"""Owner-controlled admission and deterministic public research discovery.

Only trusted, independently maintained contracts in this module admit standing
tasks. Generated candidates cannot edit this module, contracts or policy.
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

from .client import CodingEngineError

POLICY_FILE = "owner-policy.json"
POLICY_ID = "vincent-external-research-20261224-v1"
VALIDATION_TASK = "benchmark-logsumexp-positive-infinity-002"
from . import discovery

# The policy authorizes a research namespace, not a finite topic list.
HOLD_CODES = {
    "BILLING_REQUIRED", "AUTH_OR_PERMISSION", "MODEL_NOT_FOUND",
    "TRANSPORT_ERROR", "HTTP_PROVIDER_ERROR", "CORRUPTED_ARTIFACT",
    "BASE_MISMATCH", "PATCH_PROTECTED_PATH_FORBIDDEN", "SECURITY_VALIDATION", "OWNER_REVOKED",
    "OWNER_POLICY_INVALID", "OWNER_POLICY_UNAVAILABLE",
    "INVALID_PROVIDER_RETRY_DEADLINE", "QUOTA_OR_RATE_LIMIT",
    "QUOTA_UNKNOWN_FAIL_CLOSED", "QUOTA_STATE_UNAVAILABLE",
}


def _is_admitted_model(model: object) -> bool:
    name = str(model or "")
    return (
        name.startswith("system.ai.")
        or name == "deepseek-v4.1-flash"
        or name == "openrouter/free"
        or name.endswith(":free")
    )


def read_policy(state: Path) -> dict | None:
    path = state / POLICY_FILE
    if not path.exists():
        return None
    return validate_policy(json.loads(path.read_text(encoding="utf-8")))


POLICY_IDS = frozenset({
    POLICY_ID,
    "vincent-external-research-20261224-v2-deepseek",
})


def validate_policy(p: dict) -> dict:
    if (not isinstance(p, dict)
            or p.get("schema_version") not in (2, 3)
            or p.get("policy_id") not in POLICY_IDS
            or type(p.get("enabled")) is not bool
            or p.get("owner_authorized") is not True
            or p.get("billing_status") not in ("UNVERIFIED", "VERIFIED_FREE")
            or p.get("cost_risk_accepted") is not True
            or not isinstance(p.get("validation_task_id"), str)
            or not (
                re.fullmatch(r"benchmark-logsumexp-positive-infinity-\d{3,6}", p["validation_task_id"])
                or re.fullmatch(r"[a-z0-9][a-z0-9-]{3,63}", p["validation_task_id"])
                and p.get("schema_version") == 3
            )
            or p.get("discovery_scope") != "public-research-python"):
        raise CodingEngineError("Invalid standing owner policy; no standing inference allowed")
    if p.get("schema_version") == 3:
        if "auto_merge_low_risk" in p and type(p["auto_merge_low_risk"]) is not bool:
            raise CodingEngineError("Invalid auto_merge_low_risk flag in standing policy")
        if "max_patch_lines" in p:
            mpl = p["max_patch_lines"]
            if isinstance(mpl, bool) or not isinstance(mpl, int) or not (1 <= mpl <= 500):
                raise CodingEngineError("Invalid max_patch_lines in standing policy")
    return p


def _digest(x: bytes) -> str:
    return hashlib.sha256(x).hexdigest()


def policy_digest(p: dict) -> str:
    return _digest(json.dumps(p, sort_keys=True, separators=(",", ":")).encode())


def live_verified(state: Path, queue: dict, journal: dict, policy: dict) -> bool:
    task = next((t for t in queue["tasks"] if t.get("task_id") == policy["validation_task_id"]), {})
    if (task.get("status") not in ("AWAITING_HUMAN_REVIEW", "AUTO_MERGED")
            or task.get("owner_authorized_live_cycles_started") != 1
            or task.get("owner_authorization", {}).get("allow_cpu_self_correction") is not True):
        return False
    for path in (state / "receipts").glob("*.json"):
        receipt = json.loads(path.read_text(encoding="utf-8"))
        if receipt.get("task_id") != task["task_id"]:
            continue
        fp = receipt.get("fingerprint")
        entry = journal.get("entries", {}).get(fp, {})
        diagnostics = receipt.get("execution_diagnostics") or {}
        requests = diagnostics.get("requests") or []
        successful = {r.get("stage") for r in requests
                      if r.get("http_status") == 200 and r.get("completion_status") == "SUCCESS"
                      and _is_admitted_model(r.get("model"))}
        # Older client labels complete responses as COMPLETED; require real HTTP,
        # exact successful stages and stage completion flags, not token count alone.
        successful |= {r.get("stage") for r in requests
                       if r.get("http_status") == 200 and r.get("completion_status") == "COMPLETED"
                       and _is_admitted_model(r.get("model"))}
        digest = receipt.get("patch_sha256") or ""
        if (receipt.get("status") in ("AWAITING_HUMAN_REVIEW", "AUTO_MERGED") and receipt.get("test_passed") is True
                and diagnostics.get("generation_completed") is True and diagnostics.get("review_completed") is True
                and {"analysis", "generation", "review"}.issubset(successful)
                and re.fullmatch(r"[a-f0-9]{64}", digest)
                and re.fullmatch(r"[a-f0-9]{64}", fp or "")
                and entry.get("status") in ("AWAITING_HUMAN_REVIEW", "AUTO_MERGED") and entry.get("task_id") == task["task_id"]
                and entry.get("patch_sha256") == digest
                and entry.get("base_sha") == task.get("logical_base_sha")
                and re.fullmatch(r"[a-f0-9]{40}", entry.get("candidate_commit") or "")
                and receipt.get("candidate_branch") == entry.get("candidate_branch")
                and str(receipt.get("candidate_branch", "")).startswith("research/databricks-candidate-")
                and (receipt.get("test_metrics") or {}).get("wall_seconds") is not None
                and (receipt.get("test_metrics") or {}).get("os_isolation") == "docker-network-none-read-only"):
            return True
    return False


def standing_status(state: Path, queue: dict, journal: dict, policy: dict) -> str:
    if not policy["enabled"]:
        return "OWNER_REVOKED"
    ignore_legacy = bool(policy.get("ignore_legacy_databricks_holds")) and policy.get("billing_status") == "VERIFIED_FREE"
    pid = policy.get("policy_id", POLICY_ID)
    for task in queue["tasks"]:
        auth = task.get("owner_authorization", {})
        if task.get("task_id") != policy["validation_task_id"] and auth.get("standing_policy_id") not in (pid, POLICY_ID):
            continue
        if ignore_legacy and auth.get("billing_status") == "UNVERIFIED":
            continue
        if task.get("status") == "PROVIDER_COOLDOWN":
            continue
        if (task.get("status") == "PROVIDER_HOLD"
                or (task.get("status") in ("REVIEW_HOLD", "HOLD_INCOMPLETE_RECEIPT")
                    and task.get("last_error_code") in HOLD_CODES)):
            return "PROVIDER_OR_SECURITY_HOLD"
    return "ACTIVE" if live_verified(state, queue, journal, policy) else "PENDING_LIVE_VALIDATION"


def task_template(spec: dict, base: str, evidence: str, policy: dict) -> dict:
    allowed = discovery.validate_spec(spec)
    if not re.fullmatch(r"[a-f0-9]{40}", base) or evidence != discovery.digest(spec):
        raise CodingEngineError("Invalid research evidence or source identity")
    task_id = "auto-research-" + evidence[:32]
    scope = ", ".join(d["path"] + ":" + (d["name"] or "module") for d in spec["scopes"])
    is_v3_free = policy.get("schema_version") == 3 and policy.get("billing_status") == "VERIFIED_FREE"
    auth = {
        "owner_authorized": True,
        "authorized_task_id": task_id,
        "billing_status": "VERIFIED_FREE" if is_v3_free else "UNVERIFIED",
        "cost_risk_accepted": True,
        "maximum_live_cycles": 1,
        "allow_cpu_self_correction": True,
        "standing_policy_id": policy.get("policy_id", POLICY_ID),
        "standing_policy_sha256": policy_digest(policy),
        "source": "Durable owner authorization after verified genuine live validation",
    }
    task = {
        "task_id": task_id, "opportunity_id": evidence, "opportunity_evidence": evidence,
        "experiment_spec": spec, "status": "QUEUED", "target_branch": "main",
        "logical_base_sha": base,
        "task": ("Independently inspect this evidence-selected research scope: " + scope +
                 ". Formulate a novel falsifiable hypothesis about correctness, intelligence or efficiency, "
                 "including expected effect and failure cases. Implement a bounded improvement. "
                 "Independent acceptance is the immutable linked CPU test suite and paired baseline/candidate "
                 "measurement. Preserve interfaces; no checkpoint, infrastructure, dataset or test changes. "
                 "Do not claim capabilities beyond measured evidence."),
        "context_paths": sorted(allowed + [spec["test"]]), "editable_paths": allowed,
        "test_command": ["python3", "-m", "pytest", "-q", spec["test"]],
        "test_timeout_seconds": 600, "test_ram_mb": 4096,
        "owner_authorized_live_cycles_started": 0,
        "owner_authorization": auth,
    }
    if is_v3_free and policy.get("auto_merge_low_risk") is True:
        task["generate_independent_acceptance_test"] = True
    return task


def validate_standing_task(task: dict, policy: dict) -> None:
    expected = task_template(task.get("experiment_spec"), task["logical_base_sha"],
                             task["opportunity_evidence"], policy)
    allowed_extra = {"status", "owner_authorized_live_cycles_started", "weakness_findings"}
    for key, value in expected.items():
        if key not in allowed_extra and task.get(key) != value:
            raise CodingEngineError("Standing task differs from immutable evidence-derived template")


def discover(repo: Path, queue: dict, policy: dict) -> list[dict]:
    base = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    ranked, stats = discovery.opportunities(repo, queue)
    queue["discovery_inventory"] = stats
    if not ranked:
        return []
    score, evidence, spec, _ = ranked[0]
    # For schema v3 auto-merge policies, prefer the highest-ranked low-risk module.
    if policy.get("schema_version") == 3 and policy.get("auto_merge_low_risk") is True:
        from .automerge import is_low_risk_path
        for cand in ranked:
            paths = list((cand[2].get("files") or {}).keys())
            if paths and all(is_low_risk_path(p) for p in paths):
                score, evidence, spec, _ = cand
                break
    task = task_template(spec, base, evidence, policy)
    # Attach deterministic AST weakness findings for targeted hypothesis generation.
    try:
        findings = []
        for rel in task["editable_paths"]:
            p = repo / rel
            if p.is_file():
                src = p.read_text(encoding="utf-8")
                findings.extend(discovery.scan_weaknesses(src, ast.parse(src), rel)[:5])
        if findings:
            task["weakness_findings"] = findings[:10]
    except (OSError, SyntaxError, UnicodeError):
        pass
    queue["tasks"].append(task)
    return [{"opportunity_id": evidence, "score": score, "status": "QUEUED", **stats}]


def evidence_coding_route(queue: dict) -> str | None:
    """Prefer an existing Databricks model with observed successful requests
    when another model repeatedly failed deterministic output formatting."""
    import os
    if os.environ.get("INFERAFT_API_KEY"):
        return None
    from .client import MODEL_REGISTRY
    failures = {}
    for task in queue.get("tasks", []):
        details = task.get("last_failure_diagnostics") or {}
        rule = details.get("validation_rule") or task.get("last_error_code") or ""
        if not str(rule).startswith("PATCH_"):
            continue
        by_model = (details.get("model_usage") or {}).get("by_model", {})
        for model in (MODEL_REGISTRY["coding"], MODEL_REGISTRY["reasoning"]):
            # A reasoning request alone did not cause the generation-format failure.
            requests = (by_model.get(model) or {}).get("requests", 0)
            if isinstance(requests, int) and requests > 1:
                failures[model] = failures.get(model, 0) + 1
    primary, alternate = MODEL_REGISTRY["coding"], MODEL_REGISTRY["reasoning"]
    return alternate if failures.get(primary, 0) > failures.get(alternate, 0) else None


def refresh_guard(state: Path, expected: dict, task_id: str, run_id: str) -> None:
    """Refresh public state before each actual HTTP POST; fail closed on unavailable/revoked policy."""
    try:
        subprocess.run(["git", "fetch", "--no-tags", "origin",
                        "refs/heads/research/vincent-external-coding-state"], cwd=state,
                       check=True, capture_output=True, timeout=20)
        def read(name):
            raw = subprocess.check_output(["git", "show", "FETCH_HEAD:" + name],
                                          cwd=state, stderr=subprocess.DEVNULL, timeout=10)
            return json.loads(raw)
        current = validate_policy(read(POLICY_FILE))
        active = read("journal.json").get("active") or {}
        if (not current["enabled"] or policy_digest(current) != policy_digest(expected)
                or active.get("task_id") != task_id or active.get("run_id") != run_id
                or active.get("expires_at", 0) <= time.time()):
            raise ValueError("revoked")
    except (OSError, ValueError, CodingEngineError, subprocess.SubprocessError):
        error = CodingEngineError("Standing owner policy changed or unavailable; external inference held")
        error.code = "OWNER_POLICY_UNAVAILABLE"
        raise error from None


def dashboard(state: Path, queue: dict, journal: dict, policy: dict) -> str:
    billing = str(policy.get("billing_status") or "UNVERIFIED")
    auto_merge = bool(policy.get("auto_merge_low_risk"))
    lines = ["# Vincent external research dashboard", "",
             "Standing mode: **" + standing_status(state, queue, journal, policy) + "**",
             "",
             f"Billing: {billing} ({'strict INR 0 free cap enforced' if billing == 'VERIFIED_FREE' else 'owner accepts existing inference pricing uncertainty'}).",
             f"No GPU, paid fallback, additional scheduler, or checkpoint changes. Low-risk auto-merge: {'enabled (rollback-protected)' if auto_merge else 'disabled'}.",
             "", "| Task | Status | Last Error | Logical cycles |", "|---|---|---|---:|"]
    for task in queue["tasks"]:
        lines.append("| " + str(task.get("task_id")) + " | " + str(task.get("status"))
                     + " | " + str(task.get("last_error_code") or "-")
                     + " | " + str(task.get("owner_authorized_live_cycles_started", "historical/unknown")) + " |")
    lines += ["", "Discovery inventory: " + json.dumps(queue.get("discovery_inventory", {}), sort_keys=True), "", "Persistent queue, journal and per-run receipts are the authoritative research memory.",
              "Dynamic source/test inventory is re-evaluated each eligible cycle; exact attempted evidence is not repeated.",
              "Scaling and native intelligence targets remain research hypotheses, not verified capabilities.", ""]
    return "\n".join(lines)


def restricted_function(task: dict) -> str | None:
    if re.fullmatch(r"benchmark-logsumexp-positive-infinity-\d{3,6}", str(task.get("task_id", ""))):
        return "logsumexp"
    return None


def validate_function_scope(before: str, after: str, function: str) -> None:
    """Prevent model-produced changes outside the approved pure function."""
    def mask(source):
        tree = ast.parse(source)
        nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == function]
        if len(nodes) != 1:
            raise CodingEngineError("Approved function missing or duplicated")
        node = nodes[0]
        banned = {"open", "exec", "eval", "compile", "globals", "locals", "vars",
                  "getattr", "setattr", "delattr", "breakpoint", "input", "exit", "quit"}
        for item in ast.walk(node):
            if isinstance(item, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal)):
                raise CodingEngineError("Security validation rejected nonlocal or import operation")
            if isinstance(item, ast.Name) and (item.id in banned or item.id.startswith("__")):
                raise CodingEngineError("Security validation rejected introspective operation")
            if isinstance(item, ast.Attribute) and (item.attr.startswith("__") or
                    isinstance(item.ctx, (ast.Store, ast.Del))):
                raise CodingEngineError("Security validation rejected attribute mutation or introspection")
        node.body = [ast.Pass()]
        return ast.dump(tree, include_attributes=False)
    if mask(before) != mask(after):
        raise CodingEngineError("Patch changes declarations outside the approved function body")
