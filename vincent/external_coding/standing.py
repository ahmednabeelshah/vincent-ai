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
}


def read_policy(state: Path) -> dict | None:
    path = state / POLICY_FILE
    if not path.exists():
        return None
    return validate_policy(json.loads(path.read_text(encoding="utf-8")))


def validate_policy(p: dict) -> dict:
    if (not isinstance(p, dict) or p.get("schema_version") != 2
            or p.get("policy_id") != POLICY_ID
            or type(p.get("enabled")) is not bool
            or p.get("owner_authorized") is not True
            or p.get("billing_status") != "UNVERIFIED"
            or p.get("cost_risk_accepted") is not True
            or not isinstance(p.get("validation_task_id"), str)
            or not re.fullmatch(r"benchmark-logsumexp-positive-infinity-\d{3,6}", p["validation_task_id"])
            or p.get("discovery_scope") != "public-research-python"):
        raise CodingEngineError("Invalid standing owner policy; no standing inference allowed")
    return p


def _digest(x: bytes) -> str:
    return hashlib.sha256(x).hexdigest()


def policy_digest(p: dict) -> str:
    return _digest(json.dumps(p, sort_keys=True, separators=(",", ":")).encode())


def live_verified(state: Path, queue: dict, journal: dict, policy: dict) -> bool:
    task = next((t for t in queue["tasks"] if t.get("task_id") == policy["validation_task_id"]), {})
    if (task.get("status") != "AWAITING_HUMAN_REVIEW"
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
                      and str(r.get("model", "")).startswith("system.ai.")}
        # Older client labels complete responses as COMPLETED; require real HTTP,
        # exact successful stages and stage completion flags, not token count alone.
        successful |= {r.get("stage") for r in requests
                       if r.get("http_status") == 200 and r.get("completion_status") == "COMPLETED"
                       and str(r.get("model", "")).startswith("system.ai.")}
        digest = receipt.get("patch_sha256") or ""
        if (receipt.get("status") == "AWAITING_HUMAN_REVIEW" and receipt.get("test_passed") is True
                and diagnostics.get("generation_completed") is True and diagnostics.get("review_completed") is True
                and {"analysis", "generation", "review"}.issubset(successful)
                and re.fullmatch(r"[a-f0-9]{64}", digest)
                and re.fullmatch(r"[a-f0-9]{64}", fp or "")
                and entry.get("status") == "AWAITING_HUMAN_REVIEW" and entry.get("task_id") == task["task_id"]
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
    for task in queue["tasks"]:
        auth = task.get("owner_authorization", {})
        if task.get("task_id") != policy["validation_task_id"] and auth.get("standing_policy_id") != POLICY_ID:
            continue
        if task.get("status") == "PROVIDER_COOLDOWN":
            continue
        if (task.get("status") == "PROVIDER_HOLD"
                or (task.get("status") in ("REVIEW_HOLD", "HOLD_INCOMPLETE_RECEIPT")
                    and task.get("last_error_code") in HOLD_CODES)):
            return "PROVIDER_OR_SECURITY_HOLD"
    return "ACTIVE" if live_verified(state, queue, journal, policy) else "PENDING_LIVE_VALIDATION"


def failure_context(queue: dict, spec: dict) -> list[dict]:
    """Summarize same-file failure evidence for a new, narrower hypothesis revision."""
    paths = set((spec.get("files") or {}).keys())
    rows = []
    for prior in queue.get("tasks", []):
        prior_paths = paths.intersection(prior.get("editable_paths") or [])
        if not prior_paths or prior.get("status") not in ("REVIEW_HOLD", "HOLD_INCOMPLETE_RECEIPT"):
            continue
        diagnostics = prior.get("last_failure_diagnostics") or {}
        code = diagnostics.get("validation_rule") or prior.get("last_error_code")
        if not isinstance(code, str) or not code.startswith("PATCH_"):
            continue
        prior_scopes = (prior.get("experiment_spec") or {}).get("scopes") or []
        for path in sorted(prior_paths):
            for scope in prior_scopes:
                if scope.get("path") != path:
                    continue
                rows.append({
                    "task_id": prior.get("task_id", ""),
                    "run_id": diagnostics.get("run_id", ""),
                    "path": path,
                    "scope_kind": scope.get("kind", ""),
                    "scope_name": (
                        scope.get("class_name", "") + "." + scope.get("name", "")
                        if scope.get("kind") == "method" else scope.get("name") or "module"
                    ),
                    "error_code": code,
                    "stage": diagnostics.get("stage", ""),
                    "patch_regeneration_attempts": diagnostics.get("patch_regeneration_attempts", 0),
                    "patch_regeneration_rules": diagnostics.get("patch_regeneration_rules", []),
                    "response_diagnostics": diagnostics.get("response_diagnostics", []),
                    "request_count": diagnostics.get("request_count", 0),
                    "output_tokens": diagnostics.get("output_tokens", 0),
                    "retry_eligible": diagnostics.get("retry_eligible", False),
                })
    return sorted(rows, key=lambda row: (row["path"], row["task_id"], row["scope_name"]))[-5:]


def task_template(
    spec: dict, base: str, evidence: str, policy: dict,
    prior_failures: list[dict] | None = None,
) -> dict:
    allowed = discovery.validate_spec(spec)
    if not re.fullmatch(r"[a-f0-9]{40}", base) or evidence != discovery.digest(spec):
        raise CodingEngineError("Invalid research evidence or source identity")
    prior_failures = prior_failures or []
    task_id = "auto-research-" + evidence[:32]
    scope = ", ".join(
        d["path"] + ":" + (
            d["class_name"] + "." + d["name"] if d["kind"] == "method"
            else (d["name"] or "module")
        )
        for d in spec["scopes"]
    )
    task_text = (
        "Independently inspect this evidence-selected research scope: " + scope +
        ". Formulate a novel falsifiable hypothesis about correctness, intelligence or efficiency, "
        "including expected effect and failure cases. Implement a bounded improvement. "
        "Prefer the smallest complete function or class-method scope that can satisfy the immutable tests; "
        "do not rewrite an entire class when a method-level edit is sufficient. "
        "If no bounded complete edit is supportable, stop before generation rather than fabricate an empty patch. "
        "Independent acceptance is the immutable linked CPU test suite and paired baseline/candidate "
        "measurement. Preserve interfaces; no checkpoint, infrastructure, dataset or test changes. "
        "Do not claim capabilities beyond measured evidence."
    )
    if prior_failures:
        task_text += (
            " Prior same-file failure evidence (for hypothesis revision, not replay): "
            + json.dumps(prior_failures, sort_keys=True, separators=(",", ":"))
            + ". Avoid repeating those failed declaration scopes. PATCH_EMPTY means the previous cycle "
            "produced no complete replacement; its raw model text is unavailable, so do not infer a more "
            "specific cause. Choose a distinct, smaller evidence-backed method/function scope."
        )
    return {
        "task_id": task_id, "opportunity_id": evidence, "opportunity_evidence": evidence,
        "experiment_spec": spec, "status": "QUEUED", "target_branch": "main",
        "logical_base_sha": base, "failure_context": prior_failures,
        "task": task_text,
        "context_paths": sorted(allowed + [spec["test"]]), "editable_paths": allowed,
        "test_command": ["python3", "-m", "pytest", "-q", spec["test"]],
        "test_timeout_seconds": 600, "test_ram_mb": 4096,
        "owner_authorized_live_cycles_started": 0,
        "owner_authorization": {"owner_authorized": True, "authorized_task_id": task_id,
            "billing_status": "UNVERIFIED", "cost_risk_accepted": True, "maximum_live_cycles": 1,
            "allow_cpu_self_correction": True, "standing_policy_id": POLICY_ID,
            "standing_policy_sha256": policy_digest(policy),
            "source": "Durable owner authorization after verified genuine live validation"}
    }


def validate_standing_task(task: dict, policy: dict, queue: dict | None = None) -> None:
    context = (
        failure_context(queue, task.get("experiment_spec", {}))
        if queue is not None else task.get("failure_context", [])
    )
    expected = task_template(
        task.get("experiment_spec"), task["logical_base_sha"],
        task["opportunity_evidence"], policy, context,
    )
    for key, value in expected.items():
        if key not in {"status", "owner_authorized_live_cycles_started"} and task.get(key) != value:
            raise CodingEngineError("Standing task differs from immutable evidence-derived template")


def discover(repo: Path, queue: dict, policy: dict) -> list[dict]:
    base = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    proposals = discovery.original_hypotheses(repo, queue)
    queue["original_hypothesis_proposals"] = proposals
    queue["acceptance_contract_requests"] = [
        {
            "hypothesis_id": proposal["hypothesis_id"],
            "target_path": proposal["target_path"],
            "scope": proposal["scope"],
            "status": "AWAITING_INDEPENDENT_TEST_AUTHORING",
            "requirements": proposal["contract_requirements"],
        }
        for proposal in proposals
    ]
    ranked, stats = discovery.opportunities(repo, queue)
    stats["source_only_original_hypotheses"] = len(proposals)
    stats["acceptance_contract_requests_pending"] = len(queue["acceptance_contract_requests"])
    queue["discovery_inventory"] = stats
    if not ranked:
        return []
    score, evidence, spec, _ = ranked[0]
    task = task_template(spec, base, evidence, policy, failure_context(queue, spec))
    queue["tasks"].append(task)
    return [{"opportunity_id": evidence, "score": score, "status": "QUEUED", **stats}]


def evidence_coding_route(queue: dict) -> str | None:
    """Prefer an existing Databricks model with observed successful requests
    when another model repeatedly failed deterministic output formatting."""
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
    lines = ["# Vincent external research dashboard", "",
             "Standing mode: **" + standing_status(state, queue, journal, policy) + "**",
             "", "Billing: UNVERIFIED (owner accepts existing inference pricing uncertainty).",
             "No GPU, paid fallback, additional scheduler, checkpoint changes, or automatic candidate merges.",
             "", "| Task | Status | Logical cycles |", "|---|---|---:|"]
    for task in queue["tasks"]:
        lines.append("| " + str(task.get("task_id")) + " | " + str(task.get("status"))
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
