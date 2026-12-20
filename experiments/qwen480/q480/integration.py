"""Isolated Qwen-to-Vincent task/result and checkpoint-continuity contracts.

These schemas validate messages only. They do not connect to, mutate, or activate
the native Vincent architecture or its checkpoints.
"""
import re

SHA40 = re.compile(r"^[0-9a-f]{40}$")
SHA64 = re.compile(r"^[0-9a-f]{64}$")
TASK_OPERATIONS = {"read_research", "write_research_branch", "run_bounded_offline_ci"}
IDENTITY_FIELDS = ("model_revision", "config_sha256", "tokenizer_sha256",
                   "prompt_sha256", "attention")


def validate_task_envelope(task):
    if not isinstance(task, dict):
        raise ValueError("task envelope must be an object")
    required = {"task_id", "request", "repository", "branch", "base_sha", "operation", "target"}
    if not required.issubset(task):
        raise ValueError("task envelope missing required fields")
    if not isinstance(task["task_id"], str) or not 1 <= len(task["task_id"]) <= 128:
        raise ValueError("invalid task_id")
    if not isinstance(task["request"], str) or not 1 <= len(task["request"]) <= 8192:
        raise ValueError("invalid request")
    if not isinstance(task["repository"], str) or "/" not in task["repository"]:
        raise ValueError("invalid repository")
    if not isinstance(task["branch"], str) or task["branch"] in {"main", "production"}:
        raise ValueError("production branch delegation is prohibited")
    if not SHA40.fullmatch(str(task["base_sha"])):
        raise ValueError("base_sha must be a full commit SHA")
    if task["operation"] not in TASK_OPERATIONS:
        raise ValueError("operation not allowlisted")
    if task["target"] not in {"isolated_research", "offline_review"}:
        raise ValueError("target must remain isolated")
    return dict(task)


def validate_result_envelope(task, result):
    task = validate_task_envelope(task)
    if not isinstance(result, dict) or result.get("task_id") != task["task_id"]:
        raise ValueError("result task_id mismatch")
    if result.get("status") not in {"completed", "failed", "blocked"}:
        raise ValueError("invalid result status")
    if not SHA40.fullmatch(str(result.get("commit_sha", ""))):
        raise ValueError("result commit SHA missing or invalid")
    if not isinstance(result.get("evidence"), list) or not result["evidence"]:
        raise ValueError("result must reference evidence")
    if any(not isinstance(x, str) or len(x) > 512 for x in result["evidence"]):
        raise ValueError("invalid evidence reference")
    return dict(result)


def knowledge_transfer_gate(evidence):
    """Require provenance, offline tests and human review for research knowledge transfer."""
    checks = {
        "public_synthetic": evidence.get("data_classification") == "public_synthetic",
        "commit_sha": bool(SHA40.fullmatch(str(evidence.get("commit_sha", "")))),
        "artifact_sha256": bool(SHA64.fullmatch(str(evidence.get("artifact_sha256", "")))),
        "tests_passed": evidence.get("tests_passed") is True,
        "human_review": evidence.get("human_review") == "approved",
    }
    return {"accepted": all(checks.values()), "checks": checks,
            "target": "isolated_research_knowledge_only"}


def validate_checkpoint_continuity(expected, observed, *, layer_count):
    """Check an isolated resumable-state identity; never reads checkpoint bytes."""
    if not isinstance(expected, dict) or not isinstance(observed, dict):
        raise ValueError("checkpoint identities must be objects")
    identity_match = all(expected.get(k) == observed.get(k) for k in IDENTITY_FIELDS)
    hashes_valid = all(SHA64.fullmatch(str(observed.get(k, "")))
                       for k in ("config_sha256", "tokenizer_sha256", "prompt_sha256"))
    cursor = observed.get("next_layer")
    position = observed.get("next_token_position")
    cursor_valid = type(cursor) is int and 0 <= cursor <= layer_count
    position_valid = type(position) is int and position >= 0
    return {
        "resumable": identity_match and hashes_valid and cursor_valid and position_valid,
        "identity_match": identity_match,
        "hashes_valid": hashes_valid,
        "cursor_valid": cursor_valid,
        "position_valid": position_valid,
    }


def result_acceptance_gate(task, result):
    result = validate_result_envelope(task, result)
    checks = {
        "completed": result["status"] == "completed",
        "tests_passed": result.get("tests_passed") is True,
        "independent_review": result.get("independent_review") == "approved",
        "source_provenance": bool(SHA40.fullmatch(str(result.get("commit_sha", "")))),
    }
    return {"accepted": all(checks.values()), "checks": checks,
            "production_or_native_mutation": False}
