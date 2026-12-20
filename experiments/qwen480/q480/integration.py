"""Isolated Qwen-to-Vincent task/result and checkpoint-continuity contracts.

These schemas validate messages only. They do not connect to, mutate, or activate
the native Vincent architecture or its checkpoints.
"""
import re

SHA40 = re.compile(r"^[0-9a-f]{40}$")
SHA64 = re.compile(r"^[0-9a-f]{64}$")
REPOSITORY = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
TASK_OPERATIONS = {"read_research", "write_research_branch", "run_bounded_offline_ci"}


def _valid_research_branch(value):
    if type(value) is not str or not 1 <= len(value) <= 255:
        return False
    branch = value.removeprefix("refs/heads/")
    if not branch.startswith("research/") or branch.startswith("/") or branch.endswith(("/", ".")):
        return False
    if (any(token in branch for token in ("..", "//", "@{", "\\", "~", "^", ":", "?", "*", "[", " "))
            or any(ord(char) < 32 or ord(char) == 127 for char in branch)):
        return False
    return all(part not in {"", ".", ".."} and not part.endswith(".lock")
               for part in branch.split("/"))


def _hash(value, pattern):
    return type(value) is str and bool(pattern.fullmatch(value))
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
    repository = task["repository"]
    if (type(repository) is not str or not REPOSITORY.fullmatch(repository)
            or any(part in {".", ".."} for part in repository.split("/"))):
        raise ValueError("invalid repository")
    if not _valid_research_branch(task["branch"]):
        raise ValueError("production/shared branch or unsafe research ref is not allowed")
    if not _hash(task["base_sha"], SHA40):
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
    if not _hash(result.get("commit_sha"), SHA40):
        raise ValueError("result commit SHA missing or invalid")
    if not isinstance(result.get("evidence"), list) or not result["evidence"]:
        raise ValueError("result must reference evidence")
    if any(type(x) is not str or not x.strip() or len(x) > 512 for x in result["evidence"]):
        raise ValueError("invalid evidence reference")
    return dict(result)


def knowledge_transfer_gate(evidence):
    """Require provenance, offline tests and human review for research knowledge transfer."""
    if not isinstance(evidence, dict):
        evidence = {}
    checks = {
        "public_synthetic": evidence.get("data_classification") == "public_synthetic",
        "commit_sha": _hash(evidence.get("commit_sha"), SHA40),
        "artifact_sha256": _hash(evidence.get("artifact_sha256"), SHA64),
        "tests_passed": evidence.get("tests_passed") is True,
        "human_review": evidence.get("human_review") == "approved",
    }
    return {"accepted": all(checks.values()), "checks": checks,
            "target": "isolated_research_knowledge_only"}


def validate_checkpoint_continuity(expected, observed, *, layer_count):
    """Check an isolated resumable-state identity; never reads checkpoint bytes."""
    if not isinstance(expected, dict) or not isinstance(observed, dict):
        raise ValueError("checkpoint identities must be objects")
    identity_values_valid = all(
        type(expected.get(k)) is str and bool(expected.get(k))
        and type(observed.get(k)) is str and bool(observed.get(k))
        for k in IDENTITY_FIELDS
    )
    identity_match = identity_values_valid and all(
        expected.get(k) == observed.get(k) for k in IDENTITY_FIELDS
    )
    hashes_valid = all(
        _hash(observed.get(k), SHA64)
        for k in ("config_sha256", "tokenizer_sha256", "prompt_sha256")
    )
    cursor = observed.get("next_layer")
    position = observed.get("next_token_position")
    layer_count_valid = type(layer_count) is int and layer_count > 0
    cursor_valid = layer_count_valid and type(cursor) is int and 0 <= cursor <= layer_count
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
