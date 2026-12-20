"""Native coding-evaluation contracts; this module never executes code or calls a model.

Existing benchmark adapters retain benchmark-specific parsing. This module
pins a multi-language campaign and scores independently signed results from
an external, isolated sandbox and evaluator.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from collections import defaultdict

from .metrics import pass_at_k

SCHEMA = "vincent-native-coding-campaign-v1"
RECEIPT_SCHEMA = "vincent-native-coding-receipt-v1"
CORE_LANGUAGES = ("python", "javascript", "typescript", "sql")
SUPPORTED_LANGUAGES = frozenset(CORE_LANGUAGES + ("java", "go", "rust", "cpp", "csharp"))
TASK_TYPES = frozenset({
    "coding_comprehension", "code_generation", "algorithmic_reasoning",
    "mathematical_reasoning", "logical_reasoning", "repository_understanding",
    "error_localization", "root_cause_analysis", "debugging", "code_repair",
    "test_generation", "security_review", "code_review", "retention",
})
SPLITS = frozenset({"train", "development", "acceptance", "retention"})
ADMISSION_FIELDS = frozenset({
    "dataset_admitted", "rights_verified", "provenance_verified",
    "privacy_review_passed", "dedup_passed", "contamination_passed",
    "sandbox_authorized", "independent_evaluator_ready", "owner_authorized",
    "protected_checkpoint_custody", "trust_registry_provisioned",
    "free_cpu_authorized",
})
BUDGET_FIELDS = frozenset({
    "attempts_per_task", "max_prompt_tokens", "max_completion_tokens",
    "max_cpu_ms", "max_memory_bytes", "compute_tolerance_bp",
})
TASK_FIELDS = frozenset({"task_id", "language", "task_type", "split", "source_sha256"})
RECEIPT_FIELDS = frozenset({
    "schema", "campaign_manifest_sha256", "task_id", "language", "task_type",
    "arm", "attempt_index", "seed", "run_id", "model_checkpoint_sha256",
    "generated_code_sha256", "functional_pass", "reasoning_pass",
    "security_critical_findings", "tools_used", "external_model_calls",
    "agent_calls", "native_forward_passes", "feedback_from_previous",
    "prior_failure_sha256", "prompt_tokens", "completion_tokens", "cpu_ms",
    "peak_memory_bytes", "runner_receipt_sha256",
    "evaluator_receipt_sha256", "signature",
})
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_SHA1 = re.compile(r"[0-9a-f]{40}\Z")
ARMS = ("baseline", "candidate")
EVAL_SPLITS = frozenset({"development", "acceptance", "retention"})


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _sha256(value):
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def _positive_int(value):
    return type(value) is int and value > 0


def _rate(passed, total):
    return None if total == 0 else passed / total


def _metrics_by(rows, field):
    groups = defaultdict(list)
    for row in rows:
        groups[row[field]].append(bool(row["functional_pass"]))
    return {
        name: {"passed": sum(values), "total": len(values), "rate": _rate(sum(values), len(values))}
        for name, values in sorted(groups.items())
    }


def build_campaign_manifest(
    *,
    source_commit,
    parent_checkpoint_sha256,
    candidate_checkpoint_sha256,
    tokenizer_sha256,
    dataset_manifest_sha256,
    contamination_report_sha256,
    runner_image_sha256,
    tasks,
    admission,
    budget,
    created_at,
    expires_at,
):
    """Create a content-pinned campaign plan that always remains on HOLD."""
    if not isinstance(source_commit, str) or not _SHA1.fullmatch(source_commit):
        raise ValueError("INVALID_SOURCE_COMMIT")
    for digest in (
        parent_checkpoint_sha256, candidate_checkpoint_sha256, tokenizer_sha256,
        dataset_manifest_sha256, contamination_report_sha256, runner_image_sha256,
    ):
        if not _sha256(digest):
            raise ValueError("INVALID_CAMPAIGN_DIGEST")
    if type(created_at) is not int or type(expires_at) is not int or created_at <= 0 or expires_at <= created_at:
        raise ValueError("INVALID_CAMPAIGN_VALIDITY")
    if not isinstance(admission, dict) or set(admission) != ADMISSION_FIELDS or any(type(v) is not bool for v in admission.values()):
        raise ValueError("INVALID_CAMPAIGN_ADMISSION")
    if not isinstance(budget, dict) or set(budget) != BUDGET_FIELDS:
        raise ValueError("INVALID_CAMPAIGN_BUDGET")
    if (
        type(budget["attempts_per_task"]) is not int or not 3 <= budget["attempts_per_task"] <= 10
        or any(not _positive_int(budget[k]) for k in (
            "max_prompt_tokens", "max_completion_tokens", "max_cpu_ms", "max_memory_bytes"
        ))
        or type(budget["compute_tolerance_bp"]) is not int
        or not 0 <= budget["compute_tolerance_bp"] <= 5000
    ):
        raise ValueError("INVALID_CAMPAIGN_BUDGET")
    if not isinstance(tasks, (list, tuple)) or not tasks:
        raise ValueError("EMPTY_TASK_INVENTORY")
    normalized, seen = [], set()
    for task in tasks:
        if not isinstance(task, dict) or set(task) != TASK_FIELDS:
            raise ValueError("INVALID_TASK_RECORD")
        task_id, language, task_type, split, source = (
            task["task_id"], task["language"], task["task_type"], task["split"], task["source_sha256"]
        )
        if not isinstance(task_id, str) or not task_id.strip() or task_id in seen:
            raise ValueError("DUPLICATE_OR_INVALID_TASK_ID")
        if (
            not isinstance(language, str) or language not in SUPPORTED_LANGUAGES
            or not isinstance(task_type, str) or task_type not in TASK_TYPES
            or not isinstance(split, str) or split not in SPLITS
            or not _sha256(source)
        ):
            raise ValueError("INVALID_TASK_METADATA")
        seen.add(task_id)
        normalized.append(dict(task))
    by_split = {split: [t for t in normalized if t["split"] == split] for split in SPLITS}
    if any(not by_split[split] for split in SPLITS):
        raise ValueError("MISSING_REQUIRED_SPLIT")
    acceptance_languages = {t["language"] for t in by_split["acceptance"]}
    if not set(CORE_LANGUAGES) <= acceptance_languages:
        raise ValueError("CORE_LANGUAGE_ACCEPTANCE_COVERAGE_MISSING")
    normalized.sort(key=lambda row: row["task_id"])
    ready = False
    payload = {
        "schema": SCHEMA,
        "source_commit": source_commit,
        "parent_checkpoint_sha256": parent_checkpoint_sha256,
        "candidate_checkpoint_sha256": candidate_checkpoint_sha256,
        "tokenizer_sha256": tokenizer_sha256,
        "dataset_manifest_sha256": dataset_manifest_sha256,
        "contamination_report_sha256": contamination_report_sha256,
        "runner_image_sha256": runner_image_sha256,
        "task_inventory_sha256": hashlib.sha256(_canonical(normalized)).hexdigest(),
        "tasks": normalized,
        "split_counts": {split: len(by_split[split]) for split in sorted(SPLITS)},
        "languages": sorted({t["language"] for t in normalized}),
        "budget": dict(budget),
        "admission": dict(admission),
        "admission_verified": False,
        "created_at": created_at,
        "expires_at": expires_at,
        "status": "PREPARED_HOLD",
        "execution_allowed": False,
        "promotion_allowed": False,
        "private_task_content_in_manifest": False,
        "external_sandbox_required": True,
        "independent_verifier_required": True,
        "native_only_scoring_required": True,
    }
    payload["manifest_sha256"] = hashlib.sha256(_canonical(payload)).hexdigest()
    return payload


def verify_campaign_manifest(manifest):
    if not isinstance(manifest, dict):
        raise ValueError("INVALID_CAMPAIGN_MANIFEST")
    supplied = manifest.get("manifest_sha256")
    body = dict(manifest)
    body.pop("manifest_sha256", None)
    if body.get("schema") != SCHEMA or not _sha256(supplied) or hashlib.sha256(_canonical(body)).hexdigest() != supplied:
        raise ValueError("CAMPAIGN_MANIFEST_HASH_MISMATCH")
    if body.get("promotion_allowed") is not False or body.get("private_task_content_in_manifest") is not False:
        raise ValueError("CAMPAIGN_MANIFEST_POLICY_VIOLATION")
    if body.get("execution_allowed") is not body.get("admission_verified"):
        raise ValueError("CAMPAIGN_MANIFEST_ADMISSION_MISMATCH")
    if body.get("status") == "PREPARED_HOLD":
        if body.get("admission_verified") is not False or body.get("execution_allowed") is not False:
            raise ValueError("CAMPAIGN_MANIFEST_ADMISSION_MISMATCH")
        if any(key in body for key in ("admission_signature", "prepared_manifest_sha256")):
            raise ValueError("CAMPAIGN_MANIFEST_POLICY_VIOLATION")
    elif body.get("status") == "PREPARED":
        if (body.get("admission_verified") is not True or body.get("execution_allowed") is not True
                or not all(body.get("admission", {}).get(key) is True for key in ADMISSION_FIELDS)
                or not isinstance(body.get("admission_signature"), str)
                or not body.get("admission_signature")
                or not _sha256(body.get("prepared_manifest_sha256"))):
            raise ValueError("CAMPAIGN_MANIFEST_ADMISSION_MISMATCH")
    else:
        raise ValueError("CAMPAIGN_MANIFEST_STATUS_INVALID")
    return True


def _admission_payload(prepared_manifest_sha256, admission):
    return _canonical({
        "schema": "vincent-native-coding-admission-v1",
        "prepared_manifest_sha256": prepared_manifest_sha256,
        "admission": admission,
    })


def authorize_campaign_manifest(manifest, signature, *, verify_admission):
    """Attach an external signature over the exact prepared manifest digest."""
    verify_campaign_manifest(manifest)
    if (manifest.get("status") != "PREPARED_HOLD"
            or not all(manifest["admission"].values())
            or not isinstance(signature, str) or not signature or len(signature) > 8192
            or not callable(verify_admission)):
        raise ValueError("CAMPAIGN_ADMISSION_HOLD")
    payload = _admission_payload(manifest["manifest_sha256"], manifest["admission"])
    try:
        verified = verify_admission(payload, signature)
    except Exception:
        verified = False
    if verified is not True:
        raise ValueError("CAMPAIGN_ADMISSION_SIGNATURE_INVALID")
    authorized = dict(manifest)
    authorized.pop("manifest_sha256", None)
    authorized.update({
        "admission_verified": True,
        "status": "PREPARED",
        "execution_allowed": True,
        "admission_signature": signature,
        "prepared_manifest_sha256": manifest["manifest_sha256"],
    })
    authorized["manifest_sha256"] = hashlib.sha256(_canonical(authorized)).hexdigest()
    return authorized


def score_campaign_receipts(manifest, receipts, *, verify_receipt, verify_runner,
                            verify_admission=None, now=None):
    """Verify signed admission, paired native-only receipts and score; never executes or promotes code."""
    verify_campaign_manifest(manifest)
    if manifest["admission_verified"]:
        if not callable(verify_admission):
            raise ValueError("CAMPAIGN_ADMISSION_VERIFIER_REQUIRED")
        payload = _admission_payload(
            manifest["prepared_manifest_sha256"], manifest["admission"]
        )
        try:
            approved = verify_admission(payload, manifest["admission_signature"])
        except Exception:
            approved = False
        if approved is not True:
            raise ValueError("CAMPAIGN_ADMISSION_SIGNATURE_INVALID")
    if not callable(verify_receipt) or not callable(verify_runner):
        raise ValueError("INDEPENDENT_VERIFIERS_REQUIRED")
    timestamp = int(time.time() if now is None else now)
    if type(timestamp) is not int or timestamp < manifest["created_at"] or timestamp >= manifest["expires_at"]:
        raise ValueError("CAMPAIGN_EXPIRED_OR_NOT_YET_VALID")
    if not isinstance(receipts, (list, tuple)) or not receipts:
        raise ValueError("EMPTY_RECEIPTS")
    tasks = {task["task_id"]: task for task in manifest["tasks"]}
    eval_tasks = {key: task for key, task in tasks.items() if task["split"] in EVAL_SPLITS}
    attempts = manifest["budget"]["attempts_per_task"]
    expected = {(task_id, arm, attempt) for task_id in eval_tasks for arm in ARMS for attempt in range(attempts)}
    indexed, run_ids, normalized = {}, set(), []
    for receipt in receipts:
        if not isinstance(receipt, dict) or set(receipt) != RECEIPT_FIELDS or receipt.get("schema") != RECEIPT_SCHEMA:
            raise ValueError("INVALID_EXECUTION_RECEIPT_SCHEMA")
        if (
            not isinstance(receipt["task_id"], str)
            or receipt["arm"] not in ARMS
            or type(receipt["attempt_index"]) is not int
            or type(receipt["seed"]) is not int
            or receipt["seed"] < 0
        ):
            raise ValueError("INVALID_EXECUTION_RECEIPT_COORDINATE")
        key = (receipt["task_id"], receipt["arm"], receipt["attempt_index"])
        if key not in expected or key in indexed or not 0 <= receipt["attempt_index"] < attempts:
            raise ValueError("UNEXPECTED_OR_DUPLICATE_EXECUTION_RECEIPT")
        task = eval_tasks[receipt["task_id"]]
        if receipt["language"] != task["language"] or receipt["task_type"] != task["task_type"]:
            raise ValueError("EXECUTION_RECEIPT_TASK_MISMATCH")
        if not isinstance(receipt["run_id"], str) or not receipt["run_id"] or receipt["run_id"] in run_ids:
            raise ValueError("DUPLICATE_OR_INVALID_RUN_ID")
        run_ids.add(receipt["run_id"])
        expected_model = manifest["parent_checkpoint_sha256"] if receipt["arm"] == "baseline" else manifest["candidate_checkpoint_sha256"]
        if (
            receipt["campaign_manifest_sha256"] != manifest["manifest_sha256"]
            or receipt["model_checkpoint_sha256"] != expected_model
            or any(not _sha256(receipt[field]) for field in (
                "generated_code_sha256", "runner_receipt_sha256", "evaluator_receipt_sha256"
            ))
            or not isinstance(receipt["signature"], str) or not receipt["signature"]
        ):
            raise ValueError("EXECUTION_RECEIPT_PIN_MISMATCH")
        if any(type(receipt[field]) is not bool for field in ("functional_pass", "reasoning_pass", "feedback_from_previous")):
            raise ValueError("INVALID_EXECUTION_RECEIPT_SCORE")
        if not isinstance(receipt["tools_used"], list) or any(not isinstance(x, str) or not x for x in receipt["tools_used"]):
            raise ValueError("INVALID_TOOL_TRACE")
        if any(type(receipt[field]) is not int or receipt[field] < 0 for field in (
            "external_model_calls", "agent_calls", "native_forward_passes",
            "security_critical_findings", "prompt_tokens", "completion_tokens",
            "cpu_ms", "peak_memory_bytes",
        )):
            raise ValueError("INVALID_EXECUTION_RESOURCE_OR_TRACE")
        budget = manifest["budget"]
        if (
            receipt["native_forward_passes"] < 1
            or receipt["prompt_tokens"] > budget["max_prompt_tokens"]
            or receipt["completion_tokens"] > budget["max_completion_tokens"]
            or receipt["cpu_ms"] < 1 or receipt["cpu_ms"] > budget["max_cpu_ms"]
            or receipt["peak_memory_bytes"] < 1 or receipt["peak_memory_bytes"] > budget["max_memory_bytes"]
        ):
            raise ValueError("EXECUTION_RESOURCE_OR_NATIVE_TRACE_HOLD")
        prior = receipt["prior_failure_sha256"]
        if receipt["feedback_from_previous"]:
            if not _sha256(prior) or receipt["attempt_index"] == 0:
                raise ValueError("INVALID_FAILURE_FEEDBACK_LINK")
        elif prior is not None:
            raise ValueError("UNEXPECTED_FAILURE_FEEDBACK_LINK")
        if verify_receipt(receipt) is not True or verify_runner(receipt) is not True:
            raise ValueError("INDEPENDENT_RECEIPT_VERIFICATION_FAILED")
        indexed[key] = receipt
        normalized.append(receipt)
    if set(indexed) != expected:
        raise ValueError("EXECUTION_RECEIPT_COVERAGE_INCOMPLETE")
    for task_id in eval_tasks:
        for arm in ARMS:
            seeds = [indexed[(task_id, arm, attempt)]["seed"] for attempt in range(attempts)]
            if len(set(seeds)) != attempts:
                raise ValueError("NON_DISTINCT_SEED_REPLICATES")
        for attempt in range(attempts):
            if indexed[(task_id, "baseline", attempt)]["seed"] != indexed[(task_id, "candidate", attempt)]["seed"]:
                raise ValueError("PAIRED_SEED_MISMATCH")
    native_only = all(
        row["native_forward_passes"] > 0 and row["tools_used"] == []
        and row["external_model_calls"] == 0 and row["agent_calls"] == 0
        for row in normalized
    )
    by_id = {(row["task_id"], row["arm"], row["attempt_index"]): row for row in normalized}
    acceptance_ids = [key for key, task in eval_tasks.items() if task["split"] == "acceptance"]
    retention_ids = [key for key, task in eval_tasks.items() if task["split"] == "retention"]
    primary = [by_id[(key, "candidate", 0)] for key in acceptance_ids]
    base_retention = [by_id[(key, "baseline", 0)] for key in retention_ids]
    candidate_retention = [by_id[(key, "candidate", 0)] for key in retention_ids]
    attempt_passes = {
        key: [by_id[(key, "candidate", n)]["functional_pass"] for n in range(attempts)]
        for key in acceptance_ids
    }
    repair_ids = [key for key in acceptance_ids if eval_tasks[key]["task_type"] in ("debugging", "code_repair")]
    repair_success = sum(int(
        not attempt_passes[key][0]
        and any(
            by_id[(key, "candidate", n)]["functional_pass"]
            and by_id[(key, "candidate", n)]["feedback_from_previous"]
            for n in range(1, attempts)
        )
    ) for key in repair_ids)
    regressions = sum(int(a["functional_pass"] and not b["functional_pass"]) for a, b in zip(base_retention, candidate_retention))
    prompt_tokens = {arm: sum(r["prompt_tokens"] for r in normalized if r["arm"] == arm) for arm in ARMS}
    cpu_ms = {arm: sum(r["cpu_ms"] for r in normalized if r["arm"] == arm) for arm in ARMS}
    output_tokens = {arm: sum(r["completion_tokens"] for r in normalized if r["arm"] == arm) for arm in ARMS}
    tolerance = manifest["budget"]["compute_tolerance_bp"]
    matched_compute = (
        prompt_tokens["baseline"] == prompt_tokens["candidate"]
        and abs(output_tokens["baseline"] - output_tokens["candidate"]) * 10000
            <= max(output_tokens["baseline"], output_tokens["candidate"]) * tolerance
        and abs(cpu_ms["baseline"] - cpu_ms["candidate"]) * 10000
            <= max(cpu_ms["baseline"], cpu_ms["candidate"]) * tolerance
    )
    passed = sum(r["functional_pass"] for r in primary)
    reasoning = [r for r in primary if eval_tasks[r["task_id"]]["task_type"] in (
        "algorithmic_reasoning", "mathematical_reasoning", "logical_reasoning"
    )]
    pass_at_k = {
        str(k): sum(pass_at_k_fn(attempt_passes[key], k) for key in acceptance_ids) / len(acceptance_ids)
        for k in range(1, attempts + 1)
    }
    passed_cpu = sum(r["cpu_ms"] for r in primary if r["functional_pass"])
    passed_tokens = sum(r["completion_tokens"] for r in primary if r["functional_pass"])
    candidate_security_findings = sum(r["security_critical_findings"] for r in primary)
    ready = manifest["execution_allowed"] is True and manifest["admission_verified"] is True
    decision = (
        "REVIEW_ONLY" if ready and native_only and matched_compute
        and regressions == 0 and candidate_security_findings == 0 else "HOLD"
    )
    return {
        "schema": "vincent-native-coding-scorecard-v1",
        "campaign_manifest_sha256": manifest["manifest_sha256"],
        "status": decision,
        "execution_was_authorized": manifest["execution_allowed"],
        "native_only_verified": native_only,
        "independent_receipts_verified": True,
        "matched_compute": matched_compute,
        "acceptance": {
            "functional_correctness": _rate(passed, len(primary)),
            "pass_at_1": _rate(passed, len(primary)),
            "pass_at_k": pass_at_k,
            "reasoning_accuracy": _rate(sum(r["reasoning_pass"] for r in reasoning), len(reasoning)),
            "repair_success_rate": _rate(repair_success, len(repair_ids)),
            "by_language": _metrics_by(primary, "language"),
            "by_task_type": _metrics_by(primary, "task_type"),
        },
        "retention": {
            "candidate_pass_rate": _rate(sum(r["functional_pass"] for r in candidate_retention), len(candidate_retention)),
            "regressions_vs_baseline": regressions,
        },
        "security": {
            "candidate_critical_findings": candidate_security_findings,
        },
        "resource_efficiency": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": output_tokens,
            "cpu_ms": cpu_ms,
            "candidate_cpu_ms_per_pass": None if passed == 0 else passed_cpu / passed,
            "candidate_completion_tokens_per_pass": None if passed == 0 else passed_tokens / passed,
            "candidate_peak_memory_bytes": max(r["peak_memory_bytes"] for r in normalized if r["arm"] == "candidate"),
        },
        "promotion_allowed": False,
        "scientific_improvement_claim_allowed": False,
    }


def pass_at_k_fn(values, k):
    """Use the repository's unbiased without-replacement pass@k estimator."""
    return pass_at_k(len(values), sum(bool(value) for value in values), k)
